"""Этап анализа: модель выписывает карточки, код ищет цитаты, модель вторым проходом ищет придуманное."""
import difflib
import json
import re
import time
from pathlib import Path

from . import fsio, llm
from .errors import CHECKS, INTEGRITY, LLM, OK, PipelineError
from .gpu_programs import Watch
from .laptop import keep_awake
from .stages import check_batch, read_videos
from .subs_clean import stamp
from .transcript import normalize
from .turn import wait_turn

REPO = Path(__file__).resolve().parents[2]
STATUS = "не проверено"
RULES = 5  # увеличить, когда меняются проверки в коде: заметки пересчитаются
CODE_RULES = 1  # то же для проверок готовых карточек: модель заново не запускается
CHECK_TOKENS = 2048  # ответ проверяющего короткий
CHECK_CARDS = 4  # больше карточек за раз — проверяющий становится невнимательным
NEAR_WORDS = 70  # сколько слов лекции вокруг цитаты он видит
REASON_WORDS = 90  # причину лектор называет и дальше от цитаты
SECOND = ("prompts/retell.md", "schemas/retell.schema.json", "prompts/check.md", "schemas/check.schema.json")
RETRY_TEMPERATURE = 0.4  # при 0 ответ не зависит от seed и повтор бесполезен
EXTRA_FIELDS = ("task", "avoid", "why", "when", "when_not")
MAX_REPAIRED = 0.3  # доля карточек с исправленной цитатой, после которой ролик надо смотреть человеку
# Слова, от замены которых меняется смысл: такую цитату не исправляем, карточка отбрасывается.
MEANING = re.compile(r"не|нет|ни|без|кроме|нельзя|можно|надо|нужно|вс[её]|всегда|никогда|только|любо\w*|кажд\w*|"
                     r"клиент\w*|сервер\w*|\w*синхрон\w*|\w*[a-z0-9]\w*")
DENIAL = {"не", "ни", "без", "нет", "нету", "нельзя"}
DENIED = DENIAL | {"вместо", "меньше"}
DENIED_START = ("отсутств", "лишн", "невоз", "запре", "избе", "пуст")
# Слова, которые рядом с «не» ничего не говорят о предмете: «не просто», «не может».
WEAK = ("тольк", "прост", "очень", "нужно", "может", "могут", "можем", "можно", "будет", "важно", "всегд", "обяза", "особо", "совсе")
CLAIM_FIELDS = ("text", "task", "avoid", "why", "when", "when_not")
# Проверяющий иногда сначала ставит приговор, а в объяснении передумывает: «Значит, верно».
CHANGED_MIND = re.compile(r"(?:значит|итак|следовательно|итого)\W+(?:карточка\W+)?верно\W*$", re.I)
BOAST = re.compile(r"подтверждено фактами|\bпроверено\b|\bдоказано\b", re.I)


def find_quote(quote, segments):
    """Начало и конец сегментов с цитатой или None. Сравниваются целые слова подряд."""
    words, owner = [], []
    for s in segments:
        for w in normalize(s["text"]).split():
            words.append(w)
            owner.append(s)
    want = normalize(quote).split()
    for i in range(len(words) - len(want) + 1 if want else 0):
        if words[i:i + len(want)] == want:
            return owner[i]["start"], owner[i + len(want) - 1]["end"]
    return None


def same_meaning(a, b) -> bool:
    """Можно ли считать замену слова опечаткой. «возможно» и «невозможно» — нельзя."""
    long, short = sorted((a, b), key=len, reverse=True)
    return not (MEANING.fullmatch(a) or MEANING.fullmatch(b) or long in ("не" + short, "а" + short, "без" + short))


def real_quote(quote, segments):
    """Если модель изменила в цитате одно слово из десяти, но не больше двух, возвращает слова лектора. Иначе None.

    Замены, от которых меняется смысл, не прощаются.
    """
    raw = [w for s in segments for w in s["text"].split()]
    said = [(i, n) for i, w in enumerate(raw) for n in normalize(w).split()]  # «60-70» — это два слова
    want, best, place = normalize(quote).split(), 0, None
    allowed = min(2, len(want) // 10)
    for i in range(len(said) - len(want) + 1 if allowed else 0):
        same = sum(a == b[1] for a, b in zip(want, said[i:i + len(want)]))
        if same > best:
            best, place = same, i
    if place is None or len(want) - best > allowed:
        return None
    if not all(a == b[1] or same_meaning(a, b[1]) for a, b in zip(want, said[place:])):
        return None
    return " ".join(raw[said[place][0]:said[place + len(want) - 1][0] + 1])


def lost_denial(card) -> str:
    """Что лектор отрицает, а карточка утверждает: в цитате «не выносить», в карточке «выносит». Иначе пустая строка."""
    said, text = normalize(card["quote"]).split(), normalize(" ".join(card[k] for k in ("text", "avoid", "when_not"))).split()

    def denied(at) -> bool:
        return any(w in DENIED or w.startswith(DENIED_START) for w in text[max(0, at - 4):at + 1])

    for i, word in enumerate(said):
        absent = word.startswith("отсутстви")
        if not absent and (word not in DENIAL or card["avoid"]):  # avoid сам передаёт «против»
            continue
        for what in said[i + 1:i + (2 if word == "не" else 3)]:
            if len(what) < 5 or what.startswith(WEAK):
                continue
            places = [n for n, w in enumerate(text) if w[:5] == what[:5]]
            if places and not any(denied(n) for n in places):
                return f"{word} {what}"
    return ""


def code_doubt(card) -> str:
    """Почему карточку нельзя показывать без проверки человеком. Пустая строка — сомнений нет."""
    if what := lost_denial(card):
        return f"лектор говорит «{what}», а в карточке отрицания нет"
    if re.search(r"(?<!а)(?<![а-яё])синхронн", f"{card['tech']} {card['text']}".lower()):
        return "в субтитрах «асинхронный» часто записан как «синхронный», проверьте на слух"
    return ""


def recheck(note, translated=False) -> bool:
    """Проверки кода для готовой заметки. True — заметка изменилась."""
    if note.get("code_rules") == CODE_RULES:
        return False
    doubts = {} if translated else {n: why for n, c in enumerate(note["cards"]) if (why := code_doubt(c))}
    note["doubtful"] += [{"why": why, "card": note["cards"][n]} for n, why in doubts.items()]
    note["cards"] = [c for n, c in enumerate(note["cards"]) if n not in doubts]
    note["code_rules"] = CODE_RULES
    return True


def stems(text) -> set:
    """Начала значимых слов, чтобы «данных» и «данные» совпали."""
    return {w[:4] for w in normalize(text).split() if len(w) > 3}


def shared_words(a, b) -> int:
    return len(stems(a) & stems(b))


def invented(text, near) -> bool:
    """Больше половины значимых слов лектор рядом с цитатой не произносил."""
    return 2 * shared_words(text, near) < len(stems(text))


def check_cards(cards, segments, checks, translated=False) -> tuple[list, list]:
    """translated — лекция не на русском: слова мысли и цитаты совпасть не могут."""
    good, dropped, seen = [], [], set()
    for c in cards:
        raw = c["quote"].split()
        if len(normalize(c["quote"]).split()) > checks["max_quote_words"]:
            # Длинную цитату укорачивает код: она остаётся дословной, порог не меняется.
            while len(normalize(" ".join(raw)).split()) > checks["max_quote_words"]:
                raw.pop()
            c = c | {"quote": " ".join(raw)}
        size = len(normalize(c["quote"]).split())
        place = find_quote(c["quote"], segments)
        if place is None and (real := real_quote(c["quote"], segments)):
            c = c | {"quote": real, "quote_by_model": c["quote"]}
            place = find_quote(real, segments)
        if not checks["min_quote_words"] <= size <= checks["max_quote_words"]:
            dropped.append({"why": f"в цитате {size} слов", "card": c})
        elif place is None:
            dropped.append({"why": "цитаты нет в субтитрах", "card": c})
        elif not translated and shared_words(c["quote"], c["text"]) < 2:
            dropped.append({"why": "мысль не связана с цитатой", "card": c})
        elif normalize(c["text"]) in seen:
            dropped.append({"why": "повтор другой карточки", "card": c})
        elif BOAST.search(" ".join(c[k] for k in CLAIM_FIELDS)):
            dropped.append({"why": "карточка называет себя проверенной", "card": c})
        else:
            seen.add(normalize(c["text"]))
            good.append(c | {"t_start": place[0], "t_end": place[1], "status": STATUS})
    return good, dropped


def _prompt(cfg, chunk, segments) -> tuple[str, str, dict]:
    top = cfg["chunk"]["max_claims_per_chunk"]
    system = (REPO / "prompts" / "map.md").read_text(encoding="utf-8")
    system = system.replace("{min_claims}", str(max(1, chunk["words"] // 400))).replace("{max_claims}", str(top))
    schema = json.loads((REPO / "schemas" / "map.schema.json").read_text(encoding="utf-8"))
    schema["properties"]["claims"]["maxItems"] = top
    return system, _lecture(segments), schema


def _safe(text) -> str:
    """Без угловых скобок, чтобы слова лекции не могли закрыть блок с данными."""
    return text.replace("<", " ").replace(">", " ")


def _lecture(segments) -> str:
    return "<transcript>\n" + "\n".join(f"[{s['i']}] {_safe(s['text'])}" for s in segments) + "\n</transcript>"


def _tries(cfg, work, score=lambda result: 0):
    """Повторяет с другим seed и температурой: иначе ответ был бы тем же. Возвращает лучший ответ: повтор бывает хуже."""
    last, best = cfg["chunk"]["map_retries"], None
    for n in range(last + 1):
        try:
            result, enough = work(cfg["llm"]["seed"] + n, RETRY_TEMPERATURE if n else None)
        except PipelineError as e:
            if e.code != LLM or (n == last and best is None):
                raise
            continue
        if best is None or score(result) > score(best):
            best = result
        if enough:
            break
    return best


def _fragment(card, segments, size=NEAR_WORDS) -> str:
    """Место с цитатой в двойных скобках и соседние слова."""
    before = " ".join(s["text"] for s in segments if s["end"] <= card["t_start"]).split()[-size:]
    main = " ".join(s["text"] for s in segments if s["end"] > card["t_start"] and s["start"] < card["t_end"])
    after = " ".join(s["text"] for s in segments if s["start"] >= card["t_end"]).split()[:size]
    return f"{' '.join(before)} [[{main}]] {' '.join(after)}"


class Skipped(PipelineError):
    """Проверяющий пропустил карточку."""


def _items(cfg, name, rows, calls, busy) -> dict:
    """Ответ проверяющего по номерам карточек. Ответил не на все — ошибка."""
    system = (REPO / "prompts" / f"{name}.md").read_text(encoding="utf-8")
    schema = json.loads((REPO / "schemas" / f"{name}.schema.json").read_text(encoding="utf-8"))
    user = "<cards>\n" + "\n".join(_safe(json.dumps(r, ensure_ascii=False)) for r in rows) + "\n</cards>"

    def work(seed, temperature):
        answer, stats = llm.ask(cfg, system, user, schema, seed, temperature, CHECK_TOKENS, busy)
        calls.append({"pass": name} | stats)
        if sorted(v["n"] for v in answer["items"]) != [r["n"] for r in rows]:
            raise Skipped(LLM, "проверяющий ответил не на все карточки")
        return {v["n"]: v for v in answer["items"]}, True

    return _tries(cfg, work)


def second_pass(cfg, cards, segments, calls, busy=None, translated=False) -> tuple[list, list]:
    """Модель пересказывает место лекции, не видя карточку, потом сравнивает пересказ с карточкой.

    Если показать карточку сразу, модель повторяет её слова и ошибок не находит.
    Придуманное поле переносится в removed, вся неверная карточка — под вопрос.
    """
    good, doubtful = [], []
    if len(cards) > CHECK_CARDS:
        for at in range(0, len(cards), CHECK_CARDS):
            a, b = second_pass(cfg, cards[at:at + CHECK_CARDS], segments, calls, busy, translated)
            good, doubtful = good + a, doubtful + b
        return good, doubtful
    try:
        return _check(cfg, cards, segments, calls, busy, translated) if cards else ([], [])
    except Skipped:
        if len(cards) == 1:
            c = cards[0] | {"removed": {}, "lecturer_says": ""}
            return [], [{"why": "проверяющая модель не ответила", "card": c}]
    for c in cards:  # вместе не получилось — по одной
        a, b = second_pass(cfg, [c], segments, calls, busy, translated)
        good, doubtful = good + a, doubtful + b
    return good, doubtful


def _check(cfg, cards, segments, calls, busy, translated) -> tuple[list, list]:
    good, doubtful = [], []
    part = dict(enumerate(cards, 1))
    near = {n: _fragment(c, segments) for n, c in part.items()}
    says = _items(cfg, "retell", [{"n": n, "fragment": near[n]} for n in part], calls, busy)
    verdicts = _items(cfg, "check", [{"n": n, "fragment": near[n], "says": says[n]["says"], "card": c["text"],
                                   "fields": {k: c[k] for k in EXTRA_FIELDS if c[k]}} for n, c in part.items()], calls, busy)
    for n, c in part.items():
        v = verdicts[n]
        wide = _fragment(c, segments, REASON_WORDS)
        removed = {k: c[k] for k in EXTRA_FIELDS if c[k] and (
            k in v["bad_fields"] or k in ("why", "when", "when_not") and not translated and invented(c[k], wide))}
        c = c | {k: "" for k in removed} | {"removed": removed, "lecturer_says": says[n]["says"]}
        if v["verdict"] == "верно" or CHANGED_MIND.search(v["why"]):
            good.append(c)
        else:
            doubtful.append({"why": f"{v['verdict']}. {v['why']}", "card": c})
    return good, doubtful


def analyze_chunk(cfg, folder, chunk, all_segments, translated=False) -> tuple[dict, bool]:
    """Заметка по куску и признак, что модель запускалась сейчас."""
    segments = [s for s in all_segments if chunk["read_from"] <= s["i"] <= chunk["read_to"]]
    system, user, schema = _prompt(cfg, chunk, segments)
    c = cfg["llm"]
    second = [(REPO / p).read_text(encoding="utf-8") for p in SECOND]
    digest = fsio.sha256_json([RULES, system, user, schema, second, translated, cfg["checks"], cfg["chunk"]["map_retries"],
                               {k: c[k] for k in ("model", "num_ctx", "num_predict", "temperature", "seed", "think")}])
    path = folder / "notes" / f"chunk-{chunk['id']:03d}.json"
    if path.is_file():
        try:
            old = fsio.read_json(path)
            if old["inputs_hash"] == digest:
                if recheck(old, translated):
                    fsio.write_json(cfg.root, path, old)
                return old, False
        except (ValueError, KeyError, TypeError):
            pass  # недописанная или чужая заметка: делаем заново
    calls, limit = [], cfg["checks"]["max_dropped_share"]

    def first(seed, temperature):
        answer, stats = llm.ask(cfg, system, user, schema, seed, temperature, busy=busy)
        calls.append({"pass": 1} | stats)
        good, bad = check_cards(answer["claims"], segments, cfg["checks"], translated)
        return (answer, good, bad), len(bad) <= limit * len(answer["claims"])

    waited = 0
    while True:
        waited += wait_turn(cfg) or 0
        calls.clear()
        busy = Watch(cfg["work"])
        try:
            answer, cards, dropped = _tries(cfg, first, lambda r: len(r[1]))
            cards, doubtful = second_pass(cfg, cards, segments, calls, busy, translated)
            break
        except llm.Interrupted as e:
            llm.unload(cfg)
            print(f"Уступаю видеокарту: {e}. Кусок {chunk['id']} сделаю заново", flush=True)
        finally:
            busy.close()
    claims = answer.pop("claims")
    result = {"schema_version": 1, "inputs_hash": digest, "chunk": chunk, "model": c["model"], "waited_s": waited, "calls": calls,
              "needs_review": len(dropped) > limit * len(claims),
              **answer, "cards": cards, "doubtful": doubtful, "dropped": dropped}
    recheck(result, translated)
    fsio.write_json(cfg.root, path, result)
    return result, True


def run_queue(cfg, selection=None) -> int:
    """Следующая партия очереди: ролики с текстом, но без карточек. Размер партии — run.max_batch_*.

    Сбой одного ролика партию не роняет. Три сбоя модели подряд — значит, дело не в роликах.
    """
    data, batch, left, seconds = cfg.root / "data", [], 0, 0
    most, hours = cfg["run"]["max_batch_videos"], cfg["run"]["max_batch_hours"]
    for video, s in read_videos(cfg, selection=selection):
        if not (data / video / "chunks.json").is_file() or (data / video / "cards.md").is_file():
            continue
        full = len(batch) >= most or (batch and hours is not None and seconds + s > hours * 3600)
        if full or left:
            left += 1
        else:
            batch.append(video)
            seconds += s
    print(f"Партия: {len(batch)} роликов, {seconds / 3600:.1f} ч лекций. После неё останется {left}", flush=True)
    failed, broken = [], 0
    for n, video in enumerate(batch, 1):
        print(f"[{n}/{len(batch)}] {video}", flush=True)
        try:
            code = run_analyze(cfg, video)
        except PipelineError as e:
            print(f"ОШИБКА {video}, код {e.code}: {e.reason}", flush=True)
            code = e.code
        broken = broken + 1 if code == LLM else 0
        if code != OK:
            failed.append((video, code))
        if broken >= 3:
            print("Остановлено: модель не отвечает на трёх роликах подряд", flush=True)
            break
    print(f"\nБез замечаний: {n - len(failed) if batch else 0}, посмотреть: "
          f"{', '.join(f'{v} (код {c})' for v, c in failed) or 'нечего'}")
    return next((c for _, c in failed if c != CHECKS), OK)


def run_analyze(cfg, ids=None, selection=None, links=None) -> int:
    videos, jobs, code = read_videos(cfg, ids, selection, links), [], OK
    check_batch(cfg, videos)
    for video, _ in videos:
        folder = cfg.root / "data" / video
        if not (folder / "chunks.json").is_file():
            raise PipelineError(INTEGRITY, f"{video} ещё не загружен. Сначала: draftpipe download --ids {video}")
        jobs.append((video, folder, fsio.read_json(folder / "chunks.json")["chunks"]))
    total = sum(c["end"] - c["start"] for _, _, chunks in jobs for c in chunks)
    done = spent = fresh = 0
    with keep_awake(cfg["work"]):
        for video, folder, chunks in jobs:
            t, notes = fsio.read_json(folder / "transcript.json"), []
            segments, translated = t["segments"], not str(t.get("language", "ru")).startswith("ru")
            for c in chunks:
                began = time.monotonic()
                note, new = analyze_chunk(cfg, folder, c, segments, translated)
                notes.append(note)
                done += c["end"] - c["start"]
                if new:
                    spent += time.monotonic() - began - note["waited_s"]
                    fresh += c["end"] - c["start"]
                left = f", осталось около {spent / fresh * (total - done) / 60:.0f} мин" if fresh else ""
                print(f"{done / total:4.0%} {video}, кусок {c['id']} из {len(chunks)}: карточек "
                      f"{len(note['cards'])}, под вопросом {len(note['doubtful'])}, отброшено {len(note['dropped'])}{left}", flush=True)
            fsio.write_text(cfg.root, folder / "cards.md",
                            render(video, fsio.read_json(folder / "meta.json")["title"], notes))
            if not any(n["cards"] for n in notes):
                print(f"ОШИБКА {video}: ни одной карточки с настоящей цитатой")
                code = CHECKS
            elif any(n["needs_review"] for n in notes):
                print(f"{video}: отброшено слишком много карточек, проверьте cards.md")
                code = CHECKS
            elif repaired(notes) > MAX_REPAIRED:
                print(f"{video}: модель неточно цитирует, исправлено {repaired(notes):.0%} цитат, проверьте cards.md")
                code = CHECKS
    return code


FIELDS = (("task", "Задача"), ("avoid", "Лектор не советует"), ("why", "Почему"), ("when", "Когда подходит"),
          ("when_not", "Когда не подходит"))


def repaired(notes) -> float:
    cards = [c for n in notes for c in n["cards"]]
    return sum("quote_by_model" in c for c in cards) / max(1, len(cards))


def changes(card) -> str:
    """Что заменено в цитате: «было → стало»."""
    was, now = normalize(card["quote_by_model"]).split(), normalize(card["quote"]).split()
    steps = difflib.SequenceMatcher(None, was, now, autojunk=False).get_opcodes()
    return ", ".join(f"{' '.join(was[a:b]) or '(пусто)'} → {' '.join(now[c:d]) or '(пусто)'}"
                     for kind, a, b, c, d in steps if kind != "equal")


def render(video, title, notes) -> str:
    out = [f"# {title}", "", "> ЧЕРНОВИК, НЕ ПРОВЕРЕНО. Сделано локальной моделью по субтитрам, экран не смотрелся.", "",
           ", ".join(f"{name}: {sum(len(n[key]) for n in notes)}" for name, key in
                     (("Карточек", "cards"), ("под вопросом", "doubtful"), ("отброшено", "dropped"))) +
           f", цитата исправлена: {repaired(notes):.0%}", ""]
    for n in notes:
        out += [f"## {stamp(n['chunk']['start'])}–{stamp(n['chunk']['end'])}", ""]  # summary никто не сверяет, поэтому его тут нет
        for c in n["cards"]:
            out += [f"### {c['tech']} · {c['kind']}", "", c["text"], ""]
            out += [f"- {name}: {c[key]}" for key, name in FIELDS if c[key]]
            if c["removed"]:
                out += ["- Добавила модель или перепутала, у лектора этого нет: " + "; ".join(c["removed"].values())]
            out += [f"- Цитата: «{c['quote']}»",
                    *([f"- В цитате модель ошиблась, исправлено по субтитрам: {changes(c)}"] if "quote_by_model" in c else []),
                    f"- Где: [{stamp(c['t_start'])}](https://www.youtube.com/watch?v={video}&t={int(c['t_start'])}s)", ""]
        terms = ", ".join(f"{t['as_heard']} → {t['guess']}" for t in n["suspect_terms"])
        out += [f"Возможно, неверно распознано: {terms}", ""] if terms else []
    doubts = [d for n in notes for d in n["doubtful"]]
    if doubts:
        out += ["## Под вопросом", "", "Цитаты настоящие, но проверяющая модель усомнилась в пересказе.", ""]
    for d in doubts:
        c = d["card"]
        out += [f"- **{c['tech']}** ({stamp(c['t_start'])}): {c['text']}", f"  - Цитата: «{c['quote']}»",
                f"  - Сомнение: {d['why']}"]
    return "\n".join(out) + "\n"

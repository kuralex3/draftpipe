"""Этап анализа: модель выписывает карточки, код ищет цитаты, модель вторым проходом ищет придуманное."""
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
RULES = 4  # увеличить, когда меняются проверки в коде: заметки пересчитаются
CHECK_TOKENS = 2048  # ответ проверяющего короткий
CHECK_CARDS = 4  # больше карточек за раз — проверяющий становится невнимательным
NEAR_WORDS = 45  # сколько слов лекции вокруг цитаты он видит
REASON_WORDS = 90  # причину лектор называет и дальше от цитаты
SECOND = ("prompts/retell.md", "schemas/retell.schema.json", "prompts/check.md", "schemas/check.schema.json")
RETRY_TEMPERATURE = 0.4  # при 0 ответ не зависит от seed и повтор бесполезен
CLAIM_FIELDS = ("text", "task", "avoid", "why", "when", "when_not")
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


def real_quote(quote, segments):
    """Если модель изменила в цитате одно слово из десяти, но не больше двух, возвращает слова лектора. Иначе None."""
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
    return " ".join(raw[said[place][0]:said[place + len(want) - 1][0] + 1])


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


def _items(cfg, name, rows, calls, busy) -> dict:
    """Ответ проверяющего по номерам карточек. Ответил не на все — ошибка."""
    system = (REPO / "prompts" / f"{name}.md").read_text(encoding="utf-8")
    schema = json.loads((REPO / "schemas" / f"{name}.schema.json").read_text(encoding="utf-8"))
    user = "<cards>\n" + "\n".join(_safe(json.dumps(r, ensure_ascii=False)) for r in rows) + "\n</cards>"

    def work(seed, temperature):
        answer, stats = llm.ask(cfg, system, user, schema, seed, temperature, CHECK_TOKENS, busy)
        calls.append({"pass": name} | stats)
        if sorted(v["n"] for v in answer["items"]) != [r["n"] for r in rows]:
            raise PipelineError(LLM, "проверяющий ответил не на все карточки")
        return {v["n"]: v for v in answer["items"]}, True

    return _tries(cfg, work)


def second_pass(cfg, cards, segments, calls, busy=None, translated=False) -> tuple[list, list]:
    """Модель пересказывает место лекции, не видя карточку, потом сравнивает пересказ с карточкой.

    Если показать карточку сразу, модель повторяет её слова и ошибок не находит.
    Придуманное поле переносится в removed, вся неверная карточка — под вопрос.
    """
    good, doubtful = [], []
    for at in range(0, len(cards), CHECK_CARDS):
        part = dict(enumerate(cards[at:at + CHECK_CARDS], 1))
        near = {n: _fragment(c, segments) for n, c in part.items()}
        says = _items(cfg, "retell", [{"n": n, "fragment": near[n]} for n in part], calls, busy)
        verdicts = _items(cfg, "check", [{"n": n, "fragment": near[n], "says": says[n]["says"], "card": c["text"]} for n, c in part.items()], calls, busy)
        for n, c in part.items():
            v = verdicts[n]
            wide = _fragment(c, segments, REASON_WORDS)
            removed = {k: c[k] for k in ("why", "when", "when_not") if c[k] and not translated and invented(c[k], wide)}
            c = c | {k: "" for k in removed} | {"removed": removed, "lecturer_says": says[n]["says"]}
            if v["verdict"] == "верно":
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
    fsio.write_json(cfg.root, path, result)
    return result, True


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
    return code


FIELDS = (("task", "Задача"), ("avoid", "Лектор не советует"), ("why", "Чем лучше"), ("when", "Когда подходит"),
          ("when_not", "Когда не подходит"))


def render(video, title, notes) -> str:
    out = [f"# {title}", "", "> ЧЕРНОВИК, НЕ ПРОВЕРЕНО. Сделано локальной моделью по субтитрам, экран не смотрелся.", "",
           ", ".join(f"{name}: {sum(len(n[key]) for n in notes)}" for name, key in
                     (("Карточек", "cards"), ("под вопросом", "doubtful"), ("отброшено", "dropped"))), ""]
    for n in notes:
        out += [f"## {stamp(n['chunk']['start'])}–{stamp(n['chunk']['end'])}", "", n["summary"], ""]
        for c in n["cards"]:
            out += [f"### {c['tech']} · {c['kind']}", "", c["text"], ""]
            out += [f"- {name}: {c[key]}" for key, name in FIELDS if c[key]]
            if c["removed"]:
                out += ["- Добавила модель, у лектора рядом этого нет: " + "; ".join(c["removed"].values())]
            out += [f"- Цитата: «{c['quote']}»",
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

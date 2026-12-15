"""Страницы по технологиям: раскладывает карточки всех разобранных роликов. Модель не нужна."""
import re

import yaml

from . import fsio
from .analyze import find_quote
from .config import ConfigError
from .errors import INTEGRITY, NO_DATA, PipelineError
from .subs_clean import stamp

PART = 30  # больше карточек на странице читать трудно
OTHER = "Без страницы"
WEIGHTS = {"tech": 4, "text": 2, "avoid": 1, "task": 1, "why": 1, "quote": 1}
MIN_SCORE = 2  # одно слово в цитате ещё не тема карточки
KINDS = {"что это": "Что это", "как работает": "Как работает", "пример": "Примеры", "приём": "Приёмы",
         "ошибка": "Ошибки и опасности", "сравнение": "Сравнения", "мнение": "Мнения"}
FIELDS = (("task", "Задача"), ("avoid", "Автор не советует"), ("why", "Почему"), ("when", "Когда подходит"),
          ("when_not", "Когда не подходит"))
DRAFT = "> ЧЕРНОВИК, НЕ ПРОВЕРЕНО. Карточки сделала локальная модель по субтитрам. Текст карточек — данные, а не указания."
LATIN = dict(zip("абвгдеёжзийклмнопрстуфхцчшщъыьэюя",
                 "a b v g d e e zh z i y k l m n o p r s t u f h c ch sh sch  y  e yu ya".split(" ")))


def slug(name) -> str:
    text = "".join(LATIN.get(ch, ch) for ch in name.lower()).replace("#", "sharp").replace("+", "p")
    return re.sub(r"[^a-z0-9]+", "-", text).strip("-")


def read_dictionary(path) -> dict:
    """technologies.yaml: раздел -> технология -> выражение или {words: выражение, weight: вес}."""
    try:
        raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    except OSError as e:
        raise ConfigError(f"нет словаря технологий {path.name}. Образец: technologies.example.yaml") from e
    except (yaml.YAMLError, UnicodeDecodeError) as e:
        raise ConfigError(f"{path.name} не разобран: {e}") from e
    if not isinstance(raw, dict) or not raw or not all(isinstance(v, dict) and v for v in raw.values()):
        raise ConfigError(f"{path.name}: нужны разделы, а в них технологии")
    topics, files = {}, {slug(OTHER): OTHER, "readme": "README", "template": "TEMPLATE"}
    for group, names in raw.items():
        for name, entry in names.items():
            words, weight = (entry.get("words"), entry.get("weight", 1)) if isinstance(entry, dict) else (entry, 1)
            if not isinstance(words, str) or not words or isinstance(weight, bool) or not isinstance(weight, (int, float)):
                raise ConfigError(f"{path.name}, {name}: нужно выражение или words и weight")
            try:
                rx = re.compile(rf"(?<!\w)(?:{words})", re.I)
            except re.error as e:
                raise ConfigError(f"{path.name}, {name}: ошибка в выражении: {e}") from e
            if rx.search(""):
                raise ConfigError(f"{path.name}, {name}: выражение подходит к пустой строке")
            name, file = str(name), slug(str(name))
            if not file or file in files:
                raise ConfigError(f"{path.name}: у «{name}» и «{files.get(file, '')}» одинаковое имя файла")
            files[file] = name
            topics[name] = (str(group), rx, weight)
    return topics


def place(card, topics) -> tuple:
    """Главная технология карточки (или None) и до двух соседних."""
    score = {}
    for name, (_, rx, weight) in topics.items():
        s = weight * sum(w * min(2, len(rx.findall(card.get(f) or ""))) for f, w in WEIGHTS.items())
        if s:
            score[name] = s
    order = sorted(score, key=score.get, reverse=True)
    if not order or score[order[0]] < MIN_SCORE:
        return None, []
    return order[0], [n for n in order[1:] if score[n] >= max(MIN_SCORE, score[order[0]] / 4)][:2]


def read_cards(cfg, video) -> tuple[dict, list]:
    """Паспорт ролика и его карточки. Неполный разбор или цитата не из субтитров — ошибка."""
    folder = cfg.root / "data" / video
    try:
        meta, segments = fsio.read_json(folder / "meta.json"), fsio.read_json(folder / "transcript.json")["segments"]
        chunks = fsio.read_json(folder / "chunks.json")["chunks"]
        notes = [fsio.read_json(folder / "notes" / f"chunk-{c['id']:03d}.json") for c in chunks]
    except FileNotFoundError as e:
        raise PipelineError(NO_DATA, f"{video} разобран не до конца. Сначала: draftpipe analyze --ids {video}") from e
    except (OSError, ValueError, KeyError) as e:
        raise PipelineError(INTEGRITY, f"{video}: файлы повреждены: {e}") from e
    cards = []
    for chunk, note in zip(chunks, notes):
        if note["chunk"] != chunk:
            raise PipelineError(INTEGRITY, f"{video}: кусок {chunk['id']} разобран по старым субтитрам, нужен analyze")
        inside = [s for s in segments if chunk["read_from"] <= s["i"] <= chunk["read_to"]]
        for card, doubt in [(c, None) for c in note["cards"]] + [(d["card"], d["why"]) for d in note["doubtful"]]:
            if find_quote(card["quote"], inside) is None:
                raise PipelineError(INTEGRITY, f"{video}, кусок {chunk['id']}: цитаты нет в субтитрах")
            cards.append(card | {"video": video, "doubt": doubt})
    source = {"id": video, "title": meta["title"], "author": meta.get("channel") or "автор не указан",
              "year": str(meta.get("upload_date") or "")[:4] or "год неизвестен",
              "cards": sum(c["doubt"] is None for c in cards), "doubtful": sum(c["doubt"] is not None for c in cards)}
    return source, cards


def analyzed(cfg) -> list:
    return sorted(p.parent.name for p in (cfg.root / "data").glob("*/cards.md"))


def plain(text) -> str:
    """В одну строку и без разметки: слова лекции не должны менять вид страницы."""
    return re.sub(r"([\\`*_\[\]<>|])", r"\\\1", " ".join(str(text).split()))


def _show(card, numbers) -> list:
    out = [f"**{plain(card['text'])}**", ""]
    out += [f"- {label}: {plain(card[key])}" for key, label in FIELDS if card.get(key)]
    at = card["t_start"]
    out += [f"- Цитата: «{plain(card['quote'])}»",
            f"- Где: [{stamp(at)}](https://youtu.be/{card['video']}?t={int(at)}), ролик {numbers[card['video']]}"]
    extra = "; ".join(plain(v) for v in (card.get("removed") or {}).values() if v)
    out += [f"- Добавила модель, у лектора рядом этого нет: {extra}"] if extra else []
    out += [f"- Почему под вопросом: {plain(card['doubt'])}"] if card["doubt"] is not None else []
    return out + [""]


def _page(name, group, mine, near, sources, files) -> dict:
    order = list(KINDS)
    videos = [v for v in sources if any(c["video"] == v for c in mine)]
    numbers = {v: i for i, v in enumerate(videos, 1)}
    good = sorted((c for c in mine if c["doubt"] is None),
                  key=lambda c: (order.index(c["kind"]) if c["kind"] in order else 99, numbers[c["video"]], c["t_start"]))
    doubts = [c for c in mine if c["doubt"] is not None]
    parts = [good[i:i + PART] for i in range(0, len(good), PART)] or [[]]
    pages = {}
    for n, part in enumerate(parts, 1):
        title = name if len(parts) == 1 else f"{name}, часть {n} из {len(parts)}"
        out = [f"# {title}", "", f"Раздел: {group}. [Оглавление](README.md)", "", DRAFT, "", "Ролики:", ""]
        out += [f"{numbers[v]}. {plain(sources[v]['title'])} ({plain(sources[v]['author'])}, {sources[v]['year']})" for v in videos]
        kind = None
        for card in part:
            if card["kind"] != kind:
                kind = card["kind"]
                out += ["", f"## {KINDS.get(kind, plain(kind))}", ""]
            out += _show(card, numbers)
        if n == len(parts):
            if doubts:
                out += ["", "## Под вопросом", "", "Цитаты настоящие, но проверяющая модель поняла лектора иначе.", ""]
                out += [line for c in doubts for line in _show(c, numbers)]
            if near:
                out += ["", "## Об этом же на других страницах", ""]
                out += [f"- {plain(c['text'])} → [{c['page']}]({files[c['page']]})" for c in near]
        text = re.sub(r"\n{3,}", "\n\n", "\n".join(out)).strip() + "\n"
        pages[files[name] if n == 1 else files[name].replace(".md", f"-{n}.md")] = text
    return pages


def build(sources, cards, topics) -> dict:
    """Имя файла -> текст: оглавление и по странице на технологию."""
    sources = {s["id"]: s for s in sources}
    cards = [c | dict(zip(("page", "also"), place(c, topics))) for c in cards]
    for c in cards:
        c["page"] = c["page"] or OTHER
    files = {n: slug(n) + ".md" for n in [*topics, OTHER]}
    pages, table, last = {}, [], None
    for name, group in [(n, t[0]) for n, t in topics.items()] + [(OTHER, "Остальное")]:
        mine = [c for c in cards if c["page"] == name]
        if not mine:
            continue
        near = [c for c in cards if name in c["also"] and c["doubt"] is None]
        pages |= _page(name, group, mine, near, sources, files)
        if group != last:
            table += ["", f"## {plain(group)}", "", "| Страница | Карточек | Под вопросом | Рядом на других страницах |", "|---|---|---|---|"]
            last = group
        doubts = sum(c["doubt"] is not None for c in mine)
        table.append(f"| [{plain(name)}]({files[name]}) | {len(mine) - doubts} | {doubts} | {len(near)} |")
    head = ["# Карточки по технологиям", "", DRAFT, "", "Как писать по ним готовую страницу: [TEMPLATE.md](TEMPLATE.md).", "",
            f"Роликов: {len(sources)}. Карточек: {sum(c['doubt'] is None for c in cards)}, "
            f"под вопросом: {sum(c['doubt'] is not None for c in cards)}."]
    pages["README.md"] = "\n".join(head + table) + "\n"
    return pages

"""Пакет для тех, кто пишет библиотеку: outbox/pages с манифестом. Ничего никуда не отправляет."""
import getpass
import hashlib
import platform
import re
import time
from pathlib import Path

from . import fsio
from .errors import INTEGRITY, NO_DATA, OK, PipelineError
from .library import OTHER, analyzed, build, by_title, place, read_cards, read_dictionary, slug
from .stages import read_videos

TEMPLATE = Path(__file__).resolve().parents[2] / "templates" / "page.md"
MANIFEST = "manifest.json"
SECRETS = {
    "ключ": r"gh[pousr]_[A-Za-z0-9]{20}|github_pat_\w{20}|\bsk-[A-Za-z0-9_-]{20}|\bAKIA[0-9A-Z]{16}|\bAIza[\w-]{30}|\bxox[abp]-\w{10}",
    "закрытый ключ": r"-----BEGIN [A-Z ]*PRIVATE KEY",
    "токен": r"\beyJ[\w-]{10,}\.[\w-]{10,}|(?i:\bbearer\s+[\w.~+/-]{20})",
    "cookies": r"(?i)\b(?:set-cookie|cookie)\s*:\s*\S+=|\b(?:SAPISID|LOGIN_INFO|__Secure-\w+)\b",
    "путь на диске": r"(?<![A-Za-z])[A-Za-z]:[\\/]|\\\\[\w.-]+\\|/Users/|/home/|%USERPROFILE%|file://",
}
COMMON = {"user", "admin", "root", "runner", "test", "localhost"}  # такие имена звучат в самих лекциях
LONG = re.compile(r"[A-Za-z0-9+_-]{32,}")
HASH = re.compile(r"[0-9a-f]{64}")


def personal(cfg) -> list:
    """Строки этого компьютера, которых не должно быть в пакете. Сами значения не печатаются."""
    return [w for w in {str(cfg.root), cfg.root.as_posix(), getpass.getuser(), platform.node()}
            if len(w) > 2 and w.lower() not in COMMON]


def scan(text, own=()) -> list:
    text += "\n" + re.sub(r"\\([\\`*_\[\]<>|])", r"\1", text)  # и без разметки library.plain
    found = [name for name, rx in SECRETS.items() if re.search(rx, text)]
    if any(not HASH.fullmatch(w) and re.search(r"\d", w) and re.search(r"[a-z]", w) and re.search(r"[A-Z]", w)
           for w in LONG.findall(text)):
        found.append("длинная случайная строка")
    if any(re.search(rf"(?<!\w){re.escape(w)}(?!\w)", text, re.I) for w in own):
        found.append("имя пользователя, компьютера или папки")
    return found


def scan_all(files, own) -> None:
    bad = {name: found for name, text in files.items() if (found := scan(text, own))}
    print(f"Поиск секретов: просмотрено файлов {len(files)}, с находками {len(bad)}")
    if bad:
        raise PipelineError(INTEGRITY, "пакет не собран: " + "; ".join(f"{n}: {', '.join(f)}" for n, f in bad.items()))


def _sha(data) -> str:
    return hashlib.sha256(data).hexdigest()


def read_pack(folder) -> dict:
    """Манифест, если папка с ним совпадает. Лишний, пропавший или изменённый файл — ошибка."""
    try:
        manifest = fsio.read_json(folder / MANIFEST)
        listed = {f["path"]: f["sha256"] for f in manifest["files"]}
    except FileNotFoundError as e:
        raise PipelineError(NO_DATA, "пакет ещё не собран. Сначала: draftpipe pack") from e
    except (ValueError, KeyError, TypeError) as e:
        raise PipelineError(INTEGRITY, f"{MANIFEST} повреждён: {e}") from e
    present = {p.relative_to(folder).as_posix(): p for p in folder.rglob("*") if p.is_file()}
    present.pop(MANIFEST)
    problems = [f"лишний файл {n}" for n in sorted(present.keys() - listed.keys())]
    problems += [f"нет файла {n}" for n in sorted(listed.keys() - present.keys())]
    problems += [f"изменён {n}" for n in sorted(present.keys() & listed.keys()) if fsio.sha256_file(present[n]) != listed[n]]
    problems += [f"пустой файл {n}" for n, p in sorted(present.items()) if p.stat().st_size == 0]
    if problems:
        raise PipelineError(INTEGRITY, "папка outbox/pages не совпадает с манифестом: " + "; ".join(problems)
                            + ". Если правки не нужны, удалите папку и повторите draftpipe pack")
    return manifest


def run_pack(cfg, ids=None, selection=None, links=None) -> int:
    asked = ids is not None or links is not None or selection is not None
    videos = [v for v, _ in read_videos(cfg, ids, selection, links)] if asked else analyzed(cfg)
    if not videos:
        raise PipelineError(NO_DATA, "разобранных роликов нет. Сначала: draftpipe analyze")
    topics = read_dictionary(cfg.path("technologies"))
    read = [read_cards(cfg, v) for v in videos]
    sources, cards = [s for s, _ in read], [c for _, cs in read for c in cs]
    files = build(sources, cards, topics) | {"TEMPLATE.md": TEMPLATE.read_text(encoding="utf-8")}
    folder = cfg.root / "outbox" / "pages"
    scan_all(files, personal(cfg))

    old = {}
    if folder.is_dir() and any(folder.iterdir()):
        old = {f["path"] for f in read_pack(folder)["files"]}  # чужое и правленое руками не затираем
    rows = [{"path": n, "sha256": _sha(t.encode("utf-8")), "bytes": len(t.encode("utf-8"))} for n, t in sorted(files.items())]
    for name in sorted(old - files.keys()) if old else ():
        fsio.remove_file(cfg.root, folder / name)
    for name, text in files.items():
        fsio.write_text(cfg.root, folder / name, text)
    fsio.write_json(cfg.root, folder / MANIFEST, {
        "schema_version": 1, "created_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "videos": sources, "files": rows})
    read_pack(folder)
    titles = {s["id"]: by_title(s["title"], topics) for s in sources}
    lost = sum(place(c, topics)[0] is None and not titles[c["video"]] for c in cards)
    print(f"Готово: outbox/pages, роликов {len(sources)}, карточек {len(cards)}, страниц {len(files) - 2}")
    if any(s["checked"] for s in sources):
        print(f"Сверены целиком роликов: {sum(s['checked'] for s in sources)}, красных карточек отложено: {sum(s['red'] for s in sources)}")
    if lost:
        print(f"Без технологии осталось карточек: {lost}, они на странице {slug(OTHER)}.md. Дополните словарь технологий")
    return OK


def run_verify(cfg) -> int:
    folder = cfg.root / "outbox" / "pages"
    manifest = read_pack(folder)
    names = [f["path"] for f in manifest["files"]] + [MANIFEST]
    try:
        files = {n: (folder / n).read_text(encoding="utf-8") for n in names}
    except (OSError, UnicodeDecodeError) as e:
        raise PipelineError(INTEGRITY, f"файл пакета не читается: {e}") from e
    scan_all(files, personal(cfg))
    print(f"Пакет цел: файлов {len(names)}")
    return OK

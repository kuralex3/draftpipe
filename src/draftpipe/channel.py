"""Ссылка на канал или плейлист -> data/channels/<имя>.csv, который понимает select.

Читается только список роликов: ни видео, ни звук, ни субтитры не скачиваются.
"""
import csv
import io
import json
import re
from urllib.parse import parse_qs, unquote, urlsplit

from . import fsio, ytdlp
from .config import VIDEO_ID, ConfigError
from .errors import NO_DATA, OK, PipelineError
from .select import COLUMNS, format_hms

HOSTS = ("youtube.com", "www.youtube.com", "m.youtube.com")
TABS = ("videos", "streams")  # shorts не берём
NAME = r"\w(?:[\w.·-]*\w)?"


def parse_link(text: str) -> tuple[str, str]:
    """Чистый адрес канала или плейлиста и имя его файла. Лишнее из ссылки отбрасывается."""
    text = text.strip()
    if re.fullmatch(f"@?{NAME}", text) and text.lower() not in HOSTS:
        text = "youtube.com/@" + text.lstrip("@")
    try:
        url = urlsplit(text if "://" in text else "https://" + text)
        host, parts = url.hostname, unquote(url.path).strip("/").split("/")
    except ValueError:
        host, parts = None, []
    if host in HOSTS and url.scheme in ("http", "https"):
        base = "https://www.youtube.com/"
        if parts == ["playlist"]:
            playlist = parse_qs(url.query).get("list", [""])[0]
            if re.fullmatch(r"[A-Za-z0-9_-]{10,64}", playlist):
                return f"{base}playlist?list={playlist}", f"list-{playlist}"
        if re.fullmatch(f"@{NAME}", parts[0]):
            return base + parts[0], parts[0].lower()
        if len(parts) > 1 and parts[0] == "channel" and re.fullmatch(r"UC[A-Za-z0-9_-]{22}", parts[1]):
            return base + f"channel/{parts[1]}", parts[1]
        if len(parts) > 1 and parts[0] in ("c", "user") and re.fullmatch(NAME, parts[1]):
            return base + f"{parts[0]}/{parts[1]}", f"{parts[0]}-{parts[1]}".lower()
    raise ConfigError(f"это не ссылка на канал или плейлист YouTube: {text!r}. Нужна такая: "
                      "https://www.youtube.com/@имя или https://www.youtube.com/playlist?list=...")


def parse_video(text: str) -> str:
    """id ролика из ссылки или самого id."""
    text = text.strip()
    if VIDEO_ID.fullmatch(text):
        return text
    try:
        url = urlsplit(text if "://" in text else "https://" + text)
        host, parts = url.hostname, url.path.strip("/").split("/")
    except ValueError:
        host, parts = None, []
    found = ""
    if host == "youtu.be":
        found = parts[0]
    elif host in HOSTS and parts == ["watch"]:
        found = parse_qs(url.query).get("v", [""])[0]
    elif host in HOSTS and len(parts) == 2 and parts[0] in ("live", "shorts", "embed"):
        found = parts[1]
    if not VIDEO_ID.fullmatch(found):
        raise ConfigError(f"это не ролик YouTube: {text!r}")
    return found


def list_path(cfg, link):
    return cfg.root / "data" / "channels" / f"{parse_link(link)[1]}.csv"


def run_channel(cfg, link) -> int:
    url, _ = parse_link(link)
    title, found, skipped, seen = "", [], {}, set()
    for page in [url] if "playlist?" in url else [f"{url}/{tab}" for tab in TABS]:
        print(f"Читаю {page}. Между запросами пауза, большой список займёт несколько минут...", flush=True)
        name, entries = _fetch(cfg, page)
        title = title or name
        for e in entries:
            reason = "повтор" if e["id"] in seen else _why_skip(e)
            if reason:
                skipped[reason] = skipped.get(reason, 0) + 1
                continue
            seen.add(e["id"])
            found.append(e)
    if not found:
        raise PipelineError(NO_DATA, f"по ссылке {url} не нашлось доступных роликов")

    out = io.StringIO()
    writer = csv.DictWriter(out, COLUMNS)
    writer.writeheader()
    for rank, e in enumerate(found, 1):
        # Важность роликов неизвестна: у всех уровень A, порядок как на YouTube.
        writer.writerow({"id": e["id"], "rank": rank, "tier": "A", "title": e["title"], "topic": "",
                         "upload_date": "", "duration": format_hms(int(e["duration"])),
                         "duplicate_of": "", "already_status": "не разобрано"})
    target = list_path(cfg, link)
    fsio.write_text(cfg.root, target, out.getvalue())
    total = format_hms(sum(int(e["duration"]) for e in found))
    print(f"\nИсточник: {title or url}\nроликов: {len(found)}, всего {total}")
    for reason, n in skipped.items():
        print(f"пропущено, {reason}: {n}")
    print(f"Записано в {target}")
    return OK


def _why_skip(e) -> str:
    if e.get("availability") not in (None, "public", "unlisted"):
        return "платный или закрытый доступ"
    if e.get("live_status") in ("is_upcoming", "is_live", "post_live"):
        return "ещё не вышел или идёт эфир"
    if not e.get("duration") or e["duration"] < 1:
        return "нет длительности"
    return ""


def _fetch(cfg, url) -> tuple[str, list]:
    try:
        r = ytdlp.call(cfg, ["--flat-playlist", "--dump-single-json"], url)
    except ytdlp.NoTab:
        return "", []
    try:
        data = json.loads(r.stdout)
        entries = [e for e in data["entries"] if e]
        if not all(VIDEO_ID.fullmatch(e["id"]) and isinstance(e["title"], str)
                   and isinstance(e.get("duration"), (int, float, type(None))) for e in entries):
            raise ValueError("неожиданная запись")
        return str((data.get("title") if "playlist?" in url else data.get("channel")) or ""), entries
    except (ValueError, KeyError, TypeError, AttributeError) as e:
        raise PipelineError(NO_DATA, f"{url}: YouTube ответил непонятно ({type(e).__name__})") from e

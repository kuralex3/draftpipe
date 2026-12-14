"""Выбор роликов из priority-list.csv (ТЗ §3.1, стадия 1). Итог — data/selection.json."""
import csv
import hashlib
import io
import re
from datetime import datetime
from pathlib import Path

from . import fsio
from .config import SPEC, VIDEO_ID, ConfigError
from .errors import CONFIG, OK, PipelineError
from .runner import print_table

COLUMNS = ("id", "rank", "tier", "title", "topic", "upload_date", "duration",
           "duplicate_of", "already_status")


def parse_hms(text: str) -> int:
    m = re.fullmatch(r"(\d+):([0-5]\d):([0-5]\d)", text, re.ASCII)
    seconds = int(m[1]) * 3600 + int(m[2]) * 60 + int(m[3]) if m else 0
    if not seconds:
        raise ValueError(f"длительность {text!r}, нужно Ч:ММ:СС")
    return seconds


def format_hms(seconds: int) -> str:
    return f"{seconds // 3600}:{seconds % 3600 // 60:02d}:{seconds % 60:02d}"


def read_csv(path) -> tuple[list, str]:
    """Ролики по возрастанию rank и sha256 файла. Любая непонятная строка — ошибка."""
    path = Path(path)
    try:
        raw = path.read_bytes()
        text = raw.decode("utf-8-sig")
    except OSError as e:
        raise ConfigError(f"не читается {path}: {e.strerror}") from e
    except UnicodeDecodeError as e:
        raise ConfigError(f"{path.name}: нужна кодировка UTF-8") from e

    reader = csv.DictReader(io.StringIO(text, newline=""))
    missing = [c for c in COLUMNS if c not in (reader.fieldnames or [])]
    if missing:
        raise ConfigError(f"{path.name}: нет колонок {', '.join(missing)}")
    videos, seen = [], set()
    for row in reader:
        try:
            video = _video(row)
            for key in ("id", "rank"):
                if (key, video[key]) in seen:
                    raise ValueError(f"повтор {key} {video[key]}")
                seen.add((key, video[key]))
        except ValueError as e:
            raise ConfigError(f"{path.name}, строка {reader.line_num}: {e}") from e
        videos.append(video)
    if not videos:
        raise ConfigError(f"{path.name}: нет строк с роликами")
    return sorted(videos, key=lambda v: v["rank"]), hashlib.sha256(raw).hexdigest()


def _video(row) -> dict:
    if None in row or None in row.values():
        raise ValueError("неверное число колонок")
    if not VIDEO_ID.fullmatch(row["id"]):
        raise ValueError(f"неверный id {row['id']!r}")
    if not re.fullmatch(r"[1-9]\d*", row["rank"], re.ASCII):
        raise ValueError(f"неверный rank {row['rank']!r}")
    if row["tier"] not in ("A", "B", "C"):
        raise ValueError(f"неверный tier {row['tier']!r}")
    # Колонки chapter_file и edit_file не берём: в них чужие пути.
    return {**{c: row[c] for c in COLUMNS}, "rank": int(row["rank"]),
            "duration_s": parse_hms(row["duration"])}


def pick(videos, f) -> list:
    """Фильтры действуют вместе. Список ids главнее tier, статуса, rank и дублей."""
    if f["ids"]:
        unknown = set(f["ids"]) - {v["id"] for v in videos}
        if unknown:
            raise ConfigError(f"нет в списке: {', '.join(sorted(unknown))}")
        found = [v for v in videos if v["id"] in f["ids"]]
    else:
        found = [v for v in videos
                 if v["tier"] in f["tiers"] and v["already_status"] in f["statuses"]
                 and (f["rank_from"] is None or v["rank"] >= f["rank_from"])
                 and (f["rank_to"] is None or v["rank"] <= f["rank_to"])
                 and not (f["skip_duplicates"] and v["duplicate_of"])]
    if not found:
        known = "; ".join(sorted({v["already_status"] for v in videos}))
        raise PipelineError(CONFIG, f"выбор пуст: ни один ролик не подошёл. Статусы в списке: {known}")

    # Лимит часов: остановка на первом, который не влез, чтобы не нарушить порядок rank.
    taken, seconds = [], 0
    for v in found[:f["max_videos"]]:
        seconds += v["duration_s"]
        if f["max_hours"] is not None and seconds > f["max_hours"] * 3600:
            break
        taken.append(v)
    if not taken:
        raise PipelineError(CONFIG, f"выбор пуст: {found[0]['id']} ({found[0]['duration']}) "
                                    f"длиннее лимита max_hours = {f['max_hours']}")
    return taken


def run_select(cfg, tier=None, status=None, max_videos=None, source=None) -> int:
    filters = dict(cfg["select"])
    if filters["ids"] and (tier is not None or status is not None):
        raise ConfigError("в конфиге задан select.ids, поэтому --tier и --status не действуют: "
                          "уберите что-то одно")
    given = {"tiers": None if tier is None else tier.split(","),
             "statuses": None if status is None else [status],
             "max_videos": max_videos}
    for key, value in given.items():
        if value is not None:
            error = SPEC["select"][key][1](value)
            if error:
                raise ConfigError(f"select.{key} из командной строки: {error}")
            filters[key] = value

    path = source or cfg.path("input_csv")
    videos, sha = read_csv(path)
    chosen = pick(videos, filters)
    total = sum(v["duration_s"] for v in chosen)
    target = cfg.root / "data" / "selection.json"
    fsio.write_json(cfg.root, target, {
        "schema_version": 1,
        "created_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "csv": path.name, "csv_sha256": sha, "filters": filters,
        "count": len(chosen), "duration_s": total, "videos": chosen,
    })
    print_table(("rank", "уровень", "ролик", "длит.", "дубль", "название"),
                [(v["rank"], v["tier"], v["id"], v["duration"],
                  "да" if v["duplicate_of"] else "", v["title"]) for v in chosen])
    print(f"\nВыбрано: {len(chosen)}, всего {format_hms(total)}. Записано в {target}")
    return OK

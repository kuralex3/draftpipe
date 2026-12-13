"""Команды (ТЗ §8.5). Работают doctor и status; остальные честно отказывают."""
import argparse
import sys
from pathlib import Path

from .config import load_config
from .doctor import run_doctor
from .errors import CONFIG, OK, PipelineError
from .runner import load_state, print_table

# repo/src/draftpipe/cli.py -> <root>/config/config.yaml
DEFAULT_CONFIG = Path(__file__).resolve().parents[3] / "config" / "config.yaml"

PLANNED = {"select": 2, "run": 3, "verify": 11, "pack": 11, "transfer": 12, "compare": 13}


def build_parser():
    p = argparse.ArgumentParser(prog="draftpipe", description="Конвейер черновых конспектов")
    p.add_argument("--config", default=str(DEFAULT_CONFIG), help="путь к config.yaml")
    sub = p.add_subparsers(dest="command", required=True)
    sub.add_parser("doctor", help="проверка окружения")
    sub.add_parser("status", help="таблица по роликам")

    s = sub.add_parser("select", help="выбрать ролики")
    s.add_argument("--tier")
    s.add_argument("--status")
    s.add_argument("--max-videos", type=int)

    r = sub.add_parser("run", help="прогнать ролики")
    which = r.add_mutually_exclusive_group(required=True)
    which.add_argument("--ids")
    which.add_argument("--selection")
    r.add_argument("--stage")
    r.add_argument("--force", metavar="СТАДИЯ")

    sub.add_parser("verify", help="проверить манифесты").add_argument("--ids")
    sub.add_parser("pack", help="собрать outbox").add_argument("--ids", required=True)
    sub.add_parser("transfer", help="отправить outbox")
    sub.add_parser("compare", help="помощник приёмки").add_argument("--ids", required=True)
    return p


def main(argv=None) -> int:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")
    args = build_parser().parse_args(argv)
    try:
        cfg = load_config(args.config)
        if args.command == "doctor":
            return run_doctor(cfg)
        if args.command == "status":
            return show_status(cfg)
        raise PipelineError(CONFIG, f"команда {args.command} ещё не реализована: "
                                    f"этап {PLANNED[args.command]}")
    except PipelineError as e:
        print(f"ОШИБКА (код {e.code}): {e.reason}", file=sys.stderr)
        return e.code


def show_status(cfg) -> int:
    rows, code = [], OK
    for path in sorted((cfg.root / "data").glob("*/state.json")):
        vid = path.parent.name
        try:
            stages = load_state(path, vid)["stages"]
        except PipelineError as e:
            rows.append((vid, "state", "ошибка", e.code, e.reason))
            code = e.code
            continue
        for name, s in stages.items():
            rows.append((vid, name, s.get("status", "?"), s.get("exit_code", ""), s.get("reason", "")))
    if rows:
        print_table(("ролик", "стадия", "результат", "код", "причина"), rows)
    else:
        print("Обработанных роликов пока нет")
    return code

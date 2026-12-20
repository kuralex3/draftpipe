"""Команды (ТЗ §8.5). Что ещё не готово — в PLANNED: такие команды честно отказывают."""
import argparse
import sys
from pathlib import Path

from .analyze import run_analyze, run_queue
from .asr import run_asr
from .channel import list_path, run_channel
from .config import ConfigError, load_config
from .doctor import run_doctor
from .download import run_download
from .errors import CONFIG, OK, PipelineError
from .laptop import show_mode
from .pack import run_pack, run_verify
from .runner import load_state, print_table
from .select import run_select
from .stages import run_command

# repo/src/draftpipe/cli.py -> <root>/config/config.yaml
DEFAULT_CONFIG = Path(__file__).resolve().parents[3] / "config" / "config.yaml"

PLANNED = {"transfer": 12, "compare": 13}


def build_parser():
    p = argparse.ArgumentParser(prog="draftpipe", description="Конвейер черновых конспектов")
    p.add_argument("--config", default=str(DEFAULT_CONFIG), help="путь к config.yaml")
    sub = p.add_subparsers(dest="command", required=True)
    sub.add_parser("doctor", help="проверка окружения")
    sub.add_parser("status", help="таблица по роликам")
    sub.add_parser("mode", help="показать, стал бы сторож работать прямо сейчас")

    sub.add_parser("list", aliases=["channel"], help="получить список роликов канала или плейлиста").add_argument(
        "link", help="ссылка на канал или плейлист")

    s = sub.add_parser("select", help="выбрать ролики")
    s.add_argument("--from", "--channel", dest="link", help="канал или плейлист, уже полученный командой list")
    s.add_argument("--tier", help="уровни через запятую: A или A,B")
    s.add_argument("--status")
    s.add_argument("--max-videos", type=int)

    r = sub.add_parser("run", help="прогнать ролики")
    d = sub.add_parser("download", help="загрузить субтитры многих роликов, видеокарта не нужна")
    a = sub.add_parser("analyze", help="карточки локальной моделью; без роликов — следующая партия очереди")
    a.add_argument("--skip-ready", action="store_true",
                   help="вместе с --selection: пропускать готовые и сбойные ролики, за этот список не выходить")
    s = sub.add_parser("asr", help="расшифровать звук роликов без годных субтитров; без роликов — все такие из очереди")
    s.add_argument("--allow-audio", action="store_true", help="разрешить звук этим роликам, даже если их нет в fetch.audio_ids")
    k = sub.add_parser("pack", help="собрать страницы по технологиям в outbox/pages; без роликов — все разобранные")
    for command in (r, d, a, k, s):
        which = command.add_mutually_exclusive_group(required=command not in (a, k, s))
        which.add_argument("--ids", help="ссылки на ролики или их id через запятую")
        which.add_argument("--file", help="текстовый файл: по ссылке на ролик в строке")
        which.add_argument("--selection", nargs="?", const="", help="файл выбора; без имени — data/selection.json")
    r.add_argument("--stage")
    r.add_argument("--force", metavar="СТАДИЯ")

    sub.add_parser("verify", help="проверить, что outbox/pages цела и без секретов")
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
        if args.command == "mode":
            show_mode(cfg)
            return OK
        if args.command == "status":
            return show_status(cfg)
        if args.command == "select":
            source = list_path(cfg, args.link) if args.link is not None else None
            if source and not source.is_file():
                raise ConfigError(f"этого списка ещё нет. Сначала: draftpipe list {args.link}")
            return run_select(cfg, args.tier, args.status, args.max_videos, source)
        if args.command == "analyze":
            if args.ids is None and args.selection is None and args.file is None:
                return run_queue(cfg)
            if args.skip_ready:
                if args.selection is None:
                    raise ConfigError("--skip-ready работает вместе с --selection")
                return run_queue(cfg, args.selection)
            return run_analyze(cfg, args.ids, args.selection, args.file)
        if args.command == "asr":
            return run_asr(cfg, args.ids, args.selection, args.file, args.allow_audio)
        if args.command == "pack":
            return run_pack(cfg, args.ids, args.selection, args.file)
        if args.command == "verify":
            return run_verify(cfg)
        if args.command == "download":
            return run_download(cfg, args.ids, args.selection, args.file)
        if args.command == "run":
            return run_command(cfg, args.ids, args.selection, args.stage, args.force, args.file)
        if args.command in ("list", "channel"):
            return run_channel(cfg, args.link)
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

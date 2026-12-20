"""Запуск стадий: пропуск готового, возобновление, итоговая таблица (ТЗ §3.3)."""
import sys
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Callable

from . import fsio
from .config import VIDEO_ID, Config
from .errors import CONFIG, INTEGRITY, INTERNAL, OK, PipelineError
from .log import RunLog


@dataclass
class Context:
    cfg: Config
    video_id: str
    dir: Path
    log: RunLog


@dataclass
class Stage:
    name: str
    run: Callable[[Context], None]
    # файлы в data/<id>/; функция от Context, если имя зависит от ролика
    inputs: tuple | Callable[[Context], tuple] = ()
    outputs: tuple | Callable[[Context], tuple] = ()
    config_keys: tuple = ()   # "раздел.ключ", от которых зависит результат
    extra: Callable[[Context], dict] | None = None  # sha промптов, digest модели
    always: bool = False      # никогда не пропускать (check)


@dataclass
class Result:
    video_id: str
    code: int = OK
    stage: str = ""
    reason: str = ""


def run_video(cfg, video_id, stages, force=None) -> Result:
    if not VIDEO_ID.fullmatch(video_id):
        raise PipelineError(CONFIG, f"неверный id ролика: {video_id!r}")
    names = [s.name for s in stages]
    if force is not None and force not in names:
        raise PipelineError(CONFIG, f"нет стадии {force!r}; есть: {', '.join(names)}")

    ctx = Context(cfg, video_id, cfg.root / "data" / video_id, RunLog(cfg.root))
    try:
        state = load_state(ctx.dir / "state.json", video_id)
    except PipelineError as e:
        return _failed(ctx, "state", e.code, e.reason)

    if force is None and state["stages"].get("asr", {}).get("status") == "ok" and (ctx.dir / "transcript.json").is_file():
        return Result(video_id)  # текст получен из звука: субтитры там негодные, не перетираем

    forced = False
    for stage in stages:
        forced = forced or stage.name == force
        try:
            digest = _inputs_hash(ctx, stage)
            if not forced and not stage.always and _is_done(ctx, stage, state, digest):
                ctx.log.event("stage_skip", video_id, stage=stage.name)
                continue
            # Пометка до запуска: убитый процесс оставит running, а не прежний успех.
            _save(ctx, state, stage.name, status="running", inputs_hash=digest)
            started = time.monotonic()
            stage.run(ctx)
            outputs = _hash_outputs(ctx, stage)
        except PipelineError as e:
            code, reason = e.code, e.reason
        except Exception as e:  # noqa: BLE001 — ошибка одного ролика не роняет партию
            code, reason = INTERNAL, f"{type(e).__name__}: {e}"
        else:
            seconds = round(time.monotonic() - started, 3)
            _save(ctx, state, stage.name, status="ok", exit_code=OK, inputs_hash=digest,
                  outputs=outputs, seconds=seconds)
            ctx.log.event("stage_ok", video_id, stage=stage.name, seconds=seconds)
            continue
        _save(ctx, state, stage.name, status="failed", exit_code=code, reason=reason)
        return _failed(ctx, stage.name, code, reason)
    return Result(video_id)


def run_batch(cfg, ids, stages, force=None) -> int:
    """Прогоняет все ролики. Код возврата — код первого упавшего."""
    if not ids:
        print("ОШИБКА: список роликов пуст", file=sys.stderr)
        return CONFIG
    results = []
    for video_id in ids:
        try:
            results.append(run_video(cfg, video_id, stages, force))
        except PipelineError as e:
            print(f"ОШИБКА {video_id}: {e.reason}", file=sys.stderr)
            results.append(Result(video_id, e.code, "", e.reason))
    print_table(("ролик", "результат", "причина"),
                [(r.video_id, "готово" if r.code == OK else f"код {r.code}",
                  f"{r.stage}: {r.reason}" if r.code else "") for r in results])
    return next((r.code for r in results if r.code != OK), OK)


def load_state(path, video_id) -> dict:
    if not path.exists():
        return {"schema_version": 1, "video_id": video_id, "stages": {}}
    try:
        state = fsio.read_json(path)
        if not all(isinstance(s, dict) for s in state["stages"].values()):
            raise ValueError("стадии не словари")
        return state
    except (ValueError, KeyError, TypeError, AttributeError) as e:
        raise PipelineError(INTEGRITY, f"state.json повреждён: {e}") from e


def print_table(head, rows) -> None:
    rows = [tuple(str(c).replace("\n", " ") for c in r) for r in rows]
    widths = [max(len(r[i]) for r in [head, *rows]) for i in range(len(head))]
    for r in [head, *rows]:
        print("  ".join(c.ljust(w) for c, w in zip(r, widths)).rstrip())


def _names(ctx, spec) -> tuple:
    return spec(ctx) if callable(spec) else spec


def _inputs_hash(ctx, stage) -> str:
    files = {}
    for name in _names(ctx, stage.inputs):
        path = ctx.dir / name
        if not path.is_file():
            raise PipelineError(INTEGRITY, f"нет входного файла {name}")
        files[name] = fsio.sha256_file(path)
    return fsio.sha256_json({
        "files": files,
        "config": {k: ctx.cfg.get_key(k) for k in stage.config_keys},
        "extra": stage.extra(ctx) if stage.extra else {},
    })


def _is_done(ctx, stage, state, digest) -> bool:
    saved = state["stages"].get(stage.name, {})
    if saved.get("status") != "ok" or saved.get("inputs_hash") != digest:
        return False
    outputs = saved.get("outputs", {})
    return set(outputs) == set(_names(ctx, stage.outputs)) and all(
        (ctx.dir / n).is_file() and fsio.sha256_file(ctx.dir / n) == sha
        for n, sha in outputs.items())


def _hash_outputs(ctx, stage) -> dict:
    names = _names(ctx, stage.outputs)
    missing = [n for n in names if not (ctx.dir / n).is_file()]
    if missing:
        raise PipelineError(INTERNAL, f"стадия не создала файлы: {', '.join(missing)}")
    return {n: fsio.sha256_file(ctx.dir / n) for n in names}


def _save(ctx, state, name, **fields) -> None:
    fields["at"] = datetime.now().astimezone().isoformat(timespec="seconds")
    state["stages"][name] = fields
    fsio.write_json(ctx.cfg.root, ctx.dir / "state.json", state)


def _failed(ctx, stage, code, reason) -> Result:
    ctx.log.event("stage_failed", ctx.video_id, stage=stage, exit_code=code, reason=reason)
    print(f"ОШИБКА {ctx.video_id}, стадия {stage}, код {code}: {reason}", file=sys.stderr)
    return Result(ctx.video_id, code, stage, reason)

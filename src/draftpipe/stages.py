"""Порядок готовых стадий и команда run."""
from pathlib import Path

from . import chunker, fetch, fsio, subs_clean, transcript
from .channel import parse_video
from .config import VIDEO_ID, ConfigError
from .fetch import sub_name
from .runner import Stage, run_batch


def _subs(*endings, more=()):
    return lambda ctx: (*more, *(sub_name(ctx, e) for e in endings))


STAGES = [
    Stage("meta", fetch.meta, outputs=("meta.json",)),
    Stage("subs", fetch.subs, inputs=("meta.json",), outputs=_subs("vtt"),
          config_keys=("fetch.subtitle_langs",)),
    Stage("clean", subs_clean.run, inputs=_subs("vtt", more=("meta.json",)),
          outputs=_subs("clean.json", "clean.txt", "blocks90.txt", more=("subs/clean-stats.json",)),
          config_keys=("fetch.subtitle_langs",), extra=lambda ctx: {"version": 3}),  # 3: строки перед паузой не теряются, «[музыка]» убирается
    Stage("transcript", transcript.run,
          inputs=_subs("clean.json", more=("meta.json", "subs/clean-stats.json")),
          outputs=("transcript.json", "transcript.txt"),
          config_keys=("fetch.subtitle_langs", "checks.min_coverage", "checks.max_gap_s",
                       "checks.min_cyr_ratio_ru", "checks.min_cyr_ratio_uk")),
    Stage("chunk", chunker.run, inputs=("transcript.json",), outputs=("chunks.json",),
          config_keys=("chunk.minutes", "chunk.overlap_s")),
]


def read_videos(cfg, ids=None, selection=None, links=None) -> list:
    """Пары (id, секунды); 0 — длительность неизвестна."""
    if ids is not None:
        videos = [(parse_video(i), 0) for i in ids.split(",") if i.strip()]
    elif links is not None:
        videos = [(i, 0) for i in _from_file(links)]
    else:
        videos = _from_selection(Path(selection) if selection else cfg.root / "data" / "selection.json")
    bad = [i for i, _ in videos if not VIDEO_ID.fullmatch(i)]
    if bad or not videos:
        raise ConfigError(f"неверный id ролика: {bad[0]!r}" if bad else "список роликов пуст")
    return videos


def check_batch(cfg, videos) -> None:
    most, hours = cfg["run"]["max_batch_videos"], cfg["run"]["max_batch_hours"]
    total = sum(s for _, s in videos) / 3600
    if len(videos) > most or (hours is not None and total > hours):
        raise ConfigError(f"в партии {len(videos)} роликов, {total:.1f} ч. Предел в конфиге: run.max_batch_videos = "
                          f"{most}, run.max_batch_hours = {hours}. Выберите меньше роликов")


def run_command(cfg, ids=None, selection=None, stage=None, force=None, links=None) -> int:
    videos = read_videos(cfg, ids, selection, links)
    check_batch(cfg, videos)
    stages = STAGES
    if stage is not None:
        stages = [s for s in STAGES if s.name == stage]
        if not stages:
            raise ConfigError(f"нет стадии {stage!r}; есть: {', '.join(s.name for s in STAGES)}")
    return run_batch(cfg, [i for i, _ in videos], stages, force)


def _from_file(path) -> list:
    try:
        lines = Path(path).read_text(encoding="utf-8-sig").splitlines()
    except (OSError, UnicodeDecodeError) as e:
        raise ConfigError(f"не читается {path}: нужен текстовый файл UTF-8, по ссылке в строке") from e
    ids = [parse_video(x) for x in lines if x.strip() and not x.strip().startswith("#")]
    return list(dict.fromkeys(ids))


def _from_selection(path) -> list:
    try:
        return [(str(v["id"]), int(v["duration_s"])) for v in fsio.read_json(path)["videos"]]
    except OSError as e:
        raise ConfigError(f"нет файла {path}. Сначала: draftpipe select") from e
    except (ValueError, KeyError, TypeError) as e:
        raise ConfigError(f"{path.name} повреждён, запустите select заново") from e

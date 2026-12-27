"""Конфиг: единственное место для имён моделей, порогов и путей (ТЗ §8.1).

Неизвестный ключ, неверный тип или значение вне границ — ConfigError (код 2).
"""
import math
import re
from pathlib import Path
from urllib.parse import urlsplit

import yaml

from .errors import CONFIG, PipelineError

VIDEO_ID = re.compile(r"[A-Za-z0-9_-]{11}")


class ConfigError(PipelineError):
    def __init__(self, reason):
        super().__init__(CONFIG, f"config: {reason}")


def _num(default, lo=None, hi=None, kind=(int, float), null=False):
    def check(v):
        if v is None and null:
            return None
        if isinstance(v, bool) or not isinstance(v, kind) or not math.isfinite(v):
            return "нужно целое число" if kind is int else "нужно число"
        if (lo is not None and v < lo) or (hi is not None and v > hi):
            return f"допустимо от {lo} до {hi}"
    return default, check


def _int(default, lo=None, hi=None, null=False):
    return _num(default, lo, hi, int, null)


def _flag(default):
    return default, lambda v: None if isinstance(v, bool) else "нужно true или false"


def _text(default, null=False):
    def check(v):
        if v is None and null:
            return None
        return None if isinstance(v, str) and v.strip() else "нужна непустая строка"
    return default, check


def _choice(default, *options):
    return default, lambda v: None if v in options else f"допустимо: {', '.join(options)}"


def _list(default, item=None, what="строк"):
    def check(v):
        if not isinstance(v, list) or not all(isinstance(x, str) and x for x in v):
            return f"нужен список {what}"
        if item and not all(item.fullmatch(x) for x in v):
            return f"нужен список {what}"
    return default, check


def _local_url(default):
    def check(v):
        try:
            u = urlsplit(v)
            ok = u.scheme == "http" and u.hostname in ("127.0.0.1", "localhost", "::1")
            ok = ok and not u.username and not u.query and (u.port is None or u.port > 0)
        except (ValueError, TypeError, AttributeError):
            ok = False
        return None if ok else "нужен локальный адрес, например http://127.0.0.1:11434"
    return default, check


# раздел -> ключ -> (значение по умолчанию, проверка). Относительные пути считаются от root.
SPEC = {
    "paths": {
        "root": _text(None, null=True),      # null: папка на уровень выше config/
        "input_csv": _text("input/priority-list.csv"),
        "glossary": _text("config/glossary.txt"),
        "known_names": _text("config/known-names.txt"),
        "known_topics": _text("config/known_topics.json"),
        "technologies": _text("config/technologies.yaml"),
    },
    "run": {
        "batch_order": _choice("by_stage", "by_stage", "by_video"),
        "min_free_disk_gb": _num(20, 0),
        "max_batch_videos": _int(20, 1),
        "max_batch_hours": _num(None, 0, null=True),
    },
    "download": {
        "rest_every": _int(20, 1),
        "rest_minutes": _num(10, 0),
        "stop_after_refusals": _int(3, 1),
    },
    "work": {
        "quiet_when_present": _flag(True),
        "idle_minutes": _num(10, 1),
        "busy_gpu_pct": _num(60, 1, 100),
        "game_gpu_pct": _num(40, 5, 100),
        "game_vram_mb": _int(1000, 200),
        "pause_temp_c": _num(80, 50, 85),
        "resume_temp_c": _num(70, 40, 80),
        "quiet_pause_s": _num(20, 0),
        "keep_awake": _flag(False),
    },
    "select": {
        "tiers": _list(["A"], re.compile("[ABC]"), "уровней A, B, C"),
        "statuses": _list(["не разобрано"]),
        "rank_from": _int(None, 1, null=True),
        "rank_to": _int(None, 1, null=True),
        "ids": _list([], VIDEO_ID, "id роликов"),
        "max_videos": _int(None, 1, null=True),
        "max_hours": _num(None, 0, null=True),
        "skip_duplicates": _flag(False),
    },
    "fetch": {
        "mode": _choice("auto", "auto", "both", "asr"),
        "subtitle_langs": _list(["ru-orig", "ru", "uk-orig", "uk"]),
        "sleep_requests_s": _num(5, 1),
        "sleep_subtitles_s": _num(10, 1),
        "cookies_from_browser": _text(None, null=True),
        "audio_download": _flag(False),
        "audio_ids": _list([], VIDEO_ID, "id роликов"),
        "delete_audio_after_asr": _flag(True),
        "ffmpeg_path": _text(None, null=True),
    },
    "asr": {
        "model": _text("large-v3-turbo"),
        "device": _choice("cuda", "cuda", "cpu"),
        "compute_type": _text("float16"),
        "beam_size": _int(5, 1, 20),
        "vad_filter": _flag(True),
        "condition_on_previous_text": _flag(False),
        "use_glossary_prompt": _flag(False),
        "batch_size": _int(1, 1, 32),  # больше 1 — пакетный режим faster-whisper
        "language": _text("registry"),
        "min_free_vram_mb": _int(3000, 0),
    },
    "llm": {
        "runtime": _choice("ollama", "ollama", "llama-server"),
        "parallel": _int(1, 1, 4),  # сколько кусков модель разбирает одновременно (только llama-server)
        "server_exe": _text(None, null=True),    # llama-server.exe; null — сервер запускает человек
        "server_model": _text(None, null=True),  # файл модели .gguf для него
        "base_url": _local_url("http://127.0.0.1:11434"),
        "model": _text("qwen3.5:9b-q4_K_M"),
        "num_ctx": _int(10240, 8192),
        "num_predict": _int(4096, 256),
        "temperature": _num(0, 0, 2),
        "seed": _int(42, 0),
        "think": _flag(False),
        "keep_alive": _text("5m"),
        "timeout_s": _num(600, 1),
        "min_free_vram_mb": _int(6000, 0),
        "max_cpu_offload_pct": _num(0, 0, 100),
    },
    "chunk": {
        "minutes": _num(6, 3, 15),
        "overlap_s": _num(30, 0, 120),
        "max_claims_per_chunk": _int(12, 1),
        "map_retries": _int(1, 0, 5),
        "map_version": _int(1, 1, 2),  # 2: сначала список мыслей, место цитаты по началу и концу
        "self_check": _choice("full", "full", "quick"),  # quick: только «верно» или «неверно», без пересказа
    },
    "checks": {
        "timecode_tolerance_s": _num(5, 0),
        "min_quote_words": _int(6, 6),       # K1: ослаблять нельзя
        "max_quote_words": _int(40, 6, 40),  # K1: ослаблять нельзя
        "duration_tolerance_s": _num(3, 0),
        "max_section_gap_s": _num(30, 0),
        "max_section_s": _num(1200, 1),
        "max_dropped_share": _num(0.3, 0, 1),
        "min_coverage": _num(0.95, 0, 1),
        "min_cyr_ratio_ru": _num(0.90, 0, 1),
        "min_cyr_ratio_uk": _num(0.85, 0, 1),
        "max_gap_s": _num(120, 0),
        "max_uncertain_share": _num(0.29, 0, 1),
        # Для расшифровки со звука (решение владельца 15.12): латиница там — настоящие термины,
        # а молчание на созвоне — автор пишет код. Субтитров эти пороги не касаются.
        "asr_min_cyr_ratio": _num(0.80, 0, 1),
        "asr_max_gap_s": _num(300, 0),
        "asr_max_loop_share": _num(0.02, 0, 1),  # больше вырезанных повторов — расшифровка негодна
    },
    "transfer": {
        "channel": _choice("none", "none", "drive", "git", "zip"),
        "target": _text(None, null=True),
    },
}


def defaults() -> dict:
    return {s: {k: list(d) if isinstance(d, list) else d for k, (d, _) in keys.items()}
            for s, keys in SPEC.items()}


class Config(dict):
    """Словарь разделов плюс корневая папка."""

    root: Path

    def path(self, key: str) -> Path:
        return self.root / self["paths"][key]

    def get_key(self, dotted: str):
        section, key = dotted.split(".")
        return self[section][key]


def load_config(path) -> Config:
    path = Path(path).resolve()
    try:
        raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    except OSError as e:
        raise ConfigError(f"не читается {path}: {e.strerror}") from e
    except (yaml.YAMLError, UnicodeDecodeError) as e:
        raise ConfigError(f"{path.name} не разобран: {e}") from e
    raw = {} if raw is None else raw
    if not isinstance(raw, dict):
        raise ConfigError("верхний уровень должен быть словарём разделов")

    cfg = Config(defaults())
    problems = []
    for section, values in raw.items():
        if section not in SPEC:
            problems.append(f"неизвестный раздел {section!r}")
            continue
        if values is None:
            continue
        if not isinstance(values, dict):
            problems.append(f"{section}: нужен словарь")
            continue
        for key, value in values.items():
            if key not in SPEC[section]:
                problems.append(f"неизвестный ключ {section}.{key}")
                continue
            error = SPEC[section][key][1](value)
            if error:
                problems.append(f"{section}.{key}: {error}")
            cfg[section][key] = value
    if not problems:
        problems = _cross_checks(cfg)
    if problems:
        raise ConfigError("; ".join(problems))

    root = cfg["paths"]["root"]
    cfg.root = (path.parent.parent / root).resolve() if root else path.parent.parent
    return cfg


def _cross_checks(cfg) -> list:
    out = []
    lo, hi = cfg["select"]["rank_from"], cfg["select"]["rank_to"]
    if lo and hi and lo > hi:
        out.append("select: rank_from больше rank_to")
    if cfg["checks"]["min_quote_words"] > cfg["checks"]["max_quote_words"]:
        out.append("checks: min_quote_words больше max_quote_words")
    if cfg["work"]["resume_temp_c"] >= cfg["work"]["pause_temp_c"]:
        out.append("work: resume_temp_c должна быть ниже pause_temp_c")
    # K7: промпту отведено до 0,6 контекста, ответ должен поместиться в остаток
    if cfg["llm"]["num_predict"] > 0.4 * cfg["llm"]["num_ctx"]:
        out.append("llm: num_predict больше 0,4 от num_ctx, промпту не хватит места")
    return out

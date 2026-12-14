"""Проверка окружения (ТЗ §8.2). Ничего не ставит и не меняет."""
import importlib.metadata
import json
import platform
import shutil
import subprocess
import sys
import urllib.request

from .errors import CONFIG, OK


class Probe:
    """Всё обращение к системе; в тестах подменяется."""

    def command(self, args):
        try:
            r = subprocess.run(args, capture_output=True, text=True, encoding="utf-8",
                               errors="replace", timeout=20)
        except (OSError, subprocess.TimeoutExpired):
            return None
        return r.stdout.strip() if r.returncode == 0 else None

    def package(self, name):
        try:
            return importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            return None

    def get_json(self, url):
        # Адрес локальный (проверяет config), поэтому системный прокси не нужен.
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        with opener.open(url, timeout=5) as r:
            return json.load(r)

    def free_gb(self, path):
        return shutil.disk_usage(path).free / 1024 ** 3


def run_doctor(cfg, probe=None) -> int:
    probe = probe or Probe()
    failed = []

    def report(ok, text, fix):
        print(("OK   " if ok else "НЕТ  ") + text)
        if not ok:
            print(f"     что делать: {fix}")
            failed.append(text)

    report(sys.version_info >= (3, 11), f"Python {platform.python_version()} (нужен 3.11+)",
           "установите Python 3.11 или новее: https://www.python.org/downloads/")
    for name in ("PyYAML", "jsonschema", "yt-dlp"):
        version = probe.package(name)
        report(bool(version), f"{name} {version or 'не установлен'}",
               "python -m pip install -r requirements.lock")

    _gpu(probe, report)
    need = cfg["run"]["min_free_disk_gb"]
    free = probe.free_gb(cfg.root)
    report(free >= need, f"диск: свободно {free:.0f} ГБ (нужно {need})",
           "освободите место или уменьшите run.min_free_disk_gb")
    _ollama(cfg, probe, report)

    if cfg["fetch"]["audio_download"]:
        ffmpeg = probe.command([cfg["fetch"]["ffmpeg_path"] or "ffmpeg", "-version"])
        report(bool(ffmpeg), "ffmpeg " + (ffmpeg.splitlines()[0] if ffmpeg else "не найден"),
               "установите ffmpeg (https://ffmpeg.org/download.html) или укажите fetch.ffmpeg_path")
        version = probe.package("faster-whisper")
        report(bool(version), f"faster-whisper {version or 'не установлен'}",
               "python -m pip install faster-whisper")
        print("--   расшифровка на GPU не проверена: появится на этапе 6")
    else:
        print("--   ffmpeg и Whisper не проверялись: скачивание звука выключено")
    print("--   обрезка контекста (K7) не проверена: появится на этапе 8")

    print(f"\nИтог: {'всё на месте' if not failed else f'не хватает: {len(failed)}'}")
    return CONFIG if failed else OK


def _gpu(probe, report) -> None:
    raw = probe.command(["nvidia-smi", "--query-gpu=name,driver_version,memory.total,memory.free",
                         "--format=csv,noheader,nounits"])
    try:
        name, driver, total, free = (x.strip() for x in raw.splitlines()[0].split(","))
        report(True, f"GPU {name}, драйвер {driver}, видеопамять {int(free)} из {int(total)} МБ свободно", "")
    except (AttributeError, IndexError, ValueError):
        report(False, "GPU: nvidia-smi не ответил или ответил непонятно",
               "нужна видеокарта NVIDIA с драйвером; режим без видеокарты ещё не готов")


def _ollama(cfg, probe, report) -> None:
    base, model = cfg["llm"]["base_url"].rstrip("/"), cfg["llm"]["model"]
    wanted = model if ":" in model else model + ":latest"
    try:
        version = probe.get_json(base + "/api/version")["version"]
        models = [m["name"] for m in probe.get_json(base + "/api/tags")["models"]]
        loaded = probe.get_json(base + "/api/ps")["models"]
    except (OSError, ValueError, KeyError, TypeError) as e:
        report(False, f"Ollama не отвечает на {base} ({type(e).__name__})",
               "установите и запустите Ollama: https://ollama.com/download")
        return
    report(True, f"Ollama {version}", "")
    report(wanted in models, f"модель {wanted}" + ("" if wanted in models else " не скачана"),
           f"ollama pull {wanted}")
    for m in loaded:
        if m.get("name") == wanted:
            ctx, need = m.get("context_length"), cfg["llm"]["num_ctx"]
            report(isinstance(ctx, int) and ctx >= need,
                   f"контекст загруженной модели {ctx} (нужно {need})",
                   "выгрузите модель: ollama stop, программа загрузит её с нужным контекстом")

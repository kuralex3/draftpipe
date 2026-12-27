"""Свой llama-server: запускается, когда нужен, и останавливается, когда видеокарта нужна человеку.

Ollama умеет выгрузить модель по просьбе, llama-server — нет: память освобождает только остановка программы.
"""
import ctypes
import http.client
import subprocess
import sys
import threading
import time
from pathlib import Path
from urllib.parse import urlsplit

from .errors import CONFIG, LLM, PipelineError

START_S = 180  # модель читается с диска
_lock = threading.Lock()
_process = None
_job = None
stopped = threading.Event()  # сервер остановлен нарочно: оборванный ответ — не ошибка модели


def alive(cfg) -> bool:
    url = urlsplit(cfg["llm"]["base_url"])
    conn = http.client.HTTPConnection(url.hostname, url.port or 80, timeout=5)
    try:
        conn.request("GET", "/health")
        return conn.getresponse().status == 200
    except (OSError, http.client.HTTPException):
        return False
    finally:
        conn.close()


def command(cfg) -> list:
    c, url = cfg["llm"], urlsplit(cfg["llm"]["base_url"])
    return [c["server_exe"], "-m", c["server_model"], "--host", "127.0.0.1", "--port", str(url.port),
            "-ngl", "999", "-np", str(c["parallel"]), "--kv-unified-per-slot", str(c["num_ctx"]),
            "-fa", "on", "-ctk", "q8_0", "-ctv", "q8_0", "--jinja", "--no-webui"]


def start(cfg) -> None:
    """Запускает сервер, если он ещё не работает, и ждёт готовности. Потоки разбора сюда приходят вместе."""
    global _process
    c = cfg["llm"]
    if not c["server_exe"]:
        return  # сервером управляет человек
    with _lock:
        if _process and _process.poll() is None:
            return
        for key in ("server_exe", "server_model"):
            if not c[key] or not Path(c[key]).is_file():
                raise PipelineError(CONFIG, f"llm.{key}: нет файла {c[key]}")
        if alive(cfg):
            raise PipelineError(LLM, f"по адресу {c['base_url']} уже работает чужой llama-server, остановите его")
        stopped.clear()
        flags = subprocess.CREATE_NO_WINDOW if sys.platform == "win32" else 0
        _process = subprocess.Popen(command(cfg), stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                                    stderr=subprocess.DEVNULL, creationflags=flags)
        _die_with_us(_process)
        until = time.monotonic() + START_S
        while not alive(cfg):
            if _process.poll() is not None:
                raise PipelineError(LLM, f"llama-server не запустился, код {_process.returncode}")
            if time.monotonic() > until:
                _kill()
                raise PipelineError(LLM, f"llama-server не ответил за {START_S} с")
            time.sleep(1)


def stop() -> None:
    """Освобождает видеопамять. Чужой сервер не трогает."""
    with _lock:
        if _process and _process.poll() is None:
            stopped.set()
            _kill()


def _kill() -> None:
    _process.terminate()
    try:
        _process.wait(15)
    except subprocess.TimeoutExpired:
        _process.kill()
        _process.wait(15)


def _die_with_us(process) -> None:
    """Если программу убьют, Windows сама закроет и сервер: иначе он остался бы держать видеопамять."""
    global _job
    if sys.platform != "win32":
        return

    class Limits(ctypes.Structure):  # JOBOBJECT_EXTENDED_LIMIT_INFORMATION
        _fields_ = [("times", ctypes.c_int64 * 2), ("flags", ctypes.c_uint32), ("min_ws", ctypes.c_size_t),
                    ("max_ws", ctypes.c_size_t), ("active", ctypes.c_uint32), ("affinity", ctypes.c_size_t),
                    ("priority", ctypes.c_uint32), ("scheduling", ctypes.c_uint32), ("io", ctypes.c_uint64 * 6),
                    ("memory", ctypes.c_size_t * 4)]

    k = ctypes.WinDLL("kernel32", use_last_error=True)
    k.CreateJobObjectW.restype = ctypes.c_void_p
    k.SetInformationJobObject.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p, ctypes.c_uint32]
    k.AssignProcessToJobObject.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
    if _job is None:
        _job = k.CreateJobObjectW(None, None)
        limits = Limits(flags=0x2000)  # KILL_ON_JOB_CLOSE
        k.SetInformationJobObject(_job, 9, ctypes.byref(limits), ctypes.sizeof(limits))
    k.AssignProcessToJobObject(_job, int(process._handle))

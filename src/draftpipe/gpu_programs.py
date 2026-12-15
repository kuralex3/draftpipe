"""Какие программы занимают видеокарту. Читаются только счётчики Windows, сами программы не трогаются."""
import ctypes
import os
import re
import sys
import time

OWN = {"ollama.exe", "ollama app.exe", "llama-server.exe"}
UNKNOWN = "неизвестная программа"
SYSTEM = {"dwm.exe"}  # рисует рабочий стол и всегда держит много видеопамяти
# Помощники видеокарты держат память и после закрытия игры. Игру они не заменяют: её саму видно отдельно.
HELPERS = {"nvidia overlay.exe", "nvidia app.exe", "nvidia share.exe"}
LOAD, MEMORY = r"\GPU Engine(*)\Utilization Percentage", r"\GPU Process Memory(*)\Dedicated Usage"


class _Value(ctypes.Structure):
    _fields_ = [("status", ctypes.c_ulong), ("value", ctypes.c_double)]


class _Item(ctypes.Structure):
    _fields_ = [("name", ctypes.c_wchar_p), ("value", _Value)]


class Counters:
    """Загрузка считается между двумя вызовами read(), поэтому между ними нужна пауза хотя бы в секунду."""

    def __init__(self):
        self.query, self.handles = None, []
        if sys.platform != "win32":
            return
        self.pdh, query = ctypes.windll.pdh, ctypes.c_void_p()
        if self.pdh.PdhOpenQueryW(None, None, ctypes.byref(query)):
            return
        self.query = query
        for path in (LOAD, MEMORY):
            handle = ctypes.c_void_p()
            if self.pdh.PdhAddEnglishCounterW(query, path, None, ctypes.byref(handle)):
                self.close()
                return
            self.handles.append(handle)
        self.pdh.PdhCollectQueryData(query)

    def close(self):
        if self.query:
            self.pdh.PdhCloseQuery(self.query)
        self.query = None

    def read(self) -> list | None:
        """[(программа, загрузка 3D в %, видеопамять в МБ)] без наших программ. None — узнать нельзя."""
        if not self.query or self.pdh.PdhCollectQueryData(self.query):
            return None
        raw = [self._values(h) for h in self.handles]
        return None if None in raw else combine(*raw, _name)

    def _values(self, handle):
        size, count = ctypes.c_ulong(0), ctypes.c_ulong(0)
        args = handle, 0x200, ctypes.byref(size), ctypes.byref(count)
        self.pdh.PdhGetFormattedCounterArrayW(*args, None)
        buffer = ctypes.create_string_buffer(size.value + 4096)
        size.value += 4096
        if self.pdh.PdhGetFormattedCounterArrayW(*args, buffer):
            return None
        items = ctypes.cast(buffer, ctypes.POINTER(_Item * count.value)).contents
        return [(i.name, i.value.value) for i in items if i.value.status in (0, 1)]


def combine(loads, memory, name) -> list:
    found = {}
    for kind, values in (("load", loads), ("mb", memory)):
        for instance, value in values:
            m = re.match(r"pid_(\d+)_", instance)
            if m and int(m[1]) != os.getpid() and value and (kind == "mb" or instance.endswith("engtype_3D")):
                one = found.setdefault(int(m[1]), {"load": 0, "mb": 0})
                one[kind] += value / 2 ** 20 if kind == "mb" else value
    out = [(name(pid) or UNKNOWN, round(v["load"]), round(v["mb"])) for pid, v in found.items()
           if v["load"] >= 1 or v["mb"] >= 100]
    return [p for p in out if p[0].lower() not in OWN | SYSTEM]


def _name(pid):
    kernel = ctypes.windll.kernel32
    kernel.OpenProcess.restype = ctypes.c_void_p
    handle = kernel.OpenProcess(0x1000, False, pid)  # только право узнать имя
    if not handle:
        return None
    buffer, size = ctypes.create_unicode_buffer(1024), ctypes.c_ulong(1024)
    ok = kernel.QueryFullProcessImageNameW(ctypes.c_void_p(handle), 0, buffer, ctypes.byref(size))
    kernel.CloseHandle(ctypes.c_void_p(handle))
    return os.path.basename(buffer.value) if ok else None


def heavy(programs, work) -> str | None:
    """Имя программы, которой видеокарта нужнее. Открытая, но свёрнутая игра узнаётся по видеопамяти.

    Имя рабочего стола (dwm) Windows обычно не отдаёт, поэтому память безымянных программ не считается.
    """
    for name, load, mb in programs or []:
        if load >= work["game_gpu_pct"] or (mb >= work["game_vram_mb"] and name != UNKNOWN
                                            and name.lower() not in HELPERS):
            return name.removesuffix(".exe")
    return None


class Watch:
    """Ответ на вопрос «не запустили ли игру?» для проверки каждые пару секунд."""

    def __init__(self, work):
        self.work, self.counters, self.last = work, Counters(), None

    def __call__(self) -> str | None:
        """Игра считается запущенной после двух проверок подряд, чтобы не дёргаться от случайного всплеска."""
        before, self.last = self.last, heavy(self.counters.read(), self.work)
        return self.last if before else None

    def close(self):
        self.counters.close()


def snapshot() -> list | None:
    counters = Counters()
    try:
        time.sleep(1)
        return counters.read()
    finally:
        counters.close()

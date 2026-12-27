"""Сторож: можно ли сейчас нагружать компьютер. Только смотрит, в чужие программы не вмешивается.

Настройки питания, частоты и вентиляторы не меняются.
"""
import contextlib
import ctypes
import math
import sys
import time
from dataclasses import dataclass

from . import gpu_programs
from .doctor import Probe

FULL, QUIET, PAUSE = "в полную силу", "вполсилы", "пауза"


@dataclass
class State:
    """None — узнать не удалось."""
    idle_s: float | None
    on_battery: bool | None
    fullscreen_game: bool | None
    gpu_temp: int | None
    gpu_busy: int | None   # мерить, пока наша модель не считает
    programs: list | None = None  # кто занимает видеокарту, кроме нас


def decide(s: State, work, hot=False) -> tuple[str, str]:
    """hot — прошлая пауза была из-за перегрева: тогда ждём, пока карта по-настоящему остынет."""
    if s.on_battery:
        return PAUSE, "ноутбук работает от батареи"
    if s.gpu_temp is None or s.gpu_busy is None:
        return PAUSE, "не удалось узнать температуру и загрузку видеокарты"
    limit = work["resume_temp_c"] + 1 if hot else work["pause_temp_c"]
    if s.gpu_temp >= limit:
        return PAUSE, f"видеокарта горячая: {s.gpu_temp} °C"
    game = gpu_programs.heavy(s.programs, work)
    if s.fullscreen_game or game:
        return PAUSE, f"запущена игра{': ' + game if game else ''}"
    # Своя модель в счёт не идёт: при разборе в два потока второй поток видит работу первого.
    busy = s.gpu_busy if s.programs is None else sum(load for _, load, _ in s.programs)
    if busy >= work["busy_gpu_pct"]:
        return PAUSE, f"видеокарта занята другой программой: {busy:.0f}%"
    if work["quiet_when_present"] and (s.idle_s is None or s.idle_s < work["idle_minutes"] * 60):
        return QUIET, "вы за компьютером"
    return FULL, "видеокарта свободна"


def look() -> State:
    temp, busy = gpu()
    if sys.platform != "win32":
        return State(None, None, None, temp, busy)
    return State(_idle(), _on_battery(), _fullscreen_game(), temp, busy, gpu_programs.snapshot())


def gpu(samples=3) -> tuple[int | None, int | None]:
    """Самая высокая температура и средняя загрузка за пару секунд."""
    temps, loads = [], []
    for n in range(samples):
        if n:
            time.sleep(1)
        raw = Probe().command(["nvidia-smi", "--query-gpu=temperature.gpu,utilization.gpu",
                               "--format=csv,noheader,nounits"])
        try:
            temp, load = raw.splitlines()[0].split(",")
            temps.append(math.ceil(float(temp)))  # бывает дробной
            loads.append(float(load))
        except (AttributeError, IndexError, ValueError):
            return None, None
    return max(temps), round(sum(loads) / samples)


def _idle():
    class Info(ctypes.Structure):
        _fields_ = [("size", ctypes.c_uint), ("time", ctypes.c_uint)]

    info = Info(ctypes.sizeof(Info), 0)
    if not ctypes.windll.user32.GetLastInputInfo(ctypes.byref(info)):
        return None
    # Счётчик 32-битный и раз в 49 дней начинается заново.
    return ((ctypes.windll.kernel32.GetTickCount() - info.time) & 0xFFFFFFFF) / 1000


def _on_battery():
    class Power(ctypes.Structure):
        _fields_ = [("ac", ctypes.c_ubyte), ("battery", ctypes.c_ubyte), ("percent", ctypes.c_ubyte),
                    ("saver", ctypes.c_ubyte), ("left", ctypes.c_uint), ("full", ctypes.c_uint)]

    p = Power()
    if not ctypes.windll.kernel32.GetSystemPowerStatus(ctypes.byref(p)):
        return None
    return {0: True, 1: False}.get(p.ac)


def _fullscreen_game():
    state = ctypes.c_int()
    if ctypes.windll.shell32.SHQueryUserNotificationState(ctypes.byref(state)) != 0:
        return None
    return state.value == 3  # QUNS_RUNNING_D3D_FULL_SCREEN; игры в окне ловит загрузка видеокарты


def _execution_state(flags) -> None:
    ctypes.windll.kernel32.SetThreadExecutionState(ctypes.c_uint(flags))


@contextlib.contextmanager
def keep_awake(work):
    """Не даёт Windows уснуть, пока идёт работа. Настройки питания остаются прежними."""
    if not work["keep_awake"]:
        yield
        return
    _execution_state(0x80000001)
    try:
        yield
    finally:
        _execution_state(0x80000000)


def show_mode(cfg) -> None:
    s = look()
    mode, reason = decide(s, cfg["work"])
    print(f"Сейчас программа работала бы: {mode} ({reason})")
    show = lambda v, unit="": "неизвестно" if v is None else f"{v}{unit}"
    print(f"видеокарта: {show(s.gpu_temp, ' °C')}, загрузка {show(s.gpu_busy, '%')}")
    print(f"вы не трогали клавиатуру и мышь: {show(None if s.idle_s is None else round(s.idle_s), ' с')}")

"""Очередь к видеокарте: ждём, пока сторож разрешит, и освобождаем память на время паузы."""
import time

from . import llm
from .laptop import PAUSE, QUIET, decide, gpu, look


def wait_turn(cfg, hot=False) -> float:
    """Возвращает, сколько секунд ждали человека. Остывание сюда не входит: это часть работы."""
    shown, waited = None, 0
    while True:
        mode, reason = decide(look(), cfg["work"], hot)
        if mode != PAUSE:
            if shown:
                print("Продолжаю", flush=True)
            if mode == QUIET:
                time.sleep(cfg["work"]["quiet_pause_s"])
            return waited
        kind = reason.split(":")[0]
        hot = "горячая" in kind
        if shown is None and not hot:
            llm.unload(cfg)
        if kind != shown:
            print(f"Пауза: {reason}", flush=True)
            shown = kind
        time.sleep(30)
        waited += 0 if hot else 30


def cool(cfg, busy=None) -> None:
    """Перед каждым запросом к модели: кусок — это несколько минут запросов подряд, карта успевает перегреться.

    Пауза с pause_temp_c и до resume_temp_c. Не узнали температуру — не держим: это решает wait_turn перед куском.
    """
    limit = cfg["work"]["pause_temp_c"]
    while True:
        temp, _ = gpu(1)
        if temp is None or temp < limit:
            return
        if limit == cfg["work"]["pause_temp_c"]:
            print(f"Остываю: {temp} °C", flush=True)
            limit = cfg["work"]["resume_temp_c"] + 1
        if busy and (name := busy()):
            raise llm.Interrupted(name)
        time.sleep(5)

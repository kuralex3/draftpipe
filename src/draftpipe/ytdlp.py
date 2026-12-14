"""Единственный вход в YouTube. Без аккаунта, без обходов, с паузами (ТЗ §8.3)."""
import re
import subprocess
import sys
import time

from .config import ConfigError
from .errors import NO_DATA, PipelineError

# Этими клиентами представляться нельзя. yt-dlp выбирает клиента сам, поэтому проверяем по журналу.
BANNED_CLIENT = re.compile(r"\b(tv|android|mweb|ios)", re.I)

REFUSED = "YouTube отказал"  # просит войти или ограничил частоту
requests = 0  # сколько раз обращались к YouTube за этот запуск


class NoTab(PipelineError):
    """У канала нет такой вкладки."""


def call(cfg, options, url) -> subprocess.CompletedProcess:
    global requests
    f = cfg["fetch"]
    if f["cookies_from_browser"]:
        raise ConfigError("fetch.cookies_from_browser: вход в аккаунт пока не поддерживается, уберите это значение")
    time.sleep(f["sleep_requests_s"])
    requests += 1
    args = [sys.executable, "-m", "yt_dlp", "--ignore-config", "--no-cache-dir", "--verbose",
            "--sleep-requests", str(f["sleep_requests_s"]), *options, "--", url]
    try:
        r = subprocess.run(args, capture_output=True, text=True, encoding="utf-8",
                           errors="replace", timeout=3600)
    except subprocess.TimeoutExpired as e:
        raise PipelineError(NO_DATA, f"{url}: YouTube не ответил за час") from e
    if r.returncode != 0:
        errors = [x for x in r.stderr.splitlines() if x.startswith("ERROR")] or ["yt-dlp завершился с ошибкой"]
        if re.search(r"does not have a \w+ tab$", errors[-1]):
            raise NoTab(NO_DATA, errors[-1])
        if "sign in" in errors[-1].lower():
            raise PipelineError(NO_DATA, f"{REFUSED}: просит войти в аккаунт. Обходить это программа не будет, "
                                         "попробуйте позже")
        if "429" in errors[-1]:
            raise PipelineError(NO_DATA, f"{REFUSED}: слишком много запросов, попробуйте позже")
        raise PipelineError(NO_DATA, f"{url}: {errors[-1]}")
    return r


def clients(r) -> list:
    """Какими клиентами yt-dlp представился при запросе ролика."""
    used = re.findall(r"Downloading (.+?) player API JSON", f"{r.stdout}\n{r.stderr}")
    if not used:
        raise PipelineError(NO_DATA, "не удалось узнать, каким клиентом yt-dlp обратился к YouTube")
    banned = [c for c in used if BANNED_CLIENT.search(c)]
    if banned:
        raise PipelineError(NO_DATA, f"yt-dlp выбрал запрещённый клиент: {', '.join(banned)}")
    return sorted(set(used))

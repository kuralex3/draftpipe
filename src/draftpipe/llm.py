"""Клиент Ollama: строгая форма ответа и контроль обрезки контекста (K7)."""
import http.client
import json
import select
import time
from contextlib import contextmanager
from urllib.parse import urlsplit

from jsonschema import Draft202012Validator

from . import llama
from .errors import LLM, PipelineError

CHARS_PER_TOKEN = 2.5  # грубая оценка для русского текста


class Interrupted(Exception):
    """Видеокарта понадобилась человеку, ответ модели оборван."""


class TooLong(PipelineError):
    """Модель не уложилась в отведённую длину ответа."""


def _post(cfg, path, body, timeout, busy=None):
    """busy() каждые две секунды отвечает, кому нужна видеокарта. Ответил именем — запрос обрывается."""
    url = urlsplit(cfg["llm"]["base_url"].rstrip("/") + path)
    # Прямое соединение: адрес местный, системный прокси не нужен.
    conn = http.client.HTTPConnection(url.hostname, url.port or 80, timeout=timeout)
    until = time.monotonic() + timeout
    try:
        conn.request("POST", url.path, json.dumps(body).encode("utf-8"), {"Content-Type": "application/json"})
        # Ответ приходит целиком в конце, поэтому до него соединение молчит и можно следить за игрой.
        while busy and not select.select([conn.sock], [], [], 2)[0]:
            if name := busy():
                raise Interrupted(name)  # закрытое соединение останавливает и саму модель
            if time.monotonic() > until:
                raise TimeoutError(f"нет ответа за {timeout} с")
        r = conn.getresponse()
        data = r.read()
    except (OSError, http.client.HTTPException) as e:
        if llama.stopped.is_set():  # соседний поток освободил видеокарту и остановил сервер
            raise Interrupted("модель остановлена") from e
        raise PipelineError(LLM, f"модель недоступна: {e}") from e
    finally:
        conn.close()
    if r.status != 200:
        raise PipelineError(LLM, f"Ollama ответила ошибкой {r.status}: {data[:300].decode('utf-8', 'replace')}")
    try:
        return json.loads(data)
    except ValueError as e:
        raise PipelineError(LLM, f"Ollama ответила непонятно: {e}") from e


def ask(cfg, system, user, schema, seed, temperature=None, num_predict=None, busy=None) -> tuple[dict, dict]:
    """Ответ по схеме и замеры. Любое сомнение в ответе — ошибка, а не пропуск."""
    c = cfg["llm"]
    num_predict = num_predict or c["num_predict"]
    guess = (len(system) + len(user)) / CHARS_PER_TOKEN
    if guess > 0.6 * c["num_ctx"]:
        raise PipelineError(LLM, f"кусок слишком длинный: около {guess:.0f} токенов. Уменьшите chunk.minutes")
    if c["runtime"] == "llama-server":
        text, read, stats, reason = _ask_server(cfg, system, user, schema, seed, temperature, num_predict, busy)
    else:
        text, read, stats, reason = _ask_ollama(cfg, system, user, schema, seed, temperature, num_predict, busy)
    if reason == "length":
        raise TooLong(LLM, f"модель не дописала ответ: не хватило num_predict = {num_predict}")
    if not isinstance(read, int):
        raise PipelineError(LLM, "модель не сообщила prompt_eval_count (сколько токенов прочитано), нельзя проверить, весь ли текст прочитан")
    if read < 0.5 * guess or read + num_predict > c["num_ctx"]:
        raise PipelineError(LLM, f"текст мог быть обрезан: прочитано {read} токенов, ожидалось около {guess:.0f}")
    try:
        answer = json.loads(text)
    except ValueError as e:
        raise PipelineError(LLM, "ответ модели не по форме: это не JSON") from e
    error = next(Draft202012Validator(schema).iter_errors(answer), None)
    if error:
        raise PipelineError(LLM, f"ответ модели не по форме: {error.message[:200]}")
    return answer, stats


def _ask_server(cfg, system, user, schema, seed, temperature, num_predict, busy):
    """llama-server (llama.cpp напрямую): форма ответа задаётся так же, схемой."""
    c = cfg["llm"]
    llama.start(cfg)
    r = _post(cfg, "/v1/chat/completions", {
        "model": c["model"], "stream": False, "cache_prompt": True, "max_tokens": num_predict,
        "temperature": c["temperature"] if temperature is None else temperature, "seed": seed,
        "response_format": {"type": "json_schema", "json_schema": {"name": "answer", "schema": schema, "strict": True}},
        "chat_template_kwargs": {"enable_thinking": bool(c["think"])},
        "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
    }, c["timeout_s"], busy)
    try:
        choice, usage, tm = r["choices"][0], r["usage"], r.get("timings", {})
        read = usage["prompt_tokens"]
        stats = {"read_tokens": read, "cached_tokens": tm.get("cache_n"), "written_tokens": usage["completion_tokens"],
                 "write_s": round(tm.get("predicted_ms", 0) / 1000, 2),
                 "total_s": round((tm.get("predicted_ms", 0) + tm.get("prompt_ms", 0)) / 1000, 2),
                 "draft_accepted": tm.get("draft_n_accepted"), "draft_tokens": tm.get("draft_n")}
        return choice["message"]["content"], read, stats, choice["finish_reason"]
    except (KeyError, TypeError, IndexError) as e:
        raise PipelineError(LLM, f"llama-server ответил непонятно: нет {e}") from e


def _ask_ollama(cfg, system, user, schema, seed, temperature, num_predict, busy):
    c = cfg["llm"]
    r = _post(cfg, "/api/chat", {
        "model": c["model"], "stream": False, "think": c["think"], "format": schema, "truncate": False,
        "keep_alive": c["keep_alive"],
        "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
        "options": {"num_ctx": c["num_ctx"], "num_predict": num_predict,
                    "temperature": c["temperature"] if temperature is None else temperature, "seed": seed}
                   | ({"num_gpu": 999} if c["max_cpu_offload_pct"] == 0 else {}),  # все слои на видеокарте: Ollama иначе держит запас под зрение модели и выносит слои на процессор
    }, c["timeout_s"], busy)
    try:
        text, read = r["message"]["content"], r.get("prompt_eval_count")
        stats = {"read_tokens": read, "cached_tokens": r.get("prompt_eval_cached_count"),
                 "written_tokens": r["eval_count"], "write_s": round(r["eval_duration"] / 1e9, 2),
                 "total_s": round(r["total_duration"] / 1e9, 2)}
        reason = r["done_reason"]
    except (KeyError, TypeError) as e:
        raise PipelineError(LLM, f"Ollama ответила непонятно: нет {e}") from e
    return text, read, stats, reason


def unload(cfg) -> None:
    """Освобождает видеопамять. Пустой запрос с keep_alive = 0 выгружает модель.

    llama-server так выгрузить нельзя, его приходится остановить; следующий запрос запустит его снова.
    """
    if cfg["llm"]["runtime"] == "llama-server":
        llama.stop()
        return
    _post(cfg, "/api/generate", {"model": cfg["llm"]["model"], "keep_alive": 0}, 60)


@contextmanager
def session(cfg):
    """После работы свой llama-server закрывается. Ollama выгружает модель сама, по keep_alive."""
    try:
        yield
    finally:
        if cfg["llm"]["runtime"] == "llama-server":
            llama.stop()

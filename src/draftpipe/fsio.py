"""Единственное место, где программа пишет на диск: только в data/ и outbox/.

Запись атомарная: временный файл рядом, затем переименование.
"""
import hashlib
import json
import os
import tempfile
import time
from pathlib import Path

from .errors import INTERNAL, PipelineError

WRITABLE = ("data", "outbox")


def _allowed(root, path) -> Path:
    # resolve() раскрывает "..", ссылки и junction, поэтому сравнивается настоящий путь.
    root, target = Path(root).resolve(), Path(path).resolve()
    if not any(root / name in target.parents for name in WRITABLE):
        raise PipelineError(INTERNAL, f"запись запрещена: {target}; "
                                      f"можно только в {' и '.join(n + '/' for n in WRITABLE)}")
    return target


def make_dir(root, path) -> Path:
    path = _allowed(root, path)
    path.mkdir(parents=True, exist_ok=True)
    return path


def write_bytes(root, path, data: bytes) -> None:
    path = _allowed(root, path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
        _replace(tmp, path)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise


def _replace(tmp, path, attempts=5) -> None:
    # На Windows антивирус или просмотрщик может на миг занять файл.
    for n in range(1, attempts + 1):
        try:
            os.replace(tmp, path)
            return
        except PermissionError:
            if n == attempts:
                raise
            time.sleep(0.1 * n)


def write_text(root, path, text: str) -> None:
    write_bytes(root, path, text.encode("utf-8"))


def remove_file(root, path) -> None:
    _allowed(root, path).unlink(missing_ok=True)


def write_json(root, path, obj) -> None:
    write_text(root, path, json.dumps(obj, ensure_ascii=False, indent=2) + "\n")


def append_line(root, path, line: str) -> None:
    path = _allowed(root, path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8", newline="\n") as f:
        f.write(line + "\n")


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def sha256_file(path) -> str:
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def sha256_json(obj) -> str:
    raw = json.dumps(obj, ensure_ascii=False, sort_keys=True, allow_nan=False)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()

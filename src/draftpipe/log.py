"""Журналы: logs/run-<дата>.jsonl и data/<id>/run.log. Похожее на секрет вырезается."""
import json
import re
from datetime import datetime
from pathlib import Path

_SECRET_KEY = re.compile(r"cookie|token|secret|passw|api_?key|authorization|credential", re.I)
_SECRET_TEXT = [
    re.compile(r"((?:set-)?cookie\s*:\s*)[^\r\n]+", re.I),
    re.compile(r"(authorization\s*:\s*(?:\w+\s+)?)\S+", re.I),
    re.compile(r"(\bbearer\s+)\S+", re.I),
    re.compile(r"((?:token|secret|password|passwd|api_?key)[\"']?\s*[=:]\s*[\"']?)[^\s\"'&,;]+", re.I),
]


def scrub(value, key=""):
    if _SECRET_KEY.search(str(key)):
        return "[скрыто]"
    if isinstance(value, dict):
        return {k: scrub(v, k) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [scrub(v) for v in value]
    if isinstance(value, str):
        for rx in _SECRET_TEXT:
            value = rx.sub(r"\1[скрыто]", value)
    return value


class RunLog:
    def __init__(self, root):
        self.root = Path(root)

    def event(self, event: str, video_id=None, **fields) -> None:
        now = datetime.now().astimezone()
        row = {"at": now.isoformat(timespec="seconds"), "event": event}
        if video_id:
            row["video_id"] = video_id
        row.update(scrub(fields))
        self._append(self.root / "logs" / f"run-{now:%Y-%m-%d}.jsonl",
                     json.dumps(row, ensure_ascii=False, default=str))
        if video_id:
            rest = " ".join(f"{k}={v}" for k, v in row.items()
                            if k not in ("at", "event", "video_id"))
            self._append(self.root / "data" / video_id / "run.log",
                         f"{row['at']} {event} {rest}".replace("\n", " "))

    @staticmethod
    def _append(path, line) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "a", encoding="utf-8", newline="\n") as f:
            f.write(line + "\n")

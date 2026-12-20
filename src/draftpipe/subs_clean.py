"""Очистка «катящихся» автосубтитров YouTube.

Раньше это был порт clean_vtt.py: он брал только закреплённые строки (реплики по 0,01 с). Перед паузой YouTube строку
не закрепляет, и она терялась, иногда вместе с «не». Теперь строка берётся из реплики, где она впервые произнесена.
"""
import json
import re

from . import fsio
from .fetch import sub_name

_ARROW = re.compile(r"^(\d{2}):(\d{2}):(\d{2})\.(\d{3})\s+-->\s+(\d{2}):(\d{2}):(\d{2})\.(\d{3})")
_SOUND = re.compile(r"(?:— )?\[[^\]]*\]")  # строка «[музыка]» — не речь
_TAG = re.compile(r"<[^>]+>")
_ENTITIES = (("&gt;", ">"), ("&lt;", "<"), ("&amp;", "&"), ("&nbsp;", " "), (">>", "— "))


def _plain(s) -> str:
    s = _TAG.sub("", s)
    for a, b in _ENTITIES:
        s = s.replace(a, b)
    return re.sub(r"\s+", " ", s).strip()


def parse_cues(text) -> list:
    cues, body = [], None
    for line in text.splitlines():
        m = _ARROW.match(line.strip())
        if m:
            h, mi, s, ms, h2, mi2, s2, ms2 = map(int, m.groups())
            start, end = h * 3600 + mi * 60 + s + ms / 1000, h2 * 3600 + mi2 * 60 + s2 + ms2 / 1000
            body = []
            cues.append({"start": start, "end": end, "lines": body})
        elif not line:
            body = None
        elif body is not None:
            body.append(_plain(line))  # строка из пробела важна: она значит, что на этом месте экрана пусто
    return cues


def clean(cues) -> tuple[list, int]:
    """Каждая произнесённая строка один раз, время — начало речи. Второе число — сколько раз строка висела на экране."""
    segments, held = [], 0
    for c in cues:
        if c["end"] - c["start"] <= 0.05:
            continue  # закрепление: повторяет уже сказанное
        lines = c["lines"]
        # Верхняя строка обычно осталась от прошлой реплики. Повтор после пустой строки — настоящие слова.
        if lines and lines[0] and segments and lines[0] == segments[-1]["text"]:
            lines, held = lines[1:], held + 1
        segments += [{"start": c["start"], "end": c["end"], "text": s} for s in lines if s and not _SOUND.fullmatch(s)]
    return segments, held


def stamp(t) -> str:
    t = int(max(t, 0))
    return f"{t // 3600:02d}:{t % 3600 // 60:02d}:{t % 60:02d}"


def blocks90(segments, duration) -> str:
    out = []
    for a in range(0, int(duration), 90):
        b = min(a + 90, int(duration))
        out += [f"[{stamp(a)}–{stamp(b)}]", " ".join(s["text"] for s in segments if a <= s["start"] < b), ""]
    return "\n".join(out) + "\n"


def run(ctx) -> None:
    root, meta = ctx.cfg.root, fsio.read_json(ctx.dir / "meta.json")
    text = (ctx.dir / sub_name(ctx, "vtt")).read_text(encoding="utf-8")
    segments, dropped = clean(parse_cues(text))
    fsio.write_text(root, ctx.dir / sub_name(ctx, "clean.json"), json.dumps(segments, ensure_ascii=False, indent=0))
    fsio.write_text(root, ctx.dir / sub_name(ctx, "clean.txt"),
                    "\n".join(f"[{stamp(s['start'])}] {s['text']}" for s in segments) + "\n")
    fsio.write_text(root, ctx.dir / sub_name(ctx, "blocks90.txt"), blocks90(segments, meta["duration_s"]))
    fsio.write_json(root, ctx.dir / "subs/clean-stats.json", {"held_lines": dropped})

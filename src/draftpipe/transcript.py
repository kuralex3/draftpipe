"""Единый transcript.json и проверка качества K14 (ТЗ §5.2, §6)."""
import re
import unicodedata

from . import fsio
from .errors import ASR, PipelineError
from .fetch import sub_name, track
from .subs_clean import stamp


def normalize(text) -> str:
    """Для сравнения слов: регистр, ё, знаки препинания не важны."""
    text = unicodedata.normalize("NFKC", text).lower().replace("ё", "е")
    return " ".join(re.sub(r"[\W_]+", " ", text).split())


def quality(segments, duration) -> dict:
    joined = " ".join(s["text"] for s in segments)
    letters = re.findall(r"[A-Za-zА-Яа-яЁёІіЇїЄєҐґ]", joined)
    cyrillic = re.findall(r"[А-Яа-яЁёІіЇїЄєҐґ]", joined)
    starts = [s["start"] for s in segments]
    points = [0, *starts, duration]
    return {
        "coverage": round((starts[-1] - starts[0]) / duration, 3) if segments else 0.0,
        "cyr_ratio": round(len(cyrillic) / max(len(letters), 1), 3),
        "segments": len(segments), "chars": len(joined),
        "max_gap_s": round(max(b - a for a, b in zip(points, points[1:])), 3),
        "empty_windows": [], "uncertain_share": None,
    }


def problems(segments, q, language, checks) -> list:
    if not segments:
        return ["субтитры пустые"]
    out = []
    if q["coverage"] < checks["min_coverage"]:
        out.append(f"покрытие {q['coverage']}, нужно от {checks['min_coverage']}")
    if q["max_gap_s"] > checks["max_gap_s"]:
        out.append(f"пауза без текста {q['max_gap_s']} с, допустимо {checks['max_gap_s']}")
    need = checks.get(f"min_cyr_ratio_{language}")
    if need is not None and q["cyr_ratio"] < need:
        out.append(f"доля кириллицы {q['cyr_ratio']}, нужно от {need}")
    texts = [normalize(s["text"]) for s in segments]
    for s, a, b, c in zip(segments, texts, texts[1:], texts[2:]):
        if a == b == c:
            out.append(f"зацикленный повтор на {stamp(s['start'])}: {a[:40]!r}")
            break
    return out


def run(ctx) -> None:
    duration = fsio.read_json(ctx.dir / "meta.json")["duration_s"]
    raw = fsio.read_json(ctx.dir / sub_name(ctx, "clean.json"))
    q = quality(raw, duration) | fsio.read_json(ctx.dir / "subs/clean-stats.json")
    lang = track(ctx)
    language = lang.removesuffix("-orig")
    bad = problems(raw, q, language, ctx.cfg["checks"])
    if bad:
        for name in ("transcript.json", "transcript.txt", "chunks.json"):
            fsio.remove_file(ctx.cfg.root, ctx.dir / name)  # прежний текст устарел, анализ не должен его взять
        raise PipelineError(ASR, f"субтитры не прошли проверку: {'; '.join(bad)} (needs_owner_decision: audio)")
    ends = [s["start"] for s in raw[1:]] + [duration]
    segments = [{"i": i, "start": s["start"], "end": end, "text": s["text"], "end_raw": s["end"]}
                for i, (s, end) in enumerate(zip(raw, ends))]
    fsio.write_json(ctx.cfg.root, ctx.dir / "transcript.json", {
        "schema_version": 1, "video_id": ctx.video_id, "source": f"subs:{lang}", "language": language,
        "duration_s": duration, "segments": segments, "quality": q,
        "sha256_text": fsio.sha256_json([s["text"] for s in segments]),
    })
    fsio.write_text(ctx.cfg.root, ctx.dir / "transcript.txt",
                    "\n".join(f"[{stamp(s['start'])}] {s['text']}" for s in segments) + "\n")

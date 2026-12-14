"""Нарезка transcript.json на равные куски по границам сегментов."""
import math

from . import fsio


def split(segments, duration, chunk) -> list:
    """seg_from..seg_to — сам кусок, read_from..read_to — он же с нахлёстом на соседей."""
    count = max(1, math.ceil(duration / (chunk["minutes"] * 60)))
    size, overlap = duration / count, chunk["overlap_s"]
    groups = {}
    for s in segments:
        groups.setdefault(min(int(s["start"] / size), count - 1), []).append(s)
    out = []
    for n, (_, group) in enumerate(sorted(groups.items()), 1):
        start, end = group[0]["start"], group[-1]["end"]
        near = [s["i"] for s in segments if start - overlap <= s["start"] <= end + overlap]
        out.append({"id": n, "seg_from": group[0]["i"], "seg_to": group[-1]["i"],
                    "read_from": near[0], "read_to": near[-1], "start": start, "end": end,
                    "words": sum(len(s["text"].split()) for s in group)})
    return out


def run(ctx) -> None:
    t = fsio.read_json(ctx.dir / "transcript.json")
    fsio.write_json(ctx.cfg.root, ctx.dir / "chunks.json", {
        "schema_version": 1, "video_id": ctx.video_id,
        "chunks": split(t["segments"], t["duration_s"], ctx.cfg["chunk"])})

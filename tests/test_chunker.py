import pytest

from draftpipe.chunker import split

CHUNK = {"minutes": 6, "overlap_s": 30}


def segments(duration, step=5, skip=()):
    starts = [t for t in range(0, duration, step) if not any(a <= t < b for a, b in skip)]
    return [{"i": i, "start": float(s), "end": float(e), "text": f"слово{i} ещё"}
            for i, (s, e) in enumerate(zip(starts, [*starts[1:], duration]))]


@pytest.mark.parametrize("duration", [10, 359, 361, 1655, 28620])
def test_every_segment_is_in_exactly_one_chunk(duration):
    segs = segments(duration)
    chunks = split(segs, duration, CHUNK)
    covered = [i for c in chunks for i in range(c["seg_from"], c["seg_to"] + 1)]
    assert covered == [s["i"] for s in segs]
    assert sum(c["words"] for c in chunks) == 2 * len(segs)
    assert (chunks[0]["start"], chunks[-1]["end"]) == (0, duration)
    assert [c["id"] for c in chunks] == list(range(1, len(chunks) + 1))


@pytest.mark.parametrize("duration", [1655, 2161, 28620])
def test_chunks_are_even_without_tiny_tail(duration):
    sizes = [c["end"] - c["start"] for c in split(segments(duration), duration, CHUNK)]
    assert max(sizes) <= 6 * 60 + 5
    assert min(sizes) >= max(sizes) / 2


def test_overlap_reaches_neighbours_but_not_outside():
    segs = segments(1655)
    chunks = split(segs, 1655, CHUNK)
    for c in chunks:
        assert 0 <= c["read_from"] <= c["seg_from"] and c["seg_to"] <= c["read_to"] <= segs[-1]["i"]
    a, b = chunks[0], chunks[1]
    assert segs[a["read_to"]]["start"] - a["end"] <= 30 and a["read_to"] > a["seg_to"]
    assert b["start"] - segs[b["read_from"]]["start"] <= 30 and b["read_from"] < b["seg_from"]


def test_silence_does_not_make_empty_chunk():
    segs = segments(3600, skip=[(600, 2400)])
    chunks = split(segs, 3600, CHUNK)
    assert all(c["words"] > 0 for c in chunks)
    assert sum(c["seg_to"] - c["seg_from"] + 1 for c in chunks) == len(segs)

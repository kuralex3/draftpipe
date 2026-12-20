"""Расшифровка звука: модель и YouTube подменены, видеокарта не нужна."""
from types import SimpleNamespace

import pytest

from draftpipe import asr, fsio
from draftpipe.cli import main

VID = "video000001"
WORDS = "как работает кэш и зачем он нужен там где данные читают чаще".split()


def seg(n, text=None, logprob=-0.2):
    return SimpleNamespace(start=n * 10.0, end=n * 10.0 + 9, text=text or " ".join(WORDS[n % 5:n % 5 + 6]),
                           avg_logprob=logprob, no_speech_prob=0.01, compression_ratio=1.2)


class Model:
    def __init__(self, segments, language="ru"):
        self.segments, self.language, self.calls = segments, language, []

    def transcribe(self, path, **kw):
        self.calls.append((path, kw))
        return iter(self.segments), SimpleNamespace(language=self.language)


class Calm:
    def __init__(self, answer=None):
        self.answer = answer

    def __call__(self):
        return self.answer

    def close(self):
        pass


@pytest.fixture
def box(tmp_path, monkeypatch):
    conf = tmp_path / "config" / "config.yaml"
    conf.parent.mkdir()
    conf.write_text(f"fetch:\n  audio_download: true\n  audio_ids: [{VID}]\nchunk:\n  minutes: 3\n", encoding="utf-8")
    fsio.write_json(tmp_path, tmp_path / "data" / VID / "meta.json", {"title": "Т", "duration_s": 92, "language": "ru"})
    downloads = []

    def call(cfg, options, url):
        downloads.append(options)
        folder = options[options.index("--paths") + 1]
        (tmp_path / folder / f"{url[-11:]}.m4a").write_bytes(b"sound")
        return None

    monkeypatch.setattr(asr.ytdlp, "call", call)
    monkeypatch.setattr(asr.ytdlp, "clients", lambda r: ["web"])
    monkeypatch.setattr(asr, "wait_turn", lambda cfg: 0)
    monkeypatch.setattr(asr, "Watch", lambda work: Calm())
    monkeypatch.setattr(asr, "gpu", lambda samples=1: (60, 0))
    monkeypatch.setattr(asr, "free_vram_mb", lambda: 7000)
    monkeypatch.setattr(asr.llm, "unload", lambda cfg: None)
    monkeypatch.setattr(asr, "_model", None)

    class Box:
        root, folder, fetched = tmp_path, tmp_path / "data" / VID, downloads

        def use(self, m):
            monkeypatch.setattr(asr, "model", lambda cfg: m)
            return m

        def run(self, *args):
            return main(["--config", str(conf), "asr", *args])
    return Box()


def test_transcript_and_chunks_from_sound(box, capsys):
    m = box.use(Model([seg(n) for n in range(10)]))
    assert box.run("--ids", VID) == 0
    t = fsio.read_json(box.folder / "transcript.json")
    assert t["source"] == "asr:large-v3-turbo" and t["language"] == "ru" and len(t["segments"]) == 10
    assert t["segments"][0] | {"text": ""} == {"i": 0, "start": 0.0, "end": 9.0, "text": "", "avg_logprob": -0.2,
                                               "no_speech_prob": 0.01, "compression_ratio": 1.2, "uncertain": False}
    assert t["quality"]["uncertain_share"] == 0
    assert fsio.read_json(box.folder / "chunks.json")["chunks"]
    assert fsio.read_json(box.folder / "state.json")["stages"]["asr"]["status"] == "ok"
    assert not list((box.folder / "audio").iterdir())  # звук удалён
    assert m.calls[0][1]["language"] == "ru" and m.calls[0][1]["vad_filter"] is True
    assert "-f" in box.fetched[0] and "bestaudio" in box.fetched[0][1] and "готово" in capsys.readouterr().out


def test_only_sound_is_downloaded_never_video(box):
    box.use(Model([seg(n) for n in range(10)]))
    box.run("--ids", VID)
    assert box.fetched == [[o for o in box.fetched[0]]] and not any("video" in o for o in box.fetched[0][:2])


def test_unsure_transcript_fails_and_is_not_saved(box, capsys):
    box.use(Model([seg(n, logprob=-1.5 if n < 4 else -0.2) for n in range(10)]))
    assert box.run("--ids", VID) == 4
    assert not (box.folder / "transcript.json").exists() and "неуверенных" in capsys.readouterr().out
    assert fsio.read_json(box.folder / "state.json")["stages"]["asr"]["status"] == "failed"


def test_coverage_counts_to_the_end_of_the_last_phrase(box):
    box.use(Model([seg(n) for n in range(10)]))  # последняя фраза 90–99 с
    fsio.write_json(box.root, box.folder / "meta.json", {"title": "Т", "duration_s": 100, "language": "ru"})
    assert box.run("--ids", VID) == 0
    assert fsio.read_json(box.folder / "transcript.json")["quality"]["coverage"] == 0.99


def test_rejected_transcript_is_kept_for_a_look(box):
    box.use(Model([seg(n) for n in range(3)]))
    assert box.run("--ids", VID) == 4
    kept = fsio.read_json(box.folder / "subs" / "asr-rejected.json")
    assert len(kept["segments"]) == 3 and "покрытие" in kept["problems"][0]


def test_short_loop_is_cut_and_noted(box, capsys):
    parts = [seg(n) for n in range(10)]
    loop = [seg(5, text="для черного нет")] * 3 + [seg(5, text="Для черного нет!")]
    box.use(Model(parts[:5] + loop + parts[5:] + [seg(n) for n in range(10, 200)]))
    box.run("--ids", VID)
    t = fsio.read_json(box.folder / "transcript.json")
    assert len(t["quality"]["loops_cut"]) == 2 and [s["i"] for s in t["segments"]] == list(range(len(t["segments"])))
    assert "вырезано повторов 2" in capsys.readouterr().out


def test_english_terms_and_silence_allowed_only_for_sound():
    from draftpipe.config import defaults
    d = defaults()
    c = asr.checks_for_asr(d["checks"])
    assert c["min_cyr_ratio_ru"] == 0.8 and c["max_gap_s"] == 300 and d["checks"]["min_cyr_ratio_ru"] == 0.9


def test_download_does_not_replace_text_made_from_sound(box):
    from draftpipe.config import load_config
    from draftpipe.runner import run_video
    from draftpipe.stages import STAGES
    box.use(Model([seg(n) for n in range(10)]))
    box.run("--ids", VID)
    before = (box.folder / "transcript.json").read_bytes()
    assert run_video(load_config(box.root / "config" / "config.yaml"), VID, STAGES).code == 0
    assert (box.folder / "transcript.json").read_bytes() == before


def test_looping_hallucination_fails(box):
    box.use(Model([seg(n, text="продолжение следует") for n in range(10)]))
    assert box.run("--ids", VID) == 4


def test_sound_needs_permission(box, capsys):
    other = "video000002"
    fsio.write_json(box.root, box.root / "data" / other / "meta.json", {"title": "Т", "duration_s": 92})
    box.use(Model([seg(n) for n in range(10)]))
    assert box.run("--ids", other) == 3 and box.fetched == []
    assert "needs_owner_decision: audio" in capsys.readouterr().out
    assert box.run("--ids", other, "--allow-audio") == 0


def test_switched_off_in_config_means_nothing_happens(box, tmp_path):
    (tmp_path / "config" / "config.yaml").write_text("", encoding="utf-8")
    assert box.run("--ids", VID, "--allow-audio") == 3 and box.fetched == []


def test_ready_text_is_not_redone(box):
    fsio.write_json(box.root, box.folder / "transcript.json", {"x": 1})
    m = box.use(Model([]))
    assert box.run("--ids", VID) == 0 and m.calls == [] and box.fetched == []


def test_game_interrupts_and_video_is_redone(box, monkeypatch, capsys):
    m = box.use(Model([seg(n) for n in range(10)]))
    watches = iter([Calm("game"), Calm()])
    monkeypatch.setattr(asr, "Watch", lambda work: next(watches))
    monkeypatch.setattr(asr, "CHECK_EVERY_S", 0)
    released = []
    monkeypatch.setattr(asr, "release", lambda: released.append(1))
    assert box.run("--ids", VID) == 0
    assert len(m.calls) == 2 and released and "Уступаю видеокарту" in capsys.readouterr().out


def test_heat_interrupts(box, monkeypatch, capsys):
    m = box.use(Model([seg(n) for n in range(10)]))
    temps = iter([(85, 0)])
    monkeypatch.setattr(asr, "gpu", lambda samples=1: next(temps, (60, 0)))
    monkeypatch.setattr(asr, "CHECK_EVERY_S", 0)
    assert box.run("--ids", VID) == 0 and len(m.calls) == 2 and "горячая" in capsys.readouterr().out


def test_without_ids_takes_queue_videos_without_text(box):
    fsio.write_json(box.root, box.root / "data" / "selection.json",
                    {"videos": [{"id": VID, "duration_s": 100}, {"id": "video000003", "duration_s": 5}]})
    fsio.write_json(box.root, box.root / "data" / "video000003" / "transcript.json", {"x": 1})
    m = box.use(Model([seg(n) for n in range(10)]))
    assert box.run() == 0 and len(m.calls) == 1

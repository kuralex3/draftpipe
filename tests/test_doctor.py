import pytest

from draftpipe.config import load_config
from draftpipe.doctor import Probe, run_doctor


class FakeProbe(Probe):
    def __init__(self, **over):
        self.over = over

    def command(self, args):
        if "nvidia-smi" in args[0]:
            return self.over.get("smi", "RTX 4070, 621.47, 8188, 6702")
        return self.over.get("ffmpeg", "ffmpeg version 7")

    def package(self, name):
        return self.over.get(name, "1.0")

    def get_json(self, url):
        if self.over.get("ollama_down"):
            raise OSError("connection refused")
        if url.endswith("/api/version"):
            return {"version": "0.33"}
        if url.endswith("/api/tags"):
            return {"models": [{"name": n} for n in self.over.get("models", ["m:1"])]}
        return {"models": self.over.get("ps", [])}

    def free_gb(self, path):
        return self.over.get("disk", 500.0)


@pytest.fixture
def cfg(tmp_path):
    p = tmp_path / "config" / "config.yaml"
    p.parent.mkdir()
    p.write_text("llm: {model: 'm:1'}", encoding="utf-8")
    return load_config(p)


def test_all_good(cfg, capsys):
    assert run_doctor(cfg, FakeProbe()) == 0
    assert "621.47" in capsys.readouterr().out


@pytest.mark.parametrize("over,word", [
    ({"ollama_down": True}, "Ollama"),
    ({"models": ["other:1"]}, "m:1"),
    ({"yt-dlp": None}, "yt-dlp"),
    ({"smi": None}, "GPU"),
    ({"smi": "мусор"}, "GPU"),
    ({"disk": 1.0}, "диск"),
    ({"ps": [{"name": "m:1", "context_length": 4096}]}, "4096"),
])
def test_missing_part_is_code_2(cfg, capsys, over, word):
    assert run_doctor(cfg, FakeProbe(**over)) == 2
    lines = capsys.readouterr().out.splitlines()
    bad = [x for x in lines if x.startswith("НЕТ")]
    assert "что делать: " in lines[lines.index(bad[0]) + 1]
    assert len(bad) == 1 and word in bad[0]


def test_audio_tools_needed_only_when_audio_allowed(cfg):
    p = FakeProbe(ffmpeg=None, **{"faster-whisper": None})
    assert run_doctor(cfg, p) == 0
    cfg["fetch"]["audio_download"] = True
    assert run_doctor(cfg, p) == 2


def test_model_without_tag_means_latest(cfg):
    cfg["llm"]["model"] = "m"
    assert run_doctor(cfg, FakeProbe(models=["m:latest"])) == 0

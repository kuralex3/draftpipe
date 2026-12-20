"""Метаданные, субтитры, очистка и проверка качества. YouTube подменён."""
import json
import subprocess
from pathlib import Path

import pytest

from draftpipe import fsio, ytdlp
from draftpipe.cli import main
from draftpipe.config import load_config
from draftpipe.errors import PipelineError
from draftpipe.fetch import choose_track
from draftpipe.stages import STAGES
from draftpipe.runner import run_video
from draftpipe.subs_clean import clean, parse_cues
from draftpipe.transcript import normalize, quality

VID, VID2 = "video000001", "video000002"
CLIENT = "[youtube] video000001: Downloading visionos player API JSON\n"


def stamp(t):
    return f"{int(t) // 3600:02d}:{int(t) % 3600 // 60:02d}:{t % 60:06.3f}"


def rolling(lines, step=4.0):
    """VTT в том виде, в каком его отдаёт YouTube: строка появляется по словам, затем закрепляется."""
    out, prev = ["WEBVTT", "Kind: captions", "Language: ru", ""], " "
    for n, line in enumerate(lines):
        a, b = n * step, (n + 1) * step
        first, *rest = line.split()
        words = first + "".join(f"<{stamp(a + 0.1 * i)}><c> {w}</c>" for i, w in enumerate(rest, 1))
        out += [f"{stamp(a)} --> {stamp(b - 0.01)} align:start position:0%", prev, words, "",
                f"{stamp(b - 0.01)} --> {stamp(b)} align:start position:0%", line, " ", ""]
        prev = line
    return "\n".join(out)


LINES = [f"это фраза номер {w} про {x}" for x in ("сервер", "базу", "кэш", "очередь") for w in
         "один два три четыре пять шесть семь восемь девять десять".split()]


class YouTube:
    def __init__(self):
        self.calls, self.error, self.client, self.vtt = [], None, CLIENT, rolling(LINES)
        self.meta = {"id": VID, "title": "Ролик", "duration": 160, "upload_date": "20251003", "channel": "Канал",
                     "channel_id": "UC1", "language": "ru", "availability": "public", "live_status": "not_live",
                     "subtitles": {}, "automatic_captions": {"ru-orig": [{"ext": "vtt"}], "ru": [], "en": []},
                     "formats": [{"url": "https://x/?ip=1.2.3.4"}]}

    def run(self, args, **kw):
        self.calls.append(args)
        if self.error:
            return subprocess.CompletedProcess(args, 1, "", f"ERROR: {self.error}\n")
        vid = args[-1].split("v=")[1]
        if "--dump-single-json" in args:
            return subprocess.CompletedProcess(args, 0, json.dumps(self.meta | {"id": vid}), self.client)
        if self.vtt is not None:
            folder, lang = args[args.index("--paths") + 1], args[args.index("--sub-langs") + 1]
            Path(folder, f"{vid}.{lang}.vtt").write_text(self.vtt, encoding="utf-8")
        return subprocess.CompletedProcess(args, 0, "", self.client)


@pytest.fixture
def yt(monkeypatch):
    y = YouTube()
    monkeypatch.setattr(ytdlp.subprocess, "run", y.run)
    monkeypatch.setattr(ytdlp.time, "sleep", lambda s: None)
    return y


@pytest.fixture
def cfg(tmp_path):
    p = tmp_path / "config" / "config.yaml"
    p.parent.mkdir()
    p.write_text("", encoding="utf-8")
    return load_config(p)


def conf(cfg):
    return str(cfg.root / "config" / "config.yaml")


def folder(cfg):
    return cfg.root / "data" / VID


def test_whole_way_to_transcript(cfg, yt):
    r = run_video(cfg, VID, STAGES)
    assert (r.code, r.reason) == (0, "")
    t = fsio.read_json(folder(cfg) / "transcript.json")
    assert [s["text"] for s in t["segments"]] == LINES
    assert [s["i"] for s in t["segments"]] == list(range(40))
    assert all(a["end"] == b["start"] for a, b in zip(t["segments"], t["segments"][1:]))
    assert t["segments"][-1]["end"] == 160 == t["duration_s"]
    assert (t["source"], t["language"]) == ("subs:ru-orig", "ru")
    assert t["quality"]["cyr_ratio"] == 1.0 and t["quality"]["segments"] == 40
    assert "фраза номер один" in (folder(cfg) / "transcript.txt").read_text(encoding="utf-8")
    yt.calls.clear()
    assert run_video(cfg, VID, STAGES).code == 0
    assert yt.calls == []  # повторный запуск не ходит в YouTube


def test_meta_has_no_private_links(cfg, yt):
    run_video(cfg, VID, STAGES)
    text = (folder(cfg) / "meta.json").read_text(encoding="utf-8")
    assert "1.2.3.4" not in text and '"client": [' in text and "visionos" in text


def test_commands_are_safe(cfg, yt):
    run_video(cfg, VID, STAGES)
    assert len(yt.calls) == 2
    for args in yt.calls:
        assert {"--ignore-config", "--no-cache-dir", "--skip-download"} <= set(args)
        assert args[-2] == "--"
        text = " ".join(args).lower()
        for banned in ("cookies", "player_client", "extractor-args", "proxy", "username", "password", "netrc",
                       "user-agent", "add-header", "geo-bypass", "js-runtimes", "remote-components",
                       "impersonate", "bestaudio", "extract-audio"):
            assert banned not in text


@pytest.mark.parametrize("client", ["tv", "tv downgraded", "tv_samsung", "android vr", "mweb", "ios"])
def test_banned_client_stops_the_video(cfg, yt, client):
    yt.client = CLIENT + f"[youtube] {VID}: Downloading {client} player API JSON\n"
    r = run_video(cfg, VID, STAGES)
    assert r.code == 3 and client in r.reason
    assert len(yt.calls) == 1


def test_unknown_client_stops_the_video(cfg, yt):
    yt.client = ""
    assert run_video(cfg, VID, STAGES).code == 3


def test_account_is_refused_not_ignored(cfg, yt):
    cfg["fetch"]["cookies_from_browser"] = "firefox"
    r = run_video(cfg, VID, STAGES)
    assert r.code == 2 and "cookies_from_browser" in r.reason and yt.calls == []


@pytest.mark.parametrize("auto,language,expected", [
    (["ru-orig", "ru", "en"], "ru", "ru-orig"), (["ru", "en"], "ru", "ru"),
    (["uk-orig", "uk", "ru"], "uk", "uk-orig"), (["ru", "en"], None, "ru"),
    (["en-orig", "en", "ru"], "en", None),   # ru здесь — машинный перевод
    (["en-orig", "ru"], None, None), (["ru", "en"], "en", None), ([], "ru", None),
])
def test_translated_track_is_never_chosen(auto, language, expected):
    meta = {"auto_tracks": auto, "language": language}
    if expected:
        assert choose_track(meta, ["ru-orig", "ru", "uk-orig", "uk"]) == expected
    else:
        with pytest.raises(PipelineError) as e:
            choose_track(meta, ["ru-orig", "ru", "uk-orig", "uk"])
        assert e.value.code == 3 and "needs_owner_decision: audio" in e.value.reason


@pytest.mark.parametrize("change,hint", [
    ({"duration": None}, "длительн"), ({"live_status": "is_live"}, "эфир"), ({"title": None}, "непонятно"),
    ({"automatic_captions": None}, "needs_owner_decision: audio"),
])
def test_bad_meta_is_code_3(cfg, yt, change, hint):
    yt.meta |= change
    r = run_video(cfg, VID, STAGES)
    assert r.code == 3 and hint in r.reason


@pytest.mark.parametrize("vtt", [None, "", "<html>", "WEBVTT\n\n"])
def test_bad_subtitle_file_is_not_success(cfg, yt, vtt):
    yt.vtt = vtt
    r = run_video(cfg, VID, STAGES)
    assert r.code in (3, 4) and not (folder(cfg) / "transcript.json").exists()


def test_sign_in_request_is_code_3(cfg, yt):
    yt.error = "[youtube] Sign in to confirm you're not a bot"
    r = run_video(cfg, VID, STAGES)
    assert r.code == 3 and "войти" in r.reason


def test_every_spoken_line_is_kept_once():
    segments, held = clean(parse_cues(rolling(["привет всем", "первая мысль", "привет всем"])))
    assert [s["text"] for s in segments] == ["привет всем", "первая мысль", "привет всем"] and held == 2
    assert [s["start"] for s in segments] == [0, 4, 8]


def test_line_before_a_pause_is_not_lost():
    """Перед паузой YouTube закрепляет пустую строку вместо сказанной: раньше терялось «не лезут»."""
    vtt = """WEBVTT

00:00:01.000 --> 00:00:03.000 align:start position:0%
 
другие<00:00:01.500><c> процессы</c>

00:00:03.000 --> 00:00:03.010 align:start position:0%
другие процессы
 

00:00:03.010 --> 00:00:07.000 align:start position:0%
другие процессы
туда<00:00:04.000><c> не</c><00:00:04.500><c> лезут</c>

00:00:07.000 --> 00:00:07.010 align:start position:0%
 
 

00:00:07.010 --> 00:00:09.000 align:start position:0%
 
допустим<00:00:08.000><c> если</c>

00:00:09.000 --> 00:00:12.000 align:start position:0%
допустим если
 
"""
    segments, _ = clean(parse_cues(vtt))
    assert [s["text"] for s in segments] == ["другие процессы", "туда не лезут", "допустим если"]


def test_sound_marks_are_not_speech():
    segments, _ = clean(parse_cues(rolling(["[музыка]", "— [смех]", "слово [музыка] дальше"])))
    assert [s["text"] for s in segments] == ["слово [музыка] дальше"]


def test_html_entities():
    segments, _ = clean(parse_cues(rolling(["если a &lt; b &amp; c"])))
    assert segments[0]["text"] == "если a < b & c"


def test_normalize():
    assert normalize("Ёлка, API-шлюз_2 —  «Да»!") == "елка api шлюз 2 да"


def seg(*items):
    return [{"i": i, "start": t, "end": t, "text": x} for i, (t, x) in enumerate(items)]


def test_quality_sees_gaps_at_both_ends():
    q = quality(seg((50, "раз"), (60, "два")), 100)
    assert q["max_gap_s"] == 50
    assert quality(seg((0, "раз"), (10, "два")), 100)["max_gap_s"] == 90


@pytest.mark.parametrize("lines,step,duration,hint", [
    (LINES, 4, 400, "покрытие"),
    (LINES, 200, 8000, "пауза"),
    ([f"this is english phrase {i}" for i in "abcdefghij"], 4, 40, "кириллиц"),
    (LINES[:4] + ["да да", "Да, да", "да да!"] + LINES[4:], 4, 172, "повтор"),
])
def test_gate_refuses_bad_transcript(cfg, yt, lines, step, duration, hint):
    yt.vtt, yt.meta["duration"] = rolling(lines, step), duration
    r = run_video(cfg, VID, STAGES)
    assert r.code == 4 and hint in r.reason


def selection(cfg, *videos):
    fsio.write_json(cfg.root, cfg.root / "data" / "selection.json",
                    {"schema_version": 1, "videos": [{"id": i, "duration_s": d} for i, d in videos]})


def test_run_selection(cfg, yt, capsys):
    selection(cfg, (VID, 40), (VID2, 40))
    assert main(["--config", conf(cfg), "run", "--selection"]) == 0
    assert capsys.readouterr().out.count("готово") == 2


def test_run_one_stage(cfg, yt):
    assert main(["--config", conf(cfg), "run", "--ids", VID, "--stage", "meta"]) == 0
    assert (folder(cfg) / "meta.json").is_file() and len(yt.calls) == 1
    assert main(["--config", conf(cfg), "run", "--ids", VID, "--stage", "нет"]) == 2


def test_big_batch_is_refused_before_any_request(cfg, yt, capsys):
    (cfg.root / "config" / "config.yaml").write_text("run: {max_batch_videos: 5, max_batch_hours: 10}",
                                                     encoding="utf-8")
    many = [f"video{n:06d}" for n in range(6)]
    assert main(["--config", conf(cfg), "run", "--ids", ",".join(many)]) == 2
    selection(cfg, (VID, 20000), (VID2, 20000))
    assert main(["--config", conf(cfg), "run", "--selection"]) == 2
    assert "10" in capsys.readouterr().err and yt.calls == []


def test_run_file_with_links(cfg, yt, capsys):
    links = cfg.root / "links.txt"
    links.write_text(f"# мои ролики\nhttps://youtu.be/{VID}\n\n{VID2}\nhttps://www.youtube.com/watch?v={VID}\n",
                     encoding="utf-8")
    assert main(["--config", conf(cfg), "run", "--file", str(links)]) == 0
    assert capsys.readouterr().out.count("готово") == 2
    links.write_text("не ссылка", encoding="utf-8")
    assert main(["--config", conf(cfg), "run", "--file", str(links)]) == 2
    assert main(["--config", conf(cfg), "run", "--file", str(links) + "x"]) == 2


@pytest.mark.parametrize("text", [None, "{", "{}", '{"videos": []}', '{"videos": [{"id": "../x", "duration_s": 1}]}'])
def test_bad_selection_is_code_2(cfg, yt, text):
    if text is not None:
        fsio.write_text(cfg.root, cfg.root / "data" / "selection.json", text)
    assert main(["--config", conf(cfg), "run", "--selection"]) == 2
    assert yt.calls == []


# --- download: длинная загрузка без видеокарты ---

@pytest.fixture
def naps(monkeypatch):
    from draftpipe import download
    taken = []
    monkeypatch.setattr(download.time, "sleep", taken.append)
    return taken


def many(cfg, n, seconds=160):
    ids = [f"video{i:06d}" for i in range(1, n + 1)]
    selection(cfg, *[(i, seconds) for i in ids])
    return ids


def download(cfg, *args):
    return main(["--config", conf(cfg), "download", *(args or ["--selection"])])


def test_download_takes_more_than_run_and_rests(cfg, yt, naps, capsys):
    ids = many(cfg, 45)
    assert download(cfg) == 0
    assert all((cfg.root / "data" / i / "chunks.json").is_file() for i in ids)
    assert [s for s in naps if s > 60] == [600, 600]  # после 20 и 40, но не в конце
    out = capsys.readouterr().out
    assert "[45/45] 100%" in out and "готово: 45" in out


def test_download_again_is_quick_and_without_youtube(cfg, yt, naps):
    many(cfg, 25)
    download(cfg)
    yt.calls.clear(), naps.clear()
    assert download(cfg) == 0
    assert yt.calls == [] and naps == []


def test_percent_is_by_hours_not_by_videos(cfg, yt, naps, capsys):
    selection(cfg, (VID, 900), (VID2, 100))
    download(cfg)
    assert "[1/2] 90%" in capsys.readouterr().out


def test_one_bad_video_does_not_stop_others(cfg, yt, naps, capsys):
    many(cfg, 3)
    real = yt.run

    def run(args, **kw):
        yt.error = "Video unavailable" if args[-1].endswith("000002") else None
        return real(args, **kw)

    ytdlp.subprocess.run = run  # подмена снимется вместе с monkeypatch из yt
    assert download(cfg) == 3
    out = capsys.readouterr().out
    assert "готово: 2" in out and "не получено: 1" in out and "video000002" in out


@pytest.mark.parametrize("error", ["Sign in to confirm you're not a bot", "HTTP Error 429: Too Many Requests"])
def test_stops_when_youtube_refuses_three_times(cfg, yt, naps, capsys, error):
    many(cfg, 10)
    yt.error = error
    assert download(cfg) == 3
    assert len(yt.calls) == 3
    assert "остановлена" in capsys.readouterr().out


def test_ctrl_c_is_explained_and_resumable(cfg, yt, naps, monkeypatch, capsys):
    many(cfg, 2)

    def stop(args, **kw):
        raise KeyboardInterrupt

    monkeypatch.setattr(ytdlp.subprocess, "run", stop)
    assert download(cfg) == 130
    assert "продолжит" in capsys.readouterr().out
    monkeypatch.setattr(ytdlp.subprocess, "run", yt.run)
    assert download(cfg) == 0

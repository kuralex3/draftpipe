import json
import subprocess

import pytest

from draftpipe import channel, ytdlp
from draftpipe.cli import main
from draftpipe.errors import PipelineError

ID = "UC" + "a" * 22


def entry(n, **extra):
    return {"id": f"video{n:06d}", "title": f"Ролик {n}", "duration": 60 * n, **extra}


@pytest.fixture
def conf(tmp_path):
    p = tmp_path / "config" / "config.yaml"
    p.parent.mkdir()
    p.write_text("", encoding="utf-8")
    return str(p)


@pytest.fixture
def youtube(monkeypatch):
    """Подменяет yt-dlp: вкладка -> список роликов, текст ошибки или сырой ответ."""
    tabs, calls = {"videos": [entry(1), entry(2)], "streams": [entry(3, live_status="was_live")]}, []

    def run(args, **kw):
        calls.append(args)
        answer = tabs["playlist" if "playlist?" in args[-1] else args[-1].rsplit("/", 1)[1]]
        if isinstance(answer, str):
            return subprocess.CompletedProcess(args, 1, "null", f"WARNING: x\nERROR: {answer}\n")
        out = answer if isinstance(answer, bytes) else json.dumps(
            {"channel": "Канал", "title": "Плейлист", "channel_id": ID, "entries": answer})
        return subprocess.CompletedProcess(args, 0, out if isinstance(out, str) else out.decode(), "")

    monkeypatch.setattr(ytdlp.subprocess, "run", run)
    monkeypatch.setattr(ytdlp.time, "sleep", lambda s: None)
    return tabs, calls


@pytest.mark.parametrize("text,url,name", [
    ("https://www.youtube.com/@Some.Name/videos?view=0", "https://www.youtube.com/@Some.Name", "@some.name"),
    ("youtube.com/@Some", "https://www.youtube.com/@Some", "@some"),
    ("https://m.youtube.com/@Some/", "https://www.youtube.com/@Some", "@some"),
    ("@Some", "https://www.youtube.com/@Some", "@some"),
    (" SomeName ", "https://www.youtube.com/@SomeName", "@somename"),
    (f"https://www.youtube.com/channel/{ID}", f"https://www.youtube.com/channel/{ID}", ID),
    ("https://www.youtube.com/c/Old", "https://www.youtube.com/c/Old", "c-old"),
    ("https://www.youtube.com/playlist?list=PLabcdefghij&si=x", "https://www.youtube.com/playlist?list=PLabcdefghij",
     "list-PLabcdefghij"),
    ("https://www.youtube.com/@%D0%9B%D0%B5%D0%BA%D1%86%D0%B8%D0%B8", "https://www.youtube.com/@Лекции", "@лекции"),
])
def test_link_forms(text, url, name):
    assert channel.parse_link(text) == (url, name)


@pytest.mark.parametrize("bad", [
    "", "https://example.com/@Some", "https://youtube.com.evil.com/@Some", "https://www.youtube.com/",
    "https://www.youtube.com/watch?v=video000001", "https://youtu.be/video000001", "--exec", "@../../x",
    "https://www.youtube.com/channel/123", "https://www.youtube.com/playlist", "https://youtube.com/playlist?list=../x", "file:///c:/x",
])
def test_not_a_channel_is_code_2(bad):
    with pytest.raises(PipelineError) as e:
        channel.parse_link(bad)
    assert e.value.code == 2


def test_channel_then_select(conf, tmp_path, youtube, capsys):
    assert main(["--config", conf, "channel", "@Some"]) == 0
    out = capsys.readouterr().out
    assert "Канал" in out and "3" in out and "0:06:00" in out
    assert (tmp_path / "data" / "channels" / "@some.csv").is_file()
    assert main(["--config", conf, "select", "--channel", "https://youtube.com/@Some", "--max-videos", "2"]) == 0
    saved = json.loads((tmp_path / "data" / "selection.json").read_text(encoding="utf-8"))
    assert [v["id"] for v in saved["videos"]] == ["video000001", "video000002"]
    assert saved["csv"] == "@some.csv"


def test_playlist(conf, tmp_path, youtube, capsys):
    youtube[0]["playlist"] = [entry(7), entry(3)]
    link = "https://www.youtube.com/playlist?list=PLabcdefghij"
    assert main(["--config", conf, "list", link]) == 0
    assert "Плейлист" in capsys.readouterr().out and len(youtube[1]) == 1
    assert main(["--config", conf, "select", "--from", link]) == 0
    saved = json.loads((tmp_path / "data" / "selection.json").read_text(encoding="utf-8"))
    assert [v["id"] for v in saved["videos"]] == ["video000007", "video000003"]


@pytest.mark.parametrize("text", [
    "video000001", " https://www.youtube.com/watch?v=video000001&t=5s ", "youtu.be/video000001?si=x",
    "https://www.youtube.com/live/video000001", "https://m.youtube.com/watch?app=x&v=video000001",
])
def test_video_links(text):
    assert channel.parse_video(text) == "video000001"


@pytest.mark.parametrize("bad", ["", "https://example.com/watch?v=video000001", "https://www.youtube.com/@Some",
                                 "https://www.youtube.com/watch", "https://youtu.be/short", "--exec"])
def test_not_a_video_is_code_2(bad):
    with pytest.raises(PipelineError) as e:
        channel.parse_video(bad)
    assert e.value.code == 2


def test_command_to_youtube_is_safe(conf, youtube):
    main(["--config", conf, "channel", "@Some"])
    for args in youtube[1]:
        assert {"--ignore-config", "--flat-playlist", "--no-cache-dir"} <= set(args)
        assert args[args.index("--sleep-requests") + 1] == "5"
        assert args[-2] == "--" and args[-1].startswith("https://www.youtube.com/")
        text = " ".join(args).lower()
        for banned in ("cookies", "player_client", "extractor-args", "proxy", "username", "js-runtimes",
                       "remote-components", "user-agent", "add-header", "geo-bypass", "impersonate"):
            assert banned not in text


def test_unusable_videos_are_counted_not_lost(conf, youtube, capsys):
    youtube[0]["videos"] = [entry(1), entry(4, availability="subscriber_only"), entry(5, live_status="is_upcoming"),
                            entry(6) | {"duration": None}, entry(1)]
    assert main(["--config", conf, "channel", "@Some"]) == 0
    out = capsys.readouterr().out
    assert "роликов: 2" in out
    assert "платный или закрытый доступ: 1" in out and "ещё не вышел или идёт эфир: 1" in out
    assert "нет длительности: 1" in out and "повтор: 1" in out


def test_missing_streams_tab_is_fine(conf, youtube):
    youtube[0]["streams"] = "[youtube:tab] @Some: This channel does not have a streams tab"
    assert main(["--config", conf, "channel", "@Some"]) == 0


@pytest.mark.parametrize("tab", ["videos", "streams"])
@pytest.mark.parametrize("answer,hint", [
    ("[youtube:tab] HTTP Error 404: Not Found", "404"),
    ("Sign in to confirm you're not a bot", "войти"),
    (b"null", "непонятно"), (b"<html>", "непонятно"), (b'{"entries": [{"id": 5}]}', "непонятно"),
])
def test_failure_is_code_3_and_keeps_old_list(conf, tmp_path, youtube, capsys, tab, answer, hint):
    main(["--config", conf, "channel", "@Some"])
    old = (tmp_path / "data" / "channels" / "@some.csv").read_bytes()
    youtube[0][tab] = answer
    assert main(["--config", conf, "channel", "@Some"]) == 3
    assert hint in capsys.readouterr().err
    assert (tmp_path / "data" / "channels" / "@some.csv").read_bytes() == old


def test_empty_channel_is_code_3(conf, tmp_path, youtube):
    youtube[0].update(videos=[], streams=[])
    assert main(["--config", conf, "channel", "@Some"]) == 3
    assert not (tmp_path / "data").exists()


def test_select_before_channel_explains(conf, capsys):
    assert main(["--config", conf, "select", "--channel", "@Some"]) == 2
    assert "draftpipe list @Some" in capsys.readouterr().err

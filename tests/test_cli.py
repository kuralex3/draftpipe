import pytest

from draftpipe import fsio
from draftpipe.cli import main


@pytest.fixture
def conf(tmp_path):
    p = tmp_path / "config" / "config.yaml"
    p.parent.mkdir()
    p.write_text("", encoding="utf-8")
    return str(p)


@pytest.mark.parametrize("args", [
    ["select"], ["run", "--ids", "k9WO7zO9aPY"], ["verify"],
    ["pack", "--ids", "k9WO7zO9aPY"], ["transfer"], ["compare", "--ids", "k9WO7zO9aPY"],
])
def test_unfinished_commands_fail_loudly(conf, args, capsys):
    assert main(["--config", conf, *args]) == 2
    assert "не реализован" in capsys.readouterr().err


def test_status_shows_saved_result(conf, tmp_path, capsys):
    fsio.write_json(tmp_path, tmp_path / "data" / "k9WO7zO9aPY" / "state.json", {
        "schema_version": 1, "video_id": "k9WO7zO9aPY",
        "stages": {"meta": {"status": "failed", "exit_code": 3, "reason": "нет сети"}}})
    assert main(["--config", conf, "status"]) == 0
    out = capsys.readouterr().out
    assert "k9WO7zO9aPY" in out and "meta" in out and "нет сети" in out


def test_status_empty(conf, capsys):
    assert main(["--config", conf, "status"]) == 0
    assert "нет" in capsys.readouterr().out.lower()


def test_no_command_is_code_2(conf):
    with pytest.raises(SystemExit) as e:
        main(["--config", conf])
    assert e.value.code == 2

"""Конвейер пишет только в data/ и outbox/; любой другой путь — ошибка."""
import ast
import subprocess
import sys
from pathlib import Path

import pytest

import draftpipe
from draftpipe import fsio
from draftpipe.config import load_config
from draftpipe.errors import PipelineError
from draftpipe.log import RunLog
from draftpipe.runner import Stage, run_video

VID = "video000001"
WRITERS = [
    lambda root, p: fsio.write_bytes(root, p, b"x"),
    lambda root, p: fsio.write_text(root, p, "x"),
    lambda root, p: fsio.write_json(root, p, {}),
    lambda root, p: fsio.append_line(root, p, "x"),
]


def files(folder):
    return sorted(p.relative_to(folder).as_posix() for p in folder.rglob("*"))


@pytest.mark.parametrize("write", WRITERS)
@pytest.mark.parametrize("good", ["data/a.txt", f"data/{VID}/a.txt", f"outbox/{VID}/a.txt"])
def test_allowed(tmp_path, write, good):
    write(tmp_path, tmp_path / good)
    assert (tmp_path / good).is_file()


@pytest.mark.parametrize("write", WRITERS)
@pytest.mark.parametrize("bad", [
    "a.txt", "config/config.yaml", "input/a.csv", "logs/a.jsonl", "repo/a.py",
    "data", "outbox", "data2/a.txt", "data/../a.txt", "data/../../a.txt", "outbox/../config/a",
])
def test_forbidden_and_nothing_is_created(tmp_path, write, bad):
    root = tmp_path / "root"
    root.mkdir()
    with pytest.raises(PipelineError) as e:
        write(root, root / bad)
    assert "запись запрещена" in e.value.reason
    assert files(tmp_path) == ["root"]


@pytest.mark.parametrize("write", WRITERS)
def test_other_folder_and_relative_path_are_forbidden(tmp_path, write, monkeypatch):
    root, other = tmp_path / "root", tmp_path / "other"
    root.mkdir()
    other.mkdir()
    monkeypatch.chdir(other)
    for bad in (other / "data" / "a.txt", "data/a.txt"):
        with pytest.raises(PipelineError):
            write(root, bad)
    assert files(tmp_path) == ["other", "root"]


@pytest.mark.parametrize("write", WRITERS)
def test_link_out_of_data_is_forbidden(tmp_path, write):
    root, other = tmp_path / "root", tmp_path / "other"
    (root / "data").mkdir(parents=True)
    other.mkdir()
    link = root / "data" / "link"
    if sys.platform == "win32":  # junction не требует прав администратора
        subprocess.run(["cmd", "/c", "mklink", "/J", str(link), str(other)],
                       check=True, capture_output=True)
    else:
        link.symlink_to(other, target_is_directory=True)
    with pytest.raises(PipelineError):
        write(root, link / "a.txt")
    assert files(other) == []


def test_run_log_stays_inside_data(tmp_path):
    RunLog(tmp_path).event("x", video_id=VID)
    assert [p.name for p in tmp_path.iterdir()] == ["data"]


def test_stage_writing_elsewhere_fails_the_video(tmp_path):
    p = tmp_path / "config" / "config.yaml"
    p.parent.mkdir()
    p.write_text("", encoding="utf-8")
    cfg = load_config(p)
    bad = Stage("bad", lambda ctx: fsio.write_text(cfg.root, cfg.root / "input" / "a.txt", "x"))
    r = run_video(cfg, VID, [bad])
    assert r.code == 1 and r.stage == "bad" and "запись запрещена" in r.reason
    assert not (tmp_path / "input").exists()


# Запрет действует, только пока все пишут через fsio. Этот тест ловит обход в нашем коде.
DISK = {"mkdir", "makedirs", "unlink", "touch", "rename", "rmdir", "rmtree", "remove",
        "symlink_to", "hardlink_to", "copy", "copy2", "copyfile", "copytree", "move",
        "mkstemp", "mkdtemp", "NamedTemporaryFile", "TemporaryDirectory", "TemporaryFile",
        "write_text", "write_bytes", "fdopen"}


def direct_writes(source):
    found = []
    for node in ast.walk(ast.parse(source)):
        if not isinstance(node, ast.Call):
            continue
        f = node.func
        name = f.attr if isinstance(f, ast.Attribute) else getattr(f, "id", "")
        owner = getattr(f.value, "id", "") if isinstance(f, ast.Attribute) else ""
        if owner == "fsio":
            continue
        if name in DISK or (owner, name) == ("os", "replace"):
            found.append((node.lineno, name))
        if name == "open":
            # open(p, mode) или p.open(mode)
            args = node.args[1:] if not owner or owner in ("io", "os") else node.args[:1]
            modes = args[:1] + [k.value for k in node.keywords if k.arg in ("mode", "flags")]
            if any(not isinstance(m, ast.Constant) or set(str(m.value)) & set("wax+")
                   for m in modes) and owner != "opener":
                found.append((node.lineno, name))
    return found


@pytest.mark.parametrize("bad", [
    "open(p, 'w')", "open(p, mode='a')", "open(p, m)", "p.open('wb')", "p.write_text('x')",
    "os.replace(a, b)", "shutil.copy(a, b)", "p.mkdir()",
])
def test_detector_sees_direct_writes(bad):
    assert direct_writes(bad)


def test_only_fsio_writes_to_disk():
    sources = [p for p in Path(draftpipe.__file__).parent.rglob("*.py") if p.name != "fsio.py"]
    assert len(sources) >= 7
    assert {p.name: w for p in sources if (w := direct_writes(p.read_text(encoding="utf-8")))} == {}

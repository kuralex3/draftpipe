import os

import pytest

from draftpipe import fsio


def test_write_and_read_back(tmp_path):
    p = tmp_path / "data" / "a" / "x.json"
    fsio.write_json(tmp_path, p, {"текст": "ё"})
    assert fsio.read_json(p) == {"текст": "ё"}
    assert "ё" in p.read_text(encoding="utf-8")


def test_crash_before_rename_keeps_old_file_and_leaves_no_temp(tmp_path, monkeypatch):
    p = tmp_path / "data" / "x.txt"
    fsio.write_text(tmp_path, p, "старое")

    def boom(*a):
        raise OSError("обрыв")

    monkeypatch.setattr(os, "replace", boom)
    with pytest.raises(OSError):
        fsio.write_text(tmp_path, p, "новое")
    assert p.read_text(encoding="utf-8") == "старое"
    assert [f.name for f in p.parent.iterdir()] == ["x.txt"]


def test_locked_file_is_retried(tmp_path, monkeypatch):
    real, calls = os.replace, []

    def flaky(a, b):
        calls.append(1)
        if len(calls) < 3:
            raise PermissionError("файл занят")
        real(a, b)

    monkeypatch.setattr(os, "replace", flaky)
    monkeypatch.setattr(fsio.time, "sleep", lambda s: None)
    fsio.write_text(tmp_path, tmp_path / "data" / "x.txt", "ok")
    assert (tmp_path / "data" / "x.txt").read_text() == "ok"

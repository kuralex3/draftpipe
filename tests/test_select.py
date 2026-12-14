import csv
import hashlib

import pytest

from draftpipe import fsio
from draftpipe.cli import main
from draftpipe.select import parse_hms

NEW, DONE = "не разобрано", "отредактировано, ответы внесены"
HEAD = ["rank", "n", "id", "title", "upload_date", "duration", "topic", "tier",
        "duplicate_of", "already_status", "chapter_file"]


def row(rank, tier="A", duration="1:00:00", dup="", status=NEW, **extra):
    return {"rank": rank, "n": 100 + rank, "id": f"video{rank:06d}", "title": f"Лекция {rank}, часть 1",
            "upload_date": "2020-01-02", "duration": duration, "topic": "Тема", "tier": tier,
            "duplicate_of": dup, "already_status": status, "chapter_file": "/secret/path.md", **extra}


ROWS = [row(3, "B"), row(1), row(2, dup="101"), row(4, status=DONE), row(5, "C", "0:30:00")]


@pytest.fixture
def root(tmp_path):
    (tmp_path / "config").mkdir()
    (tmp_path / "input").mkdir()
    (tmp_path / "config" / "config.yaml").write_text("", encoding="utf-8")
    save(tmp_path, ROWS)
    return tmp_path


def save(root, rows, head=HEAD, encoding="utf-8"):
    with open(root / "input" / "priority-list.csv", "w", encoding=encoding, newline="") as f:
        w = csv.DictWriter(f, head, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)


def conf(root, text):
    (root / "config" / "config.yaml").write_text(text, encoding="utf-8")


def run(root, *args):
    return main(["--config", str(root / "config" / "config.yaml"), "select", *args])


def saved(root):
    return fsio.read_json(root / "data" / "selection.json")


def ranks(root):
    return [v["rank"] for v in saved(root)["videos"]]


@pytest.mark.parametrize("text,seconds", [("0:27:35", 1655), ("1:00:00", 3600), ("12:34:56", 45296)])
def test_parse_hms(text, seconds):
    assert parse_hms(text) == seconds


@pytest.mark.parametrize("bad", ["", "27:35", "1:60:00", "1:00:60", "0:00:00", "-1:00:00", "1:00:00.5", "x"])
def test_parse_hms_rejects(bad):
    with pytest.raises(ValueError):
        parse_hms(bad)


def test_default_filters_and_frozen_result(root, capsys):
    assert run(root) == 0
    s = saved(root)
    assert ranks(root) == [1, 2]
    raw = (root / "input" / "priority-list.csv").read_bytes()
    assert s["csv_sha256"] == hashlib.sha256(raw).hexdigest()
    assert (s["count"], s["duration_s"]) == (2, 7200)
    assert s["filters"]["tiers"] == ["A"]
    assert s["videos"][0]["id"] == "video000001" and s["videos"][0]["duration_s"] == 3600
    out = capsys.readouterr().out
    assert "video000001" in out and "2 ролика" not in out and "Выбрано: 2" in out


def test_box_paths_are_not_copied(root):
    run(root)
    assert "/secret/path" not in (root / "data" / "selection.json").read_text(encoding="utf-8")


def test_command_line_overrides_config(root):
    assert run(root, "--tier", "B,C") == 0
    assert ranks(root) == [3, 5]
    assert run(root, "--status", DONE) == 0  # запятая внутри статуса — не разделитель
    assert ranks(root) == [4]
    assert run(root, "--max-videos", "1") == 0
    assert ranks(root) == [1]


@pytest.mark.parametrize("args", [["--tier", "Z"], ["--tier", ""], ["--max-videos", "0"], ["--max-videos", "-1"]])
def test_bad_command_line_value_is_code_2(root, args):
    assert run(root, *args) == 2
    assert not (root / "data").exists()


def test_rank_range_and_duplicates(root):
    conf(root, "select: {tiers: [A, B, C], rank_from: 2, rank_to: 4, skip_duplicates: true}")
    assert run(root) == 0
    assert ranks(root) == [3]


def test_max_hours_stops_at_first_that_does_not_fit(root):
    # 1 ч + 1 ч; третий (час) не влезает, короткий пятый вперёд него не пролезает
    conf(root, "select: {tiers: [A, B, C], max_hours: 2.5}")
    assert run(root) == 0
    assert ranks(root) == [1, 2]


def test_ids_are_taken_regardless_of_other_filters(root):
    conf(root, "select: {ids: [video000004, video000003]}")
    assert run(root) == 0
    assert ranks(root) == [3, 4]


def test_ids_with_tier_on_command_line_is_refused(root, capsys):
    conf(root, "select: {ids: [video000004]}")
    assert run(root, "--tier", "A") == 2
    assert "ids" in capsys.readouterr().err


def test_unknown_id_is_named(root, capsys):
    conf(root, "select: {ids: [video000001, video999999]}")
    assert run(root) == 2
    assert "video999999" in capsys.readouterr().err


def test_empty_selection_is_error_and_keeps_old_file(root, capsys):
    run(root)
    before = (root / "data" / "selection.json").read_bytes()
    assert run(root, "--status", "опечатка") == 2
    err = capsys.readouterr().err
    assert "пуст" in err and NEW in err
    assert (root / "data" / "selection.json").read_bytes() == before


def test_bom_is_accepted(root):
    save(root, ROWS, encoding="utf-8-sig")
    assert run(root) == 0


def test_missing_csv_is_code_2(root, capsys):
    (root / "input" / "priority-list.csv").unlink()
    assert run(root) == 2
    assert "priority-list.csv" in capsys.readouterr().err


@pytest.mark.parametrize("rows,hint", [
    ([row(1), row(2, duration="5 минут")], "строка 3"),
    ([row(1), row(2, tier="D")], "строка 3"),
    ([row(1), row(2) | {"rank": "x"}], "строка 3"),
    ([row(1), row(2) | {"id": "../../x"}], "строка 3"),
    ([row(1), row(2) | {"id": row(1)["id"]}], "повтор"),
    ([row(1), row(2) | {"rank": 1}], "повтор"),
    ([], "нет строк"),
])
def test_broken_csv_is_refused(root, rows, hint, capsys):
    save(root, rows)
    assert run(root) == 2
    assert hint in capsys.readouterr().err
    assert not (root / "data").exists()


def test_missing_column_is_named(root, capsys):
    save(root, ROWS, [h for h in HEAD if h != "tier"])
    assert run(root) == 2
    assert "tier" in capsys.readouterr().err


def test_truncated_row_is_refused(root, capsys):
    with open(root / "input" / "priority-list.csv", "a", encoding="utf-8") as f:
        f.write("6,106,video000006\n")
    assert run(root) == 2
    assert "строка 7" in capsys.readouterr().err


def test_wrong_encoding_is_refused(root):
    save(root, ROWS, encoding="cp1251")
    assert run(root) == 2

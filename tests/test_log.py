import json

from draftpipe.log import RunLog


def test_jsonl_and_video_log(tmp_path):
    log = RunLog(tmp_path)
    log.event("stage_ok", video_id="k9WO7zO9aPY", stage="clean", seconds=1.5)
    rows = [json.loads(x) for f in (tmp_path / "data" / "logs").glob("run-*.jsonl")
            for x in f.read_text(encoding="utf-8").splitlines()]
    assert rows[0]["event"] == "stage_ok" and rows[0]["seconds"] == 1.5
    assert "clean" in (tmp_path / "data" / "k9WO7zO9aPY" / "run.log").read_text(encoding="utf-8")


def test_secrets_are_not_logged(tmp_path):
    log = RunLog(tmp_path)
    log.event("x", video_id="k9WO7zO9aPY", cookies="SID=qwe111",
              nested={"api_key": "qwe222"},
              reason="Authorization: Bearer qwe333 и token=qwe444\nCookie: SID=qwe555; HSID=qwe666")
    text = "".join(f.read_text(encoding="utf-8") for f in tmp_path.rglob("*") if f.is_file())
    for n in range(111, 777, 111):
        assert f"qwe{n}" not in text

import pytest

from draftpipe import fsio
from draftpipe.config import load_config
from draftpipe.errors import PipelineError
from draftpipe.runner import Stage, run_batch, run_video

VID = "k9WO7zO9aPY"
VID2 = "U5dWyukDMH4"


@pytest.fixture
def cfg(tmp_path):
    p = tmp_path / "config" / "config.yaml"
    p.parent.mkdir()
    p.write_text("", encoding="utf-8")
    return load_config(p)


class Stubs:
    """Три заглушки: a -> b -> check. Считает запуски."""

    def __init__(self):
        self.calls = []
        self.fail = {}
        self.stages = [
            Stage("a", self.make("a", "a.txt"), outputs=("a.txt",), config_keys=("llm.seed",)),
            Stage("b", self.make("b", "b.txt"), inputs=("a.txt",), outputs=("b.txt",)),
            Stage("check", self.make("check", "c.txt"), inputs=("b.txt",),
                  outputs=("c.txt",), always=True),
        ]

    def make(self, name, out):
        def run(ctx):
            self.calls.append(name)
            if name in self.fail:
                raise self.fail[name]
            fsio.write_text(ctx.cfg.root, ctx.dir / out, name)
        return run

    def again(self):
        self.calls.clear()


def test_second_run_skips_all_but_check(cfg):
    s = Stubs()
    assert run_video(cfg, VID, s.stages).code == 0
    assert s.calls == ["a", "b", "check"]
    s.again()
    assert run_video(cfg, VID, s.stages).code == 0
    assert s.calls == ["check"]


def test_failure_is_not_skipped_and_returns_same_code(cfg):
    s = Stubs()
    s.fail["b"] = PipelineError(5, "модель недоступна")
    for _ in range(2):
        s.again()
        r = run_video(cfg, VID, s.stages)
        assert (r.code, r.stage, r.reason) == (5, "b", "модель недоступна")
        assert "check" not in s.calls
    st = fsio.read_json(cfg.root / "data" / VID / "state.json")
    assert st["stages"]["b"]["exit_code"] == 5


def test_failed_check_keeps_failing_without_recompute(cfg):
    s = Stubs()
    s.fail["check"] = PipelineError(6, "плохо")
    assert run_video(cfg, VID, s.stages).code == 6
    s.again()
    assert run_video(cfg, VID, s.stages).code == 6
    assert s.calls == ["check"]


def test_changed_relevant_config_recomputes(cfg):
    s = Stubs()
    run_video(cfg, VID, s.stages)
    s.again()
    cfg["llm"]["seed"] += 1
    run_video(cfg, VID, s.stages)
    # a переписал тот же самый файл, поэтому вход b не изменился
    assert s.calls == ["a", "check"]


def test_changed_input_recomputes(cfg):
    s = Stubs()
    run_video(cfg, VID, s.stages)
    s.again()
    s.stages[0].run = lambda ctx: fsio.write_text(ctx.cfg.root, ctx.dir / "a.txt", "другое")
    run_video(cfg, VID, s.stages, force="a")
    assert "b" in s.calls


@pytest.mark.parametrize("damage", ["delete", "edit"])
def test_damaged_output_recomputes(cfg, damage):
    s = Stubs()
    run_video(cfg, VID, s.stages)
    s.again()
    p = cfg.root / "data" / VID / "b.txt"
    p.unlink() if damage == "delete" else p.write_text("порча", encoding="utf-8")
    assert run_video(cfg, VID, s.stages).code == 0
    assert s.calls == ["b", "check"]


def test_force_recomputes_stage_and_following(cfg):
    s = Stubs()
    run_video(cfg, VID, s.stages)
    s.again()
    run_video(cfg, VID, s.stages, force="b")
    assert s.calls == ["b", "check"]


def test_unknown_force_stage_is_code_2(cfg):
    with pytest.raises(PipelineError) as e:
        run_video(cfg, VID, Stubs().stages, force="нет")
    assert e.value.code == 2


def test_killed_process_is_resumed(cfg):
    s = Stubs()
    s.fail["b"] = KeyboardInterrupt()
    with pytest.raises(KeyboardInterrupt):
        run_video(cfg, VID, s.stages)
    s.fail.clear()
    s.again()
    assert run_video(cfg, VID, s.stages).code == 0
    assert s.calls == ["b", "check"]


def test_stage_without_promised_output_fails(cfg):
    st = Stage("a", lambda ctx: None, outputs=("a.txt",))
    r = run_video(cfg, VID, [st])
    assert r.code == 1 and "a.txt" in r.reason


def test_unexpected_exception_is_loud(cfg):
    s = Stubs()
    s.fail["a"] = ZeroDivisionError("ой")
    r = run_video(cfg, VID, s.stages)
    assert r.code == 1 and "ZeroDivisionError" in r.reason


def test_corrupt_state_is_reported_not_ignored(cfg):
    p = cfg.root / "data" / VID / "state.json"
    p.parent.mkdir(parents=True)
    p.write_text("{", encoding="utf-8")
    r = run_video(cfg, VID, Stubs().stages)
    assert r.code == 7 and "state.json" in r.reason


@pytest.mark.parametrize("bad", ["../x", "short", "k9WO7zO9aP/", "k9WO7zO9aPY1"])
def test_bad_video_id_is_rejected(cfg, bad):
    with pytest.raises(PipelineError) as e:
        run_video(cfg, bad, Stubs().stages)
    assert e.value.code == 2


def test_batch_continues_after_failure(cfg, capsys):
    ran = []

    def run(ctx):
        ran.append(ctx.video_id)
        if ctx.video_id == VID:
            raise PipelineError(3, "нет субтитров")
        fsio.write_text(ctx.cfg.root, ctx.dir / "a.txt", "ok")

    code = run_batch(cfg, [VID, VID2], [Stage("a", run, outputs=("a.txt",))])
    assert ran == [VID, VID2]
    assert code == 3
    out = capsys.readouterr()
    assert VID in out.out and VID2 in out.out and "нет субтитров" in out.out
    assert "нет субтитров" in out.err


def test_empty_batch_is_not_success(cfg):
    assert run_batch(cfg, [], []) == 2

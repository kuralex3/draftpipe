"""Сторож: когда работать, когда ждать. Состояние ноутбука подменено."""
import pytest

from draftpipe import laptop
from draftpipe.cli import main
from draftpipe.config import defaults
from draftpipe.laptop import FULL, PAUSE, QUIET, State, decide

WORK = defaults()["work"]
CALM = State(idle_s=3600, on_battery=False, fullscreen_game=False, gpu_temp=50, gpu_busy=5)


def mode(hot=False, **change):
    return decide(State(**{**CALM.__dict__, **change}), WORK, hot)


def test_away_is_full_power_and_present_is_quiet():
    assert mode()[0] == FULL
    assert mode(idle_s=5)[0] == QUIET
    assert mode(idle_s=599)[0] == QUIET and mode(idle_s=600)[0] == FULL


@pytest.mark.parametrize("change,word", [
    ({"fullscreen_game": True}, "игра"), ({"gpu_busy": 95}, "занята"), ({"on_battery": True}, "батаре"),
    ({"gpu_temp": 80}, "80"), ({"gpu_temp": None}, "температур"), ({"gpu_busy": None}, "видеокарт"),
])
def test_pause_even_when_away(change, word):
    got, reason = mode(**change)
    assert got == PAUSE and word in reason


def test_full_power_next_to_a_film_but_not_a_game():
    work = WORK | {"quiet_when_present": False}
    film = State(**{**CALM.__dict__, "idle_s": 5, "gpu_busy": 35})
    assert decide(film, work)[0] == FULL
    assert decide(State(**{**film.__dict__, "gpu_busy": 95}), work)[0] == PAUSE
    assert decide(State(**{**film.__dict__, "fullscreen_game": True}), work)[0] == PAUSE


def test_unknown_presence_is_quiet_not_full():
    assert mode(idle_s=None)[0] == QUIET


def test_desktop_without_battery_may_work():
    assert mode(on_battery=None)[0] == FULL


def test_after_overheating_waits_until_really_cool():
    assert mode(gpu_temp=75)[0] == FULL
    assert mode(hot=True, gpu_temp=75)[0] == PAUSE
    assert mode(hot=True, gpu_temp=70)[0] == FULL


@pytest.mark.parametrize("raw,expected", [
    (["55, 10", "57, 40", "56, 10"], (57, 20)), (["45.27, 7", "45.32, 25", "79.6, 10"], (80, 14)),
    (["55, 10", None, "56, 10"], (None, None)),
    (["мусор"] * 3, (None, None)), (["[N/A], 5"] * 3, (None, None)),
])
def test_gpu_numbers(monkeypatch, raw, expected):
    answers = iter(raw)
    monkeypatch.setattr(laptop.Probe, "command", lambda self, args: next(answers))
    monkeypatch.setattr(laptop.time, "sleep", lambda s: None)
    assert laptop.gpu() == expected


def test_mode_command(tmp_path, monkeypatch, capsys):
    p = tmp_path / "config" / "config.yaml"
    p.parent.mkdir()
    p.write_text("", encoding="utf-8")
    monkeypatch.setattr(laptop, "look", lambda: CALM)
    assert main(["--config", str(p), "mode"]) == 0
    assert "в полную силу" in capsys.readouterr().out


def test_keep_awake_is_off_by_default_and_always_released(monkeypatch):
    calls = []
    monkeypatch.setattr(laptop, "_execution_state", calls.append)
    with laptop.keep_awake(WORK):
        pass
    assert calls == []
    with pytest.raises(ZeroDivisionError), laptop.keep_awake(WORK | {"keep_awake": True}):
        1 / 0
    assert calls == [0x80000001, 0x80000000]


# --- кто занимает видеокарту ---

def test_game_is_found_by_load_or_by_memory_even_minimised():
    from draftpipe.gpu_programs import heavy
    film = [("chrome.exe", 20, 165), ("explorer.exe", 0, 130)]
    assert heavy(film, WORK) is None and heavy(None, WORK) is None
    assert heavy([*film, ("FC27.exe", 73, 300)], WORK) == "FC27"
    assert heavy([*film, ("неизвестная программа", 0, 1377)], WORK) is None
    assert heavy([*film, ("неизвестная программа", 60, 0)], WORK) == "неизвестная программа"
    assert heavy([*film, ("FC27.exe", 0, 2754)], WORK) == "FC27"
    assert heavy([*film, ("NVIDIA Overlay.exe", 0, 1358)], WORK) is None  # остаётся после игры
    assert heavy([*film, ("NVIDIA Overlay.exe", 70, 1358)], WORK) == "NVIDIA Overlay"


def test_own_process_is_not_a_game():
    import os
    from draftpipe.gpu_programs import combine
    me, other = f"pid_{os.getpid()}_luid", "pid_1_luid"
    found = combine([], [(me, 3e9), (other, 3e9)], lambda pid: "x.exe")
    assert found == [("x.exe", 0, 2861)]
    assert mode(programs=[("FC27.exe", 0, 2754)]) == (PAUSE, "запущена игра: FC27")


def test_own_model_and_desktop_are_not_games():
    from draftpipe.gpu_programs import combine
    names = {1: "llama-server.exe", 2: "dwm.exe", 3: "game.exe", 4: None}
    load = [("pid_1_luid_0_engtype_3D", 90), ("pid_3_luid_0_eng_0_engtype_3D", 30), ("pid_3_luid_0_eng_1_engtype_3D", 20),
            ("pid_3_luid_0_engtype_VideoDecode", 50), ("pid_4_luid_0_engtype_3D", 5)]
    memory = [("pid_1_luid_0_phys_0", 6e9), ("pid_2_luid_0_phys_0", 1.2e9), ("pid_3_luid_0_phys_0", 2 ** 30)]
    assert combine(load, memory, names.get) == [("game.exe", 50, 1024), ("неизвестная программа", 5, 0)]


def test_watch_needs_two_checks_in_a_row(monkeypatch):
    from draftpipe import gpu_programs
    game, calm = [("g.exe", 90, 0)], []
    answers = iter([game, calm, game, game])
    monkeypatch.setattr(gpu_programs.Counters, "read", lambda self: next(answers))
    watch = gpu_programs.Watch(WORK)
    assert [watch() for _ in range(4)] == [None, None, None, "g"]
    watch.close()


def test_real_counters_answer_or_say_unknown():
    from draftpipe.gpu_programs import snapshot
    found = snapshot()
    assert found is None or all(isinstance(n, str) and load >= 0 and mb >= 0 for n, load, mb in found)

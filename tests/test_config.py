from pathlib import Path

import pytest
import yaml

from draftpipe.config import ConfigError, defaults, load_config
from draftpipe.cli import main

REPO = Path(__file__).resolve().parents[1]


def write(tmp_path, text):
    p = tmp_path / "config" / "config.yaml"
    p.parent.mkdir(exist_ok=True)
    p.write_text(text, encoding="utf-8")
    return p


def test_empty_config_gives_defaults_and_root_from_location(tmp_path):
    cfg = load_config(write(tmp_path, ""))
    assert cfg.root == tmp_path.resolve()
    assert cfg["fetch"]["audio_download"] is False
    assert cfg["fetch"]["cookies_from_browser"] is None
    assert cfg["llm"]["num_ctx"] == 10240


def test_override_keeps_other_defaults(tmp_path):
    cfg = load_config(write(tmp_path, "llm: {model: 'other:1b'}"))
    assert cfg["llm"]["model"] == "other:1b"
    assert cfg["llm"]["seed"] == defaults()["llm"]["seed"]


def test_example_config_equals_defaults():
    data = yaml.safe_load((REPO / "config.example.yaml").read_text(encoding="utf-8"))
    assert data == defaults()


@pytest.mark.parametrize("text", [
    "llm: [1, 2",                              # не YAML
    "- a",                                     # не словарь
    "llm: 5",                                  # раздел не словарь
    "lmm: {}",                                 # опечатка в разделе
    "llm: {modle: x}",                         # опечатка в ключе
    "llm: {num_ctx: 4096}",                    # K7: меньше 8192
    "llm: {num_ctx: '8192'}",                  # строка вместо числа
    "llm: {num_ctx: true}",                    # bool не число
    "llm: {model: ''}",
    "llm: {base_url: 'http://example.com:11434'}",   # только локальный адрес
    "llm: {base_url: 'http://127.0.0.1.evil.com'}",
    "llm: {num_predict: 8192}",                # не остаётся места промпту
    "fetch: {mode: never}",
    "fetch: {audio_ids: ['../../etc']}",
    "select: {rank_from: 9, rank_to: 3}",
    "chunk: {minutes: 60}",
    "checks: {min_quote_words: 2}",            # ослаблять нельзя
    "checks: {max_quote_words: 400}",
    "checks: {min_coverage: 1.5}",
    "checks: {max_gap_s: .nan}",
])
def test_bad_config_is_exit_code_2(tmp_path, text, capsys):
    p = write(tmp_path, text)
    with pytest.raises(ConfigError):
        load_config(p)
    assert main(["--config", str(p), "status"]) == 2
    assert "config" in capsys.readouterr().err


def test_missing_config_is_exit_code_2(tmp_path):
    assert main(["--config", str(tmp_path / "no.yaml"), "status"]) == 2

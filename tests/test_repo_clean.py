"""В открытом репозитории только код: ни чужих материалов, ни секретов, ни личных путей."""
import re
import subprocess
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
SUFFIXES = {".py", ".md", ".toml", ".lock", ".yml", ".yaml", ""}
NAMES = {".gitignore", ".gitattributes", "LICENSE"}
FORBIDDEN = {
    "личный путь": r"(?i)[a-z]:[\\/]+users[\\/]+\w|/home/\w+/|/Users/\w+/",
    "ключ GitHub": r"gh[pousr]_[A-Za-z0-9]{20}|github_pat_\w{20}",
    "ключ API": r"\bsk-[A-Za-z0-9_-]{20}|\bAKIA[0-9A-Z]{16}|\bAIza[\w-]{30}|\bxox[abp]-\w{10}",
    "закрытый ключ": r"-----BEGIN [A-Z ]*PRIVATE KEY",
    "почта": r"[\w.+-]+@[\w-]+\.(?:com|net|org|ru|ua)\b",
}


def files():
    if not (REPO / ".git").exists():
        pytest.skip("не git-репозиторий")
    out = subprocess.run(["git", "ls-files", "-z", "--cached", "--others", "--exclude-standard"],
                         cwd=REPO, capture_output=True, check=True).stdout.decode("utf-8")
    return [f for f in out.split("\0") if f and (REPO / f).is_file()]


def wrong_file(name, size=0):
    p = Path(name)
    if p.parts[0] in ("kit", "data", "outbox", "input", "logs", "acceptance") or p.name == "config.yaml":
        return True
    if p.suffix == ".json":
        return p.parts[0] != "schemas"
    return size > 100_000 or p.suffix not in SUFFIXES or (not p.suffix and p.name not in NAMES)


def secrets(text):
    return [name for name, rx in FORBIDDEN.items() if re.search(rx, text)]


def test_only_code_is_tracked():
    found = files()
    assert "README.md" in found
    assert [f for f in found if wrong_file(f, (REPO / f).stat().st_size)] == []


def test_no_secrets_or_personal_paths():
    assert {f: s for f in files() if (s := secrets((REPO / f).read_text(encoding="utf-8")))} == {}


@pytest.mark.parametrize("name", ["a.vtt", "x/b.mp4", "shot.png", "data/a.py", "kit/README.md",
                                  "transcript.json", "config.yaml", "notes.txt", "cookies"])
def test_guard_sees_wrong_file(name):
    assert wrong_file(name)


# Строки склеены из частей, чтобы этот файл сам не выглядел нарушением.
@pytest.mark.parametrize("text", ["C:" + "\\Users\\" + "ivan", "c:" + "/users/" + "ivan", "/home" + "/ivan/x",
                                  "gh" + "p_" + "a1" * 12, "s" + "k-" + "a1" * 12, "AKI" + "A" + "B1" * 8,
                                  "-----BEGIN RSA " + "PRIVATE KEY", "ivan" + "@mail.com"])
def test_guard_sees_secret(text):
    assert secrets(text)


def test_gitignore_does_not_hide_code():
    files()
    out = subprocess.run(["git", "ls-files", "--others", "--ignored", "--exclude-standard", "src", "tests",
                          "prompts", "schemas"], cwd=REPO, capture_output=True, check=True).stdout.decode("utf-8")
    assert [f for f in out.splitlines() if "__pycache__" not in f and ".egg-info/" not in f] == []

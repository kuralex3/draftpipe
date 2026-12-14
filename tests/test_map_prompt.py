"""Инструкция модели (prompts/map.md) и схема ответа не должны расходиться."""
import copy
import json
import re
from pathlib import Path

import pytest
from jsonschema import Draft202012Validator

REPO = Path(__file__).resolve().parents[1]
PROMPT = (REPO / "prompts" / "map.md").read_text(encoding="utf-8")
SCHEMA = json.loads((REPO / "schemas" / "map.schema.json").read_text(encoding="utf-8"))
GOOD = {
    "summary": "Когда нужен кэш.",
    "sections": [{"seg_from": 40, "seg_to": 42, "title": "Кэш", "summary": "Когда нужен.", "topics": ["кэш"]}],
    "claims": [{"quote": "кэш нужен там где данные читают намного чаще чем меняют", "tech": "кэш", "kind": "приём",
                "task": "", "text": "Ставить кэш при частом чтении.", "avoid": "", "why": "",
                "when": "много чтений", "when_not": ""}],
    "numbers": [{"value": "10", "context_quote": "десять запросов в секунду"}],
    "suspect_terms": [{"as_heard": "рэдис", "guess": "Redis"}],
}


def valid(doc):
    return Draft202012Validator(SCHEMA).is_valid(doc)


def objects(node, path=()):
    """Пути ко всем словарям документа."""
    if isinstance(node, dict):
        yield path
        for k, v in node.items():
            yield from objects(v, (*path, k))
    elif isinstance(node, list):
        for i, v in enumerate(node):
            yield from objects(v, (*path, i))


def at(doc, path):
    for key in path:
        doc = doc[key]
    return doc


def test_schema_accepts_good_answer():
    Draft202012Validator.check_schema(SCHEMA)
    assert valid(GOOD)


def test_every_field_is_required_and_extra_is_refused():
    checked = 0
    for path in objects(GOOD):
        for field in at(GOOD, path):
            doc = copy.deepcopy(GOOD)
            del at(doc, path)[field]
            assert not valid(doc), f"{path}: без {field} не должно проходить"
            checked += 1
        doc = copy.deepcopy(GOOD)
        at(doc, path)["status"] = "подтверждено"
        assert not valid(doc)
    assert checked == 23


@pytest.mark.parametrize("path,value", [
    (("claims", 0, "kind"), "факт"), (("claims", 0, "quote"), ""), (("claims", 0, "tech"), ""),
    (("sections",), []), (("sections", 0, "seg_from"), "40"),
])
def test_schema_refuses_bad_values(path, value):
    doc = copy.deepcopy(GOOD)
    at(doc, path[:-1])[path[-1]] = value
    assert not valid(doc)


def test_unknown_conditions_may_be_empty():
    doc = copy.deepcopy(GOOD)
    doc["claims"][0] |= dict.fromkeys(("task", "avoid", "why", "when", "when_not"), "")
    assert valid(doc)


def test_prompt_explains_every_field_and_kind():
    names = {f for path in objects(GOOD) for f in at(GOOD, path)}
    kinds = SCHEMA["properties"]["claims"]["items"]["properties"]["kind"]["enum"]
    assert [x for x in (*names, *kinds) if x not in PROMPT] == []


def test_placeholders():
    assert set(re.findall(r"\{(\w+)\}", PROMPT)) == {"min_claims", "max_claims"}


def test_prompt_example_obeys_its_own_rules():
    words = lambda s: re.findall(r"\w+", s.lower())
    spoken = " ".join(words(re.sub(r"\[\d+\]", "", PROMPT.split("<transcript>\n")[-1].split("</transcript>")[0])))
    item = SCHEMA["properties"]["claims"]["items"]
    good = json.loads(re.search(r"^Хорошо: (\{.*\})$", PROMPT, re.M)[1])
    assert Draft202012Validator(item).is_valid(good)
    assert " ".join(words(good["quote"])) in spoken
    assert 8 <= len(words(good["quote"])) <= 30
    common = {w for w in words(good["quote"]) if len(w) > 3} & set(words(good["text"]))
    assert len(common) >= 2
    for bad in re.findall(r'^Плохо: "quote": "([^"]+)"', PROMPT, re.M):
        assert " ".join(words(bad)) not in spoken


def test_prompt_leaves_room_for_transcript():
    # 0,6 от 8192 — это 4915 токенов на всё; инструкции даём не больше трети (грубо 2,5 знака на токен)
    assert len(PROMPT) / 2.5 < 4915 / 3

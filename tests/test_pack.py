"""Страницы по технологиям и пакет: хорошие данные собираются, плохие останавливают сборку."""
import re
from pathlib import Path

import pytest

from draftpipe import fsio, library, pack
from draftpipe.cli import main
from draftpipe.config import load_config
from draftpipe.errors import PipelineError
from draftpipe.library import by_title, card_key, place, plain, read_dictionary, slug

VID, OTHER_VID = "video000001", "video000002"
TEXT = "кэш нужен там где данные читают намного чаще чем меняют а тесты потом"
WORDS = "Данные:\n  Redis и кэш: 'кэш|redis'\nКачество:\n  Тестирование: {words: '\\bтест', weight: 0.5}\n"


def card(**kw):
    return {"quote": "кэш нужен там где данные читают", "tech": "кэш", "kind": "приём", "task": "", "avoid": "", "when": "",
            "text": "Кэш нужен при частом чтении.", "why": "", "when_not": "", "t_start": 5.0, "t_end": 9.0,
            "removed": {}} | kw


@pytest.fixture
def box(tmp_path):
    class Box:
        root, pages = tmp_path, tmp_path / "outbox" / "pages"
        config = tmp_path / "config" / "config.yaml"

        def video(self, *cards, vid=VID, doubtful=(), title="Про кэш", text=TEXT):
            folder, chunk = tmp_path / "data" / vid, {"id": 1, "read_from": 0, "read_to": 0}
            for name, obj in {"meta.json": {"title": title, "channel": "Автор", "upload_date": "2025-01-02"},
                              "transcript.json": {"segments": [{"i": 0, "start": 5.0, "end": 9.0, "text": text}]},
                              "chunks.json": {"chunks": [chunk]},
                              "notes/chunk-001.json": {"chunk": chunk, "cards": list(cards), "doubtful": list(doubtful)}}.items():
                fsio.write_json(tmp_path, folder / name, obj)
            fsio.write_text(tmp_path, folder / "cards.md", "x")

        def run(self, *args):
            return main(["--config", str(self.config), *args])

        def read(self, name):
            return (self.pages / name).read_text(encoding="utf-8")

    (tmp_path / "config").mkdir()
    Box.config.write_text("", encoding="utf-8")
    (tmp_path / "config" / "technologies.yaml").write_text(WORDS, encoding="utf-8")
    return Box()


def test_pages_index_and_manifest(box, capsys):
    box.video(card(), card(text="Тест важен.", tech="тест", quote="читают намного чаще чем меняют а тесты потом"))
    assert box.run("pack") == 0
    assert "Кэш нужен при частом чтении" in box.read("redis-i-kesh.md") and "Тест важен" in box.read("testirovanie.md")
    assert "[Redis и кэш](redis-i-kesh.md) | 1 | 0 |" in box.read("README.md") and "Вариант ИИ" in box.read("TEMPLATE.md")
    assert "https://youtu.be/video000001?t=5" in box.read("redis-i-kesh.md")
    listed = {f["path"] for f in fsio.read_json(box.pages / "manifest.json")["files"]}
    assert listed | {"manifest.json"} == {p.name for p in box.pages.iterdir()}
    assert box.run("verify") == 0 and "Пакет цел" in capsys.readouterr().out


def test_every_card_lands_somewhere(box, capsys):
    box.video(card(), card(text="Непонятно что.", tech="нечто"), doubtful=[{"card": card(text="Кэш сам меняет."), "why": "наоборот"}], title="Беседа")
    assert box.run("pack") == 0
    assert "Непонятно что" in box.read("bez-stranicy.md") and "осталось карточек: 1" in capsys.readouterr().out
    doubt = box.read("redis-i-kesh.md").split("## Под вопросом")[1]
    assert "Кэш сам меняет" in doubt and "наоборот" in doubt


def test_two_authors_meet_on_one_page_and_ids_limit_it(box):
    box.video(card())
    box.video(card(text="Кэш иногда вреден."), vid=OTHER_VID, title="Второй")
    assert box.run("pack") == 0
    page = box.read("redis-i-kesh.md")
    assert "1. Про кэш" in page and "2. Второй" in page and "ролик 2" in page
    assert box.run("pack", "--ids", OTHER_VID) == 0
    assert "Про кэш" not in box.read("redis-i-kesh.md")


def test_long_page_is_split_and_old_parts_disappear(box):
    box.video(*[card(text=f"Кэш номер {i}.") for i in range(31)])
    assert box.run("pack") == 0
    assert box.read("redis-i-kesh.md").count("Цитата:") == 30 and box.read("redis-i-kesh-2.md").count("Цитата:") == 1
    box.video(card())
    assert box.run("pack") == 0
    assert not (box.pages / "redis-i-kesh-2.md").exists()


def test_quote_not_in_subtitles_stops_pack(box, capsys):
    box.video(card(quote="такого лектор никогда не говорил здесь"))
    assert box.run("pack") == 7 and "цитаты нет" in capsys.readouterr().err
    assert not box.pages.exists()


def test_unfinished_video_stops_pack(box):
    box.video(card())
    (box.root / "data" / VID / "notes" / "chunk-001.json").unlink()
    assert box.run("pack") == 3


def test_note_from_old_subtitles_stops_pack(box):
    box.video(card())
    fsio.write_json(box.root, box.root / "data" / VID / "chunks.json", {"chunks": [{"id": 1, "read_from": 0, "read_to": 1}]})
    assert box.run("pack") == 7


def test_nothing_to_pack(box):
    assert box.run("pack") == 3 and box.run("verify") == 3


@pytest.mark.parametrize("damage", [
    lambda p: (p / "README.md").write_text("правка", encoding="utf-8"), lambda p: (p / "README.md").unlink(),
    lambda p: (p / "extra.md").write_text("x", encoding="utf-8"), lambda p: (p / "manifest.json").write_text("{", encoding="utf-8")])
def test_damage_is_seen_and_not_overwritten(box, damage):
    box.video(card())
    assert box.run("pack") == 0
    damage(box.pages)
    before = {p.name: p.read_bytes() for p in box.pages.iterdir()}
    assert box.run("verify") == 7 and box.run("pack") == 7
    assert {p.name: p.read_bytes() for p in box.pages.iterdir()} == before


# Строки склеены из частей, чтобы этот файл сам не выглядел нарушением.
@pytest.mark.parametrize("text", ["gh" + "p_" + "a1" * 12, "s" + "k-" + "a1" * 12, "-----BEGIN " + "PRIVATE KEY", "Cookie: " + "SID=abc",
                                  "C:" + "\\work\\x", "\\\\" + "server\\share", "/home" + "/ivan", "aB3" * 12,
                                  "ey" + "J" + "a" * 12 + "." + "b" * 12])
def test_secret_stops_pack_even_with_markup(box, text, capsys):
    assert pack.scan(text) and pack.scan(plain(text))
    box.video(card(text="Кэш " + text))
    assert box.run("pack") == 7 and not box.pages.exists()
    assert text not in capsys.readouterr().err


@pytest.mark.parametrize("text", ["https://youtu.be/video000001?t=5", "0123456789abcdef" * 4, "processy-child-process-cluster.md",
                                  "обычная фраза про cookie и сессию", "user и root в примере"])
def test_ordinary_text_is_not_a_secret(text):
    assert pack.scan(text) == []


def test_own_names_are_found(box, monkeypatch):
    monkeypatch.setattr(pack.getpass, "getuser", lambda: "ivanov")
    monkeypatch.setattr(pack.platform, "node", lambda: "runner")
    own = pack.personal(load_config(box.config))
    assert "ivanov" in own and "runner" not in own
    assert pack.scan("папка Ivanov", own) and not pack.scan("ivanovich", own)


def test_lecture_cannot_change_markup(box):
    box.video(card(text="Кэш <b>жирный</b> [ссылка](http://x) # и\n# заголовок"))
    assert box.run("pack") == 0
    page = box.read("redis-i-kesh.md")
    assert "\\<b\\>" in page and "\\[ссылка\\]" in page and "\n# заголовок" not in page


@pytest.mark.parametrize("bad", ["", "a: b", "Г:\n  Т: '('", "Г:\n  Т: ''", "Г:\n  Т: 'а*'", "Г:\n  Т: {weight: 1}",
                                 "Г:\n  Кэш: к\n  кэш!: к", "Г:\n  Readme: к", "Г:\n  Т: [к]"])
def test_bad_dictionary(box, bad):
    box.video(card())
    (box.root / "config" / "technologies.yaml").write_text(bad, encoding="utf-8")
    assert box.run("pack") == 2


def test_missing_dictionary_names_the_example(box, capsys):
    box.video(card())
    (box.root / "config" / "technologies.yaml").unlink()
    assert box.run("pack") == 2 and "technologies.example.yaml" in capsys.readouterr().err


def test_place_prefers_the_named_technology(box):
    topics = read_dictionary(box.root / "config" / "technologies.yaml")
    assert place(card(quote="тест тест"), topics) == ("Redis и кэш", [])
    assert place({"quote": "кэш"}, topics) == (None, [])


def test_example_dictionary_is_valid():
    topics = read_dictionary(Path(__file__).resolve().parents[1] / "technologies.example.yaml")
    assert len(topics) > 10 and all(re.fullmatch(r"[a-z0-9-]+", slug(n)) for n in topics)


def test_remove_file_only_in_allowed_folders(tmp_path):
    (tmp_path / "a.txt").write_text("x")
    with pytest.raises(PipelineError):
        fsio.remove_file(tmp_path, tmp_path / "a.txt")
    assert (tmp_path / "a.txt").exists()


def test_talk_of_several_people_is_marked():
    def said(text, count):
        return [{"text": text, "end": 60.0 * (n + 1)} for n in range(count)]
    assert library.talk(said("— да — нет", 10))
    assert not library.talk(said("это одна мысль", 10)) and not library.talk(said("— да — нет", 2))


def test_yellow_light_can_correct_the_label():
    wrong = card(tech="gRPC", text="Режьте ответ.")
    light = {"color": "yellow", "why": "другой протокол", "fix": "Режьте ответ.", "fields": {}}
    assert library.recolor(wrong, light | {"tech": "JSTP"})["tech"] == "JSTP"
    assert library.recolor(wrong, light)["tech"] == "gRPC"


def test_checked_video_uses_colors(box, capsys):
    green, yellow = card(text="Кэш верный."), card(text="Кэш неточный.", avoid="лишнее", why="старая причина")
    red, saved = card(text="Кэш выдуман."), card(text="Кэш спасён.")
    box.video(green, yellow, red, doubtful=[{"card": saved, "why": "наоборот"}])
    lights = {card_key(green): {"color": "green"}, card_key(saved): {"color": "green", "by": "Гость Иван", "dispute": "кэш тут лишний"},
              card_key(yellow): {"color": "yellow", "why": "другое слово", "fix": "Кэш исправлен.", "fields": {"avoid": "", "text": "чужое"}},
              card_key(red): {"color": "red", "why": "выдумка", "fix": "Кэш другой."}}
    fsio.write_json(box.root, box.root / "data" / VID / "lights.json", lights)
    assert box.run("pack") == 0
    page = box.read("redis-i-kesh.md")
    assert all(w in page for w in ("Кэш верный", "Кэш спасён", "Кэш исправлен", "другое слово", "старая причина", "сверены с расшифровкой",
                                    "Чья мысль: Гость Иван", "возразил: кэш тут лишний", "Говорят несколько человек"))
    assert not any(w in page for w in ("Кэш неточный", "лишнее", "чужое", "Кэш выдуман", "Кэш другой", "Под вопросом"))
    assert "красных карточек отложено: 1" in capsys.readouterr().out


@pytest.mark.parametrize("lights", [{}, [], {"x": 1}])
def test_card_without_color_stops_pack(box, lights):
    box.video(card())
    fsio.write_json(box.root, box.root / "data" / VID / "lights.json", lights)
    assert box.run("pack") == 7 and not box.pages.exists()


def test_card_without_topic_goes_by_video_title(box, capsys):
    box.video(card(), card(text="Непонятно что.", tech="нечто", quote="там где данные"))
    assert box.run("pack") == 0 and "Без технологии" not in capsys.readouterr().out
    known, guessed = box.read("redis-i-kesh.md").split("## Ещё из лекций на эту тему")
    assert "Кэш нужен" in known and "Непонятно что" in guessed and "по названию ролика" in guessed
    assert not (box.pages / "bez-stranicy.md").exists()


def test_title_topic(tmp_path):
    (tmp_path / "t.yaml").write_text("А:\n  Один: один\n  Два: два\n  Три: три\n", encoding="utf-8")
    topics = read_dictionary(tmp_path / "t.yaml")
    assert by_title("два и один", topics) == "Два" and by_title("два, один, один", topics) == "Один"
    assert by_title("один два три", topics) == "Один" and by_title("пусто", topics) is None
    assert by_title("семинар от 18 декабря 2021: два, один, три", topics) is None

"""Pure functions of bench/llm_annote.py: no network, no model."""

import importlib.util
from pathlib import Path

import pytest

_spec = importlib.util.spec_from_file_location(
    "llm_annote", Path(__file__).parents[2] / "bench" / "llm_annote.py"
)
assert _spec is not None and _spec.loader is not None
llm_annote = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(llm_annote)

GROUPS = ["PERSON", "DATE", "LOCATION", "ZIP_CODE"]


def found(text, entities):
    spans, missing = llm_annote.locate(text, entities)
    return [(text[s["start"]:s["end"]], s["label"]) for s in spans], missing


class TestParseEntities:
    def test_plain_array(self):
        answer = '[{"text": "Paul Martin", "label": "PERSON"}]'
        assert llm_annote.parse_entities(answer, GROUPS) == [("Paul Martin", "PERSON")]

    def test_think_block_and_fence(self):
        answer = '<think>\nun nom [1]\n</think>\n```json\n[{"text": "Brest", "label": "location"}]\n```'
        assert llm_annote.parse_entities(answer, GROUPS) == [("Brest", "LOCATION")]

    def test_wrapped_in_object(self):
        answer = '{"entities": [{"text": "29200", "label": "ZIP_CODE"}]}'
        assert llm_annote.parse_entities(answer, GROUPS) == [("29200", "ZIP_CODE")]

    def test_drops_unknown_label_bad_entries_and_duplicates(self):
        answer = (
            '[{"text": "71 ans", "label": "AGE"}, {"text": "", "label": "PERSON"}, "x", '
            '{"text": "Brest", "label": "LOCATION"}, {"text": "Brest", "label": "LOCATION"}]'
        )
        assert llm_annote.parse_entities(answer, GROUPS) == [("Brest", "LOCATION")]

    def test_empty(self):
        assert llm_annote.parse_entities("[]", GROUPS) == []

    @pytest.mark.parametrize("answer", ["", "Je ne trouve rien.", '[{"text": "Paul"', '"Paul"'])
    def test_unreadable(self, answer):
        with pytest.raises(ValueError):
            llm_annote.parse_entities(answer, GROUPS)


class TestLocate:
    def test_every_occurrence(self):
        text = "Mme Mace vue ce jour. Mme Mace revient lundi."
        assert found(text, [("Mace", "PERSON")]) == ([("Mace", "PERSON")] * 2, [])

    def test_word_boundaries(self):
        text = "Paulette et Paul"
        spans, _ = llm_annote.locate(text, [("Paul", "PERSON")])
        assert [(s["start"], s["end"]) for s in spans] == [(12, 16)]

    def test_longest_first(self):
        text = "Jean-Paul Martin, puis Paul."
        assert found(text, [("Paul", "PERSON"), ("Jean-Paul Martin", "PERSON")]) == (
            [("Jean-Paul Martin", "PERSON"), ("Paul", "PERSON")], [],
        )

    def test_whitespace_of_the_model(self):
        text = "Dr Yann\nLe  Gall"
        assert found(text, [("Yann Le Gall", "PERSON")]) == ([("Yann\nLe  Gall", "PERSON")], [])

    def test_missing(self):
        assert found("Vu le 3 mai.", [("3 mai 2024", "DATE")]) == ([], ["3 mai 2024"])

    def test_first_label_wins(self):
        text = "Limoges"
        assert found(text, [("Limoges", "LOCATION"), ("Limoges", "PERSON")]) == ([("Limoges", "LOCATION")], [])

    def test_punctuation_at_the_edges(self):
        text = "Mail : (a.b@chu.fr)."
        assert found(text, [("a.b@chu.fr", "PERSON")]) == ([("a.b@chu.fr", "PERSON")], [])

    def test_merge_first_and_last_name_not_across_lines(self):
        text = "Paul Martin\nAnne Roy"
        entities = [(w, "PERSON") for w in text.split()]
        assert found(text, entities) == ([("Paul Martin", "PERSON"), ("Anne Roy", "PERSON")], [])

    def test_no_merge_across_labels(self):
        text = "87000 Limoges"
        assert found(text, [("87000", "ZIP_CODE"), ("Limoges", "LOCATION")]) == (
            [("87000", "ZIP_CODE"), ("Limoges", "LOCATION")], [],
        )


class TestClean:
    @pytest.mark.parametrize("raw, name", [
        ("Dr Paul Martinez", "Paul Martinez"),
        ("Pr. Victor Noël", "Victor Noël"),
        ("M. Charles Bouchet", "Charles Bouchet"),
        ("Madame Danielle Nicolas", "Danielle Nicolas"),
        ("Marc Dupont", "Marc Dupont"),
        ("Meyer", "Meyer"),
        ("M Bouchet", "Bouchet"),
    ])
    def test_title(self, raw, name):
        assert llm_annote.clean([(raw, "PERSON")], GROUPS) == [(name, "PERSON")]

    def test_title_alone_is_kept(self):
        assert llm_annote.clean([("Dr", "PERSON")], GROUPS) == [("Dr", "PERSON")]

    def test_zip_and_city(self):
        assert llm_annote.clean([("87370 Saint-Sulpice", "LOCATION")], GROUPS) == [
            ("87370", "ZIP_CODE"), ("Saint-Sulpice", "LOCATION"),
        ]

    def test_zip_kept_without_the_group(self):
        entity = ("87370 Saint-Sulpice", "LOCATION")
        assert llm_annote.clean([entity], ["LOCATION"]) == [entity]

    def test_street_number_is_not_a_zip(self):
        entity = ("60 rue Pasteur", "LOCATION")
        assert llm_annote.clean([entity], GROUPS) == [entity]


def test_prompt_lists_every_group():
    prompt = llm_annote.build_prompt(["PERSON", "NEW_GROUP"])
    assert "- PERSON : " in prompt and "- NEW_GROUP" in prompt

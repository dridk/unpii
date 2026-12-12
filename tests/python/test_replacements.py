"""Tests for `replacements=`: a fixed text written in place of a group."""

import pytest

import unpii

TEXT = "Dr Martin au 06 12 34 56 78, email: martin@chu-brest.fr"


class TestMask:
    def test_replaces_the_listed_groups(self):
        out = unpii.mask(TEXT, replacements={"PERSON": "Dupont", "PHONE": "01 23 45 67 89"})
        assert out == "Dr Dupont au 01 23 45 67 89, email: <EMAIL>"

    def test_other_groups_follow_the_style(self):
        out = unpii.mask(TEXT, style="stars", replacements={"PERSON": "Dupont"})
        assert out == "Dr Dupont au *****, email: *****"

    def test_none_and_empty_dict_change_nothing(self):
        assert unpii.mask(TEXT, replacements=None) == unpii.mask(TEXT)
        assert unpii.mask(TEXT, replacements={}) == unpii.mask(TEXT)

    def test_keys_are_case_insensitive(self):
        assert unpii.mask("Dr Martin", replacements={"person": "Dupont"}) == "Dr Dupont"

    def test_unknown_group_is_a_value_error(self):
        with pytest.raises(ValueError, match="PERSONS") as exc:
            unpii.mask(TEXT, replacements={"PERSONS": "Dupont"})
        assert "PERSON," in str(exc.value) and "PII" in str(exc.value)

    def test_group_absent_from_the_language(self):
        with pytest.raises(ValueError, match="SSN"):
            unpii.mask(TEXT, lang="en", replacements={"SSN": "0"})

    def test_extra_words_are_the_pii_group(self):
        out = unpii.mask("le projet Zorglub avance", extra=["Zorglub"], replacements={"PII": "X"})
        assert out == "le projet X avance"

    def test_empty_text_removes_the_match(self):
        assert unpii.mask("Dr Martin", replacements={"PERSON": ""}) == "Dr "

    def test_a_full_name_gets_one_replacement(self):
        for text in ("Dr Jean Martin", "Jean Martin Durand est venu"):
            out = unpii.mask(text, mode="paranoid", replacements={"PERSON": "Dupont"})
            assert out.count("Dupont") == 1, out

    def test_english(self):
        out = unpii.mask(
            "Dr Martin, john.doe@example.org", lang="en",
            replacements={"PERSON": "Smith", "EMAIL": "contact@example.org"},
        )
        assert out == "Dr Smith, contact@example.org"

    def test_find_spans_is_unchanged(self):
        assert not hasattr(unpii.find_spans(TEXT)[0], "replacement")
        with pytest.raises(TypeError):
            unpii.find_spans(TEXT, replacements={"PERSON": "Dupont"})


class TestBatch:
    def test_mask_batch_matches_mask(self):
        repl = {"PERSON": "Dupont", "EMAIL": "contact@example.org"}
        texts = [TEXT, None, "Mme Bernard"]
        assert unpii.mask_batch(texts, replacements=repl) == [
            unpii.mask(TEXT, replacements=repl), None, "Mme Dupont",
        ]

    def test_mask_batch_unknown_group(self):
        with pytest.raises(ValueError, match="NOPE"):
            unpii.mask_batch([TEXT], replacements={"NOPE": "x"})

    def test_mask_from_columns_use_the_pii_group(self):
        out = unpii.mask_batch(
            ["dossier Zorglub", "dossier Fantasio"],
            mask_from_columns=[["Zorglub", "Fantasio"]],
            replacements={"PII": "X"},
        )
        assert out == ["dossier X", "dossier X"]

    def test_mask_dataframe(self):
        pl = pytest.importorskip("polars")
        df = pl.DataFrame({"text": ["Dr Martin", None], "nom": ["Zorglub", None]})
        out = unpii.mask_dataframe(df, "text", replacements={"PERSON": "Dupont"})
        assert out["text"].to_list() == ["Dr Dupont", None]
        series = unpii.mask_series(df["text"], replacements={"PERSON": "Dupont"})
        assert series.to_list() == ["Dr Dupont", None]

"""Tests for `unpii.bench`, `unpii.bench_to_dataframe` and `unpii bench`."""

import json

import pytest

import unpii
from unpii.bench import COLUMNS, format_table
from unpii.cli import main

TEXT = "Dr Martin au 06 12 34 56 78, email: martin@chu-brest.fr"
# What unpii detects in TEXT.
PERSON = {"start": 3, "end": 9, "label": "PERSON"}
PHONE = {"start": 13, "end": 27, "label": "PHONE"}
EMAIL = {"start": 36, "end": 55, "label": "EMAIL"}


def doc(*spans):
    return {"text": TEXT, "spans": list(spans)}


def by_label(rows):
    return {r["label"]: r for r in rows}


def run(capsys, *argv):
    code = main(list(argv))
    captured = capsys.readouterr()
    return code, captured.out, captured.err


@pytest.fixture
def jsonl(tmp_path):
    def write(*docs):
        path = tmp_path / "data.jsonl"
        path.write_text("".join(json.dumps(d) + "\n" for d in docs), encoding="utf-8")
        return str(path)

    return write


class TestBench:
    def test_detected_spans_are_the_expected_ones(self):
        spans = [{"start": s.start, "end": s.end, "label": s.category} for s in unpii.find_spans(TEXT)]
        assert spans == [PERSON, PHONE, EMAIL]

    def test_perfect(self):
        rows = unpii.bench([doc(PERSON, PHONE, EMAIL)])
        assert [r["label"] for r in rows] == ["EMAIL", "PERSON", "PHONE", "TOTAL"]
        for r in rows:
            assert tuple(r) == COLUMNS
            assert (r["fp"], r["fn"]) == (0, 0)
            assert r["precision"] == r["recall"] == r["f1"] == r["masked"] == 1.0
        assert by_label(rows)["TOTAL"]["support"] == 3

    def test_false_positive(self):
        rows = by_label(unpii.bench([doc(PERSON, PHONE)]))
        email = rows["EMAIL"]
        assert (email["support"], email["tp"], email["fp"], email["fn"]) == (0, 0, 1, 0)
        assert email["precision"] == 0.0
        assert email["recall"] is None and email["masked"] is None
        assert email["f1"] == 0.0
        assert rows["TOTAL"]["precision"] == pytest.approx(2 / 3)
        assert rows["TOTAL"]["recall"] == 1.0

    def test_false_negative(self):
        missed = {"start": 10, "end": 12, "label": "PERSON"}  # "au"
        rows = by_label(unpii.bench([doc(PERSON, PHONE, EMAIL, missed)]))
        person = rows["PERSON"]
        assert (person["support"], person["tp"], person["fp"], person["fn"]) == (2, 1, 0, 1)
        assert person["recall"] == 0.5
        assert person["masked"] == 0.5

    def test_wrong_label_is_still_masked(self):
        rows = by_label(unpii.bench([doc({**PERSON, "label": "LOCATION"}, PHONE, EMAIL)]))
        location, person = rows["LOCATION"], rows["PERSON"]
        assert (location["tp"], location["fn"], location["f1"]) == (0, 1, 0.0)
        assert location["masked"] == 1.0
        assert (person["support"], person["fp"]) == (0, 1)
        assert rows["TOTAL"]["masked"] == 1.0

    def test_partial_cover_matches_but_is_not_masked(self):
        wider = {"start": 13, "end": 28, "label": "PHONE"}  # one char past the detection
        rows = by_label(unpii.bench([doc(PERSON, wider, EMAIL)]))
        assert rows["PHONE"]["tp"] == 1
        assert rows["PHONE"]["masked"] == 0.0

    def test_iou_threshold(self):
        wider = {"start": 13, "end": 28, "label": "PHONE"}
        rows = by_label(unpii.bench([doc(PERSON, wider, EMAIL)], iou=1.0))
        assert (rows["PHONE"]["tp"], rows["PHONE"]["fp"], rows["PHONE"]["fn"]) == (0, 1, 1)

    def test_unknown_label_is_not_scored(self):
        rows = by_label(unpii.bench([doc(PERSON, PHONE, {**EMAIL, "label": "OTHER"})]))
        other = rows["OTHER"]
        assert other["support"] == 1 and other["masked"] == 1.0
        assert other["tp"] is other["fp"] is other["fn"] is None
        assert other["precision"] is other["recall"] is other["f1"] is None
        assert "EMAIL" not in rows  # the detection over OTHER is not a false positive
        total = rows["TOTAL"]
        assert (total["support"], total["tp"], total["fp"], total["fn"]) == (3, 2, 0, 0)
        assert total["masked"] == 1.0

    def test_counts_add_up_over_documents(self):
        rows = by_label(unpii.bench([doc(PERSON, PHONE, EMAIL), doc(PERSON)]))
        assert rows["PERSON"]["tp"] == 2
        assert rows["PHONE"]["fp"] == 1
        assert rows["TOTAL"]["support"] == 4

    def test_options_reach_detection(self):
        rows = by_label(unpii.bench([doc(PERSON, PHONE, EMAIL)], ignore_groups=["PHONE"]))
        assert rows["PHONE"]["fn"] == 1

    def test_empty(self):
        rows = unpii.bench([])
        assert len(rows) == 1
        assert rows[0]["label"] == "TOTAL" and rows[0]["support"] == 0
        assert rows[0]["precision"] is None

    def test_reads_jsonl_path(self, jsonl, tmp_path):
        path = jsonl(doc(PERSON, PHONE, EMAIL))
        assert unpii.bench(path) == unpii.bench([doc(PERSON, PHONE, EMAIL)])
        assert unpii.bench(tmp_path / "data.jsonl") == unpii.bench(path)

    def test_blank_lines_are_skipped(self, tmp_path):
        path = tmp_path / "d.jsonl"
        path.write_text("\n" + json.dumps(doc(PERSON)) + "\n\n", encoding="utf-8")
        assert by_label(unpii.bench(path))["PERSON"]["tp"] == 1

    @pytest.mark.parametrize("line", [
        "not json",
        '{"spans": []}',
        '{"text": "abc", "spans": [{"start": 0, "end": 2}]}',
        '{"text": "abc", "spans": [{"start": 2, "end": 9, "label": "PERSON"}]}',
        '{"text": "abc", "spans": [{"start": 1, "end": 1, "label": "PERSON"}]}',
    ])
    def test_invalid_line(self, tmp_path, line):
        path = tmp_path / "bad.jsonl"
        path.write_text(json.dumps(doc(PERSON)) + "\n" + line + "\n", encoding="utf-8")
        with pytest.raises(ValueError, match="line 2"):
            unpii.bench(path)

    def test_invalid_document_in_iterable(self):
        with pytest.raises(ValueError, match="document 2"):
            unpii.bench([doc(PERSON), {"texte": "abc"}])

    def test_unknown_language(self):
        with pytest.raises(ValueError):
            unpii.bench([doc(PERSON)], lang="xx")


class TestDataFrame:
    def test_same_rows(self):
        pl = pytest.importorskip("polars")
        docs = [doc(PERSON, PHONE, {**EMAIL, "label": "OTHER"})]
        df = unpii.bench_to_dataframe(docs)
        assert isinstance(df, pl.DataFrame)
        assert tuple(df.columns) == COLUMNS
        assert df.to_dicts() == unpii.bench(docs)

    def test_empty_keeps_types(self):
        pl = pytest.importorskip("polars")
        df = unpii.bench_to_dataframe([])
        assert df["precision"].dtype == pl.Float64
        assert df["tp"].dtype == pl.Int64


class TestCli:
    def test_table(self, capsys, jsonl):
        path = jsonl(doc(PERSON, PHONE, {**EMAIL, "label": "OTHER"}))
        code, out, err = run(capsys, "bench", path)
        assert code == 0 and err == ""
        assert out == format_table(unpii.bench(path))
        lines = out.splitlines()
        assert lines[0].split() == list(COLUMNS)
        assert lines[1].split() == ["OTHER", "1", "-", "-", "-", "-", "-", "-", "100.0%"]
        assert lines[2].split() == ["PERSON", "1", "1", "0", "0", "100.0%", "100.0%", "100.0%", "100.0%"]
        assert lines[-1].split()[0] == "TOTAL"

    def test_json(self, capsys, jsonl):
        path = jsonl(doc(PERSON, PHONE, EMAIL))
        code, out, _ = run(capsys, "bench", path, "--json")
        assert code == 0
        assert json.loads(out) == unpii.bench(path)

    def test_options(self, capsys, jsonl):
        path = jsonl(doc(PERSON, PHONE, EMAIL))
        _, out, _ = run(capsys, "bench", path, "--json", "--mode", "paranoid", "--ignore", "phone")
        assert json.loads(out) == unpii.bench(path, mode="paranoid", ignore_groups=["PHONE"])

    def test_missing_file(self, capsys, tmp_path):
        code, out, err = run(capsys, "bench", str(tmp_path / "nope.jsonl"))
        assert code == 1 and out == ""
        assert "nope.jsonl" in err

    def test_invalid_file(self, capsys, tmp_path):
        path = tmp_path / "bad.jsonl"
        path.write_text("oops\n", encoding="utf-8")
        code, _, err = run(capsys, "bench", str(path))
        assert code == 1
        assert "line 1" in err

    def test_unknown_group(self, capsys, jsonl):
        code, _, err = run(capsys, "bench", jsonl(doc(PERSON)), "--ignore", "NOPE")
        assert code == 1
        assert "unknown group" in err

    def test_file_is_required(self):
        with pytest.raises(SystemExit) as exc:
            main(["bench"])
        assert exc.value.code == 2

"""Tests for `unpii.bench`, `unpii.bench_to_dataframe` and `unpii bench`."""

import json

import pytest

import unpii
from unpii.bench import COLUMNS, ERROR_COLUMNS, format_csv, format_errors_csv, format_table, score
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
        email = rows["EMAIL"]  # the detection over OTHER is counted, and is not a false positive
        assert (email["fp"], email["detected"], email["spurious"]) == (0, 1, 0)
        total = rows["TOTAL"]
        assert (total["support"], total["tp"], total["fp"], total["fn"]) == (3, 2, 0, 0)
        assert total["masked"] == 1.0
        assert (total["detected"], total["spurious"], total["precision_any"]) == (3, 0, 1.0)

    def test_precision_any_ignores_label_and_boundaries(self):
        # the name annotated as a place, half of the phone number, and nothing over the e-mail
        gold = doc({**PERSON, "label": "LOCATION"}, {**PHONE, "end": PHONE["end"] - 6})
        rows = by_label(unpii.bench([gold]))
        assert (rows["PERSON"]["fp"], rows["PERSON"]["spurious"], rows["PERSON"]["precision_any"]) == (1, 0, 1.0)
        assert (rows["EMAIL"]["detected"], rows["EMAIL"]["spurious"], rows["EMAIL"]["precision_any"]) == (1, 1, 0.0)
        assert (rows["LOCATION"]["detected"], rows["LOCATION"]["precision_any"]) == (0, None)
        total = rows["TOTAL"]
        assert (total["detected"], total["spurious"]) == (3, 1)
        assert total["precision_any"] == pytest.approx(2 / 3)

    def test_per_doc_counts_sum_to_the_rows(self):
        from unpii.bench import COUNTS

        docs = [doc(PERSON, PHONE), doc(PERSON, {**EMAIL, "label": "OTHER"}), {"text": "rien", "spans": []}]
        per_doc = []
        rows = by_label(unpii.bench(docs, per_doc=per_doc))
        assert len(per_doc) == 3 and per_doc[2] == {}
        assert set(per_doc[0]) == {"PERSON", "PHONE", "EMAIL"}
        assert per_doc[0]["EMAIL"] == dict.fromkeys(COUNTS, 0) | {"fp": 1, "detected": 1, "spurious": 1}
        assert per_doc[1]["EMAIL"]["fp"] == 0  # over OTHER: not a false positive
        def summed(key, label=None):
            return sum(c[key] for d in per_doc for name, c in d.items() if label in (None, name))

        for key in set(COUNTS) - {"masked"}:  # a count here, a rate in the rows
            assert summed(key) == rows["TOTAL"][key], key
            for label in ("PERSON", "PHONE", "EMAIL"):
                assert summed(key, label) == rows[label][key], (key, label)
        assert summed("masked") / summed("support") == rows["TOTAL"]["masked"]
        assert summed("masked", "OTHER") == 1 and summed("tp", "OTHER") == 0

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
        assert lines[1].split() == ["EMAIL", "0", "0", "0", "0", "-", "-", "-", "-", "1", "0", "100.0%"]
        assert lines[2].split() == ["OTHER", "1", "-", "-", "-", "-", "-", "-", "100.0%", "0", "0", "-"]
        assert lines[3].split() == ["PERSON", "1", "1", "0", "0", "100.0%", "100.0%", "100.0%", "100.0%",
                                    "1", "0", "100.0%"]
        assert lines[-1].split()[0] == "TOTAL"

    def test_json(self, capsys, jsonl):
        path = jsonl(doc(PERSON, PHONE, EMAIL))
        code, out, _ = run(capsys, "bench", path, "--json")
        assert code == 0
        assert json.loads(out) == unpii.bench(path)

    def test_csv(self, capsys, jsonl):
        path = jsonl(doc(PERSON, PHONE, {**EMAIL, "label": "OTHER"}))
        code, out, err = run(capsys, "bench", path, "--csv")
        assert code == 0 and err == ""
        assert out == format_csv(unpii.bench(path))
        lines = out.splitlines()
        assert lines[0] == ",".join(COLUMNS)
        assert lines[1] == "EMAIL,0,0,0,0,,,,,1,0,1.0"
        assert lines[2] == "OTHER,1,,,,,,,1.0,0,0,"
        assert lines[3] == "PERSON,1,1,0,0,1.0,1.0,1.0,1.0,1,0,1.0"
        assert lines[-1].startswith("TOTAL,")

    def test_csv_and_json_are_exclusive(self, jsonl):
        with pytest.raises(SystemExit) as exc:
            main(["bench", jsonl(doc(PERSON)), "--csv", "--json"])
        assert exc.value.code == 2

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


class TestScore:
    """`unpii.bench.score`: the same metrics for any detector."""

    def test_bench_is_score_with_unpii(self):
        def detect(text):
            return [(s.start, s.end, s.category) for s in unpii.find_spans(text)]

        docs = [doc(PERSON, PHONE, {**EMAIL, "label": "OTHER"}), doc(PERSON)]
        assert score(docs, detect, unpii.groups("fr")) == unpii.bench(docs)

    def test_custom_detector(self):
        rows = by_label(score([doc(PERSON, PHONE)], lambda text: [(3, 9, "PERSON"), (36, 55, "EMAIL")],
                              {"PERSON", "PHONE", "EMAIL"}))
        assert (rows["PERSON"]["tp"], rows["PERSON"]["fp"], rows["PERSON"]["fn"]) == (1, 0, 0)
        assert (rows["PHONE"]["tp"], rows["PHONE"]["fn"], rows["PHONE"]["masked"]) == (0, 1, 0.0)
        assert rows["EMAIL"]["fp"] == 1

    def test_known_label_never_detected_is_a_miss(self):
        rows = by_label(score([doc(EMAIL)], lambda text: [], {"EMAIL"}))
        assert (rows["EMAIL"]["fn"], rows["EMAIL"]["recall"]) == (1, 0.0)

    def test_label_outside_known_is_not_scored(self):
        rows = by_label(score([doc(EMAIL)], lambda text: [(36, 55, "MAIL")], {"PERSON"}))
        assert rows["EMAIL"]["masked"] == 1.0 and rows["EMAIL"]["fn"] is None
        assert (rows["MAIL"]["fp"], rows["MAIL"]["detected"], rows["MAIL"]["spurious"]) == (0, 1, 0)


class TestEdsPseudoSpans:
    """`bench/bench_eds_pseudo.py`: label mapping, without loading edsnlp."""

    @pytest.fixture(scope="class")
    def to_spans(self):
        import importlib.util
        from pathlib import Path

        path = Path(__file__).parents[2] / "bench" / "bench_eds_pseudo.py"
        spec = importlib.util.spec_from_file_location("bench_eds_pseudo", path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module.to_spans

    def test_first_and_last_name_are_merged(self, to_spans):
        text = "Mme Jeanne  Dupont, 29200 Brest"
        ents = [(12, 18, "NOM"), (4, 10, "PRENOM"), (20, 25, "ZIP"), (26, 31, "VILLE")]
        assert to_spans(text, ents) == [(4, 18, "PERSON"), (20, 25, "ZIP_CODE"), (26, 31, "LOCATION")]

    def test_same_group_across_text_is_not_merged(self, to_spans):
        assert to_spans("Dupont et Martin", [(0, 6, "NOM"), (10, 16, "NOM")]) == [
            (0, 6, "PERSON"), (10, 16, "PERSON"),
        ]

    def test_unmapped_label_keeps_its_name(self, to_spans):
        assert to_spans("abc", [(0, 3, "autre")]) == [(0, 3, "AUTRE")]


class TestOpenMedSpans:
    """`bench/bench_openmed.py`: label mapping, without loading openmed."""

    @pytest.fixture(scope="class")
    def to_spans(self):
        import importlib.util
        from pathlib import Path

        bench_dir = Path(__file__).parents[2] / "bench"
        with pytest.MonkeyPatch.context() as mp:
            mp.syspath_prepend(str(bench_dir))  # the script imports annotate_privacy_filter
            spec = importlib.util.spec_from_file_location("bench_openmed", bench_dir / "bench_openmed.py")
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)
        return module.to_spans

    def test_first_and_last_name_are_merged(self, to_spans):
        text = "Mme Jeanne  Dupont, 29200 Brest"
        ents = [(12, 18, "LASTNAME"), (4, 10, "FIRSTNAME"), (20, 25, "postcode"), (26, 31, "STATE")]
        assert to_spans(text, ents) == [(4, 18, "PERSON"), (20, 25, "ZIP_CODE"), (26, 31, "LOCATION")]

    def test_labels_of_both_models_and_of_the_rules(self, to_spans):
        text = "x" * 40
        ents = [(0, 2, "DATEOFBIRTH"), (4, 6, "date_of_birth"), (8, 10, "national_id"), (12, 14, "phone_number")]
        assert [label for _, _, label in to_spans(text, ents)] == ["BIRTH_DATE", "BIRTH_DATE", "SSN", "PHONE"]

    def test_same_group_across_text_is_not_merged(self, to_spans):
        assert to_spans("Dupont et Martin", [(0, 6, "LASTNAME"), (10, 16, "LASTNAME")]) == [
            (0, 6, "PERSON"), (10, 16, "PERSON"),
        ]

    def test_unmapped_label_keeps_its_name(self, to_spans):
        assert to_spans("Dr", [(0, 2, "prefix")]) == [(0, 2, "PREFIX")]


class TestPresidioSpans:
    """`bench/bench_presidio.py`: label mapping, without loading presidio."""

    @pytest.fixture(scope="class")
    def to_spans(self):
        import importlib.util
        from pathlib import Path

        bench_dir = Path(__file__).parents[2] / "bench"
        with pytest.MonkeyPatch.context() as mp:
            mp.syspath_prepend(str(bench_dir))  # the script imports annotate_privacy_filter
            spec = importlib.util.spec_from_file_location("bench_presidio", bench_dir / "bench_presidio.py")
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)
        return module.to_spans

    def test_labels_are_mapped_and_neighbours_merged(self, to_spans):
        text = "Mme Jeanne  Dupont, 06 12 34 56 78"
        results = [(12, 18, "PERSON", 0.85), (4, 10, "PERSON", 0.85), (20, 34, "PHONE_NUMBER", 0.4)]
        assert to_spans(text, results) == [(4, 18, "PERSON"), (20, 34, "PHONE")]

    def test_contained_result_is_dropped(self, to_spans):
        text = "a.b@example.fr FR76 3000"
        results = [(4, 14, "URL", 0.5), (0, 14, "EMAIL_ADDRESS", 1.0), (15, 19, "LOCATION", 0.85),
                   (15, 24, "IBAN_CODE", 1.0)]
        assert to_spans(text, results) == [(0, 14, "EMAIL"), (15, 24, "IBAN")]

    def test_same_text_keeps_the_best_score(self, to_spans):
        results = [(0, 14, "LOCATION", 0.85), (0, 14, "EMAIL_ADDRESS", 1.0)]
        assert to_spans("a.b@example.fr", results) == [(0, 14, "EMAIL")]

    def test_same_group_across_text_is_not_merged(self, to_spans):
        assert to_spans("Dupont et Martin", [(0, 6, "PERSON", 0.85), (10, 16, "PERSON", 0.85)]) == [
            (0, 6, "PERSON"), (10, 16, "PERSON"),
        ]

    def test_unmapped_label_keeps_its_name(self, to_spans):
        assert to_spans("CHU", [(0, 3, "ORGANIZATION", 0.85)]) == [(0, 3, "ORGANIZATION")]


class TestBenchAll:
    """`bench/bench_all.py`: statistics and rendering, without running any tool."""

    @pytest.fixture(scope="class")
    def bench_all(self):
        import importlib.util
        from pathlib import Path

        path = Path(__file__).parents[2] / "bench" / "bench_all.py"
        spec = importlib.util.spec_from_file_location("bench_all", path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module

    @pytest.fixture
    def result(self):
        total = {"label": "TOTAL", "support": 2, "tp": 1, "fp": 1, "fn": 1,
                 "precision": 0.5, "recall": 0.5, "f1": 0.5, "masked": 1.0}
        return {"tool": "unpii-standard", "device": "cpu", "docs": 10, "rows": [total], "load_s": 0.01,
                "rates": [100.0, 200.0, 300.0, 400.0, 500.0], "batch": True,
                "how": "mask_batch", "batch_differs": None, "batch_error": None}

    def test_logged_pass_keeps_order_and_logs_progress(self, bench_all, monkeypatch, capsys):
        monkeypatch.setattr(bench_all, "LOG_EVERY_S", 0)
        assert bench_all.logged_pass(str.upper, ["a", "b", "c"], "pass") == ["A", "B", "C"]
        lines = capsys.readouterr().err.splitlines()
        assert [line.split(",")[0] for line in lines] == ["[bench] pass: 1/3 documents", "[bench] pass: 2/3 documents"]

    def test_timed_logs_each_pass(self, bench_all, capsys):
        assert len(bench_all.timed(lambda: None, 2, 10)) == 2
        err = capsys.readouterr().err
        assert "[bench] timed pass 1/2..." in err and "[bench] timed pass 2/2:" in err

    def test_follow_shows_progress_lines_only(self, bench_all, capsys):
        lines, log_lines = [], []
        bench_all.follow(["[bench] loading the tool...\n", "UserWarning: noise\n"], lines, log_lines)
        assert len(lines) == 2 and len(log_lines) == 1 and log_lines[0].endswith(" loading the tool...")
        err = capsys.readouterr().err
        assert "loading the tool..." in err and "noise" not in err

    def test_stop_group_stops_the_children_too(self, bench_all, tmp_path):
        import subprocess
        import sys
        import time
        from pathlib import Path

        pid_file = tmp_path / "child.pid"
        code = ("import subprocess, sys, time; "
                "child = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(600)']); "
                f"open({str(pid_file)!r}, 'w').write(str(child.pid)); time.sleep(600)")
        proc = subprocess.Popen([sys.executable, "-c", code], start_new_session=True)
        for _ in range(100):
            if pid_file.exists() and pid_file.read_text():
                break
            time.sleep(0.05)
        child = int(pid_file.read_text())
        bench_all.stop_group(proc)
        assert proc.poll() is not None
        for _ in range(100):
            state = Path(f"/proc/{child}/stat")
            if not state.exists() or state.read_text().split(")")[-1].split()[0] == "Z":
                break
            time.sleep(0.05)
        else:
            raise AssertionError("the child of the stopped process is still running")

    def test_summary_is_median_and_quartiles(self, bench_all):
        assert bench_all.summary([500.0, 100.0, 300.0, 200.0, 400.0]) == (300.0, 200.0, 400.0)
        assert bench_all.summary([7.0]) == (7.0, 7.0, 7.0)
        assert bench_all.summary(None) is None

    def test_flatten(self, bench_all, result):
        row = bench_all.flatten(result)
        assert tuple(row) == bench_all.FIELDS
        assert (row["precision"], row["masked"], row["docs"]) == (0.5, 1.0, 10)
        assert (row["docs_s_median"], row["docs_s_q1"], row["docs_s_q3"]) == (300.0, 200.0, 400.0)
        assert row["batch"] == "yes"

    def test_flatten_without_batch(self, bench_all, result):
        result = {**result, "batch": False, "batch_error": "RuntimeError: boom"}
        row = bench_all.flatten(result)
        assert row["batch"] == "no" and row["docs_s_median"] == 300.0
        assert row["error"] == "RuntimeError: boom"
        assert "failed, RuntimeError: boom; timed one document at a time" in bench_all.format_notes([result])
        assert "no batch API" in bench_all.format_notes([{**result, "how": None, "batch_error": None}])

    def test_failed_tool_keeps_its_row(self, bench_all, result):
        failed = {"tool": "presidio", "error": "No module named 'presidio_analyzer'"}
        rows = [bench_all.flatten(result), bench_all.flatten(failed)]
        lines = bench_all.format_comparison(rows).splitlines()
        assert lines[0].split()[:3] == ["tool", "device", "precision"]
        assert lines[0].split()[-3:] == ["batch", "docs/s", "[Q1–Q3]"]
        assert lines[2].split()[-3:] == ["yes", "300", "[200–400]"]
        assert lines[3].split()[:2] == ["presidio", "failed"]
        assert "failed: No module named" in bench_all.format_notes([result, failed])
        assert bench_all.format_comparison_csv(rows).splitlines()[2].startswith("presidio,,")

    def test_start_of_the_workers_is_shown_and_noted(self, bench_all, result):
        result = {**result, "start_s": 2.5, "batch_size": 64}
        row = bench_all.flatten(result)
        assert (row["start_s"], row["batch_size"]) == (2.5, 64)
        lines = bench_all.format_comparison([row]).splitlines()
        assert "start s" in lines[0] and "2.5" in lines[2].split()
        assert "start of the workers (2.5 s) not in docs/s" in bench_all.format_notes([result])

    def test_without_start(self, bench_all):
        assert bench_all.without_start(10.0, 100, 5.0) == 20.0  # 10 s, 5 of them to start
        assert bench_all.without_start(10.0, 100, None) == 10.0
        assert bench_all.without_start(10.0, 100, 12.0) == 10.0  # start longer than the pass: left as is

    def test_precision_any_is_in_the_comparison(self, bench_all, result):
        result["rows"][-1]["precision_any"] = 0.75
        row = bench_all.flatten(result)
        assert row["precision_any"] == 0.75
        lines = bench_all.format_comparison([row, bench_all.flatten({"tool": "x", "error": "boom"})]).splitlines()
        assert lines[0].split()[5:7] == ["masked", "precision_any"] and lines[2].split()[6] == "75.0%"
        assert len(lines[3].split()) == len(lines[0].split()) - 3  # "load s", "start s", "docs/s [Q1–Q3]"

    def test_doc_counts_go_beside_the_report(self, bench_all, tmp_path):
        report = tmp_path / "run.max.json"
        counts = {"columns": ["support", "tp"], "docs": [{"PERSON": [2, 1]}, {}]}
        bench_all.write_doc_counts(str(report), {"unpii-standard": counts, "presidio": counts})
        path = bench_all.doc_counts_path(str(report))
        assert path == tmp_path / "run.max.docs.jsonl"
        lines = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
        assert [line["tool"] for line in lines] == ["unpii-standard", "presidio"]
        assert lines[0]["docs"] == [{"PERSON": [2, 1]}, {}] and lines[0]["columns"] == ["support", "tp"]

    def test_copies_for_start(self, bench_all, monkeypatch):
        monkeypatch.setattr(bench_all, "MIN_STARTS", 10)
        now = [0.0]
        monkeypatch.setattr(bench_all.time, "perf_counter", lambda: now[0])
        runs = []

        def run(copies):  # 12 s to start, 1 s per copy
            runs.append(copies)
            now[0] += 12 + copies

        assert bench_all.copies_for_start(run, 12.0, 13.0) == 120  # 13 s, then 22 s, 72 s, 132 s
        assert runs == [10, 60, 120]
        assert bench_all.copies_for_start(run, 12.0, 120.0) == 1  # long enough as it is
        assert bench_all.copies_for_start(run, None, 0.1) == 1  # no worker to start
        assert runs == [10, 60, 120]

    def test_batch_sizes_are_timed_on_passes_longer_than_the_start(self, bench_all, monkeypatch):
        import argparse

        monkeypatch.setattr(bench_all, "MIN_STARTS", 10)
        now = [0.0]
        monkeypatch.setattr(bench_all.time, "perf_counter", lambda: now[0])
        seen = []

        def batch(texts, size):  # 2 s to start, then 16 is twice as fast as 8
            seen.append((len(texts), size))
            now[0] += 2 + len(texts) * (2 if size == 8 else 1)

        tool = {"batch": batch, "batch_sizes": (8, 16)}
        result = {"start_s": 2.0}
        assert bench_all.best_batch_size(tool, ["a", "b"], argparse.Namespace(batch_size=None), result) == 16
        # 6 s on one copy: 4 copies (18 s), then 8 (34 s), and both sizes on those 16 documents
        assert seen == [(2, 8), (8, 8), (16, 8), (16, 8), (16, 16)]
        assert result["batch_size_rates"] == {8: 0.5, 16: 1.0}

    def test_copies_are_noted(self, bench_all, result):
        result = {**result, "start_s": 2.5, "copies": 40}
        assert "not in docs/s, timed on 40 copies of the documents" in bench_all.format_notes([result])

    def test_best_batch_size_keeps_the_fastest(self, bench_all, monkeypatch):
        import argparse

        clock = iter(range(1000))
        monkeypatch.setattr(bench_all.time, "perf_counter", lambda: float(next(clock)))
        calls = []

        def batch(texts, size):
            calls.append(size)
            if size == 32:
                raise MemoryError("out of memory")
            if size == 16:
                next(clock)  # twice as slow as 8

        tool = {"batch": batch, "batch_sizes": (8, 16, 32, 64)}
        result = {}
        args = argparse.Namespace(batch_size=None)
        assert bench_all.best_batch_size(tool, ["a", "b"], args, result) == 8
        assert calls == [8, 8, 16, 32]  # warm-up, then each size up to the one that fails
        assert result["batch_size"] == 8 and list(result["batch_size_rates"]) == [8, 16]

    def test_start_of_workers(self, bench_all, monkeypatch):
        clock = iter(range(0, 1000, 3))
        monkeypatch.setattr(bench_all.time, "perf_counter", lambda: float(next(clock)))
        calls = []
        tool = {"batch": lambda texts, size: calls.append((texts, size)), "starts_workers": True}
        assert bench_all.start_of_workers(tool, ["", "a", "b"], 8) == 3.0
        assert calls == [(["a"], 8)] * (1 + bench_all.START_REPEAT)  # one document, not an empty one
        assert bench_all.start_of_workers({"batch": None}, ["a"], 8) is None

    def test_best_batch_size_given_or_none(self, bench_all):
        import argparse

        tool = {"batch": None, "batch_sizes": (8, 16)}
        assert bench_all.best_batch_size(tool, ["a"], argparse.Namespace(batch_size=4), {}) == 4
        assert bench_all.best_batch_size({"batch": None}, ["a"], argparse.Namespace(batch_size=4), {}) is None

    def test_eds_gpu_sizing(self, bench_all):
        assert bench_all.eds_gpu_sizing(12) == (2, 32)    # RTX 3060
        assert bench_all.eds_gpu_sizing(32) == (4, 32)    # V100
        assert bench_all.eds_gpu_sizing(80) == (8, 128)   # A100
        assert bench_all.eds_gpu_sizing(141) == (8, 256)  # H200

    def test_every_config_has_a_builder(self, bench_all):
        assert set(bench_all.CONFIGS) == set(bench_all.BUILDERS)


# ── Errors ───────────────────────────────────────────────────────────────────

def _errors(text, gold, preds, known=("PERSON", "LOCATION")):
    errors = []
    doc = {"text": text, "spans": [{"start": s, "end": e, "label": lab} for s, e, lab in gold]}
    score([doc], lambda _: preds, known, errors=errors)
    return errors


def test_errors_missed_and_spurious():
    text = "Vu par Martin à Brest pour un bilan"
    errors = _errors(text, [(7, 13, "PERSON")], [(30, 35, "PERSON")])
    assert [(e["kind"], e["reason"], e["text"]) for e in errors] == [
        ("fn", "missed", "Martin"), ("fp", "spurious", "bilan"),
    ]
    assert errors[0]["doc"] == 1
    assert errors[0]["other_label"] is None
    assert errors[0]["context"] == "Vu par [[Martin]] à Brest pour un bilan"
    assert set(errors[0]) == set(ERROR_COLUMNS)


def test_errors_wrong_label():
    errors = _errors("Vu par Martin", [(7, 13, "PERSON")], [(7, 13, "LOCATION")])
    assert [(e["kind"], e["label"], e["reason"], e["other_label"]) for e in errors] == [
        ("fn", "PERSON", "label", "LOCATION"), ("fp", "LOCATION", "label", "PERSON"),
    ]


def test_errors_boundary():
    text = "Vu par Jean Martin Dupont de Brest"
    errors = _errors(text, [(7, 25, "PERSON")], [(7, 11, "PERSON")])
    assert [(e["kind"], e["reason"], e["text"], e["other_text"]) for e in errors] == [
        ("fn", "boundary", "Jean Martin Dupont", "Jean"), ("fp", "boundary", "Jean", "Jean Martin Dupont"),
    ]


def test_errors_none_when_all_match():
    assert _errors("Vu par Martin", [(7, 13, "PERSON")], [(7, 13, "PERSON")]) == []


def test_errors_context_is_one_line():
    errors = _errors("Nom :\nMartin\nné", [(6, 12, "PERSON")], [])
    assert errors[0]["context"] == "Nom : [[Martin]] né"


def test_errors_csv():
    out = format_errors_csv(_errors("Vu par Martin", [(7, 13, "PERSON")], []))
    assert out.splitlines() == [
        ",".join(ERROR_COLUMNS),
        "1,fn,PERSON,missed,7,13,Martin,,,Vu par [[Martin]]",
    ]


def test_cli_errors_file(tmp_path, capsys):
    data = tmp_path / "data.jsonl"
    data.write_text(
        json.dumps({"text": "Vu par Zzyx", "spans": [{"start": 7, "end": 11, "label": "PERSON"}]}) + "\n",
        encoding="utf-8",
    )
    out = tmp_path / "errors.csv"
    assert main(["bench", str(data), "--errors", str(out)]) == 0
    assert "TOTAL" in capsys.readouterr().out
    lines = out.read_text(encoding="utf-8").splitlines()
    assert lines[0] == ",".join(ERROR_COLUMNS)
    assert lines[1].startswith("1,fn,PERSON,missed,7,11,Zzyx")

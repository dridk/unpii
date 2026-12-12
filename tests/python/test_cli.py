"""Tests for the `unpii` command line interface."""

import io
import subprocess
import sys

import pytest

import unpii
from unpii.cli import main

TEXT = "Dr Martin au 06 12 34 56 78, email: martin@chu-brest.fr"


class FakeStdin:
    """Text stdin backed by a bytes buffer, like the real one."""

    def __init__(self, text):
        self.buffer = io.BytesIO(text.encode("utf-8"))


@pytest.fixture
def stdin(monkeypatch):
    def set_stdin(text):
        monkeypatch.setattr(sys, "stdin", FakeStdin(text))

    return set_stdin


def run(capsys, *argv):
    code = main(list(argv))
    captured = capsys.readouterr()
    return code, captured.out, captured.err


class TestRoot:
    def test_version(self, capsys):
        with pytest.raises(SystemExit) as exc:
            main(["--version"])
        assert exc.value.code == 0
        assert unpii.__version__ in capsys.readouterr().out

    def test_no_command(self, capsys):
        with pytest.raises(SystemExit) as exc:
            main([])
        assert exc.value.code == 2

    def test_unknown_command(self, capsys):
        with pytest.raises(SystemExit) as exc:
            main(["nope"])
        assert exc.value.code == 2


class TestMask:
    def test_stdin(self, capsys, stdin):
        stdin("je suis Raymond\n")
        code, out, _ = run(capsys, "mask")
        assert code == 0
        assert out == "je suis <PERSON>\n"

    def test_dash_is_stdin(self, capsys, stdin):
        stdin(TEXT)
        code, out, _ = run(capsys, "mask", "-")
        assert code == 0
        assert out == unpii.mask(TEXT)

    def test_multiline_matches_library(self, capsys, stdin):
        text = "Patient: Jean Dupont\nné le 12/03/1980\n\nTel 06 12 34 56 78\n"
        stdin(text)
        _, out, _ = run(capsys, "mask")
        assert out == unpii.mask(text)

    def test_style_stars(self, capsys, stdin):
        stdin(TEXT)
        _, out, _ = run(capsys, "mask", "--style", "stars")
        assert out == unpii.mask(TEXT, style="stars")
        assert "<" not in out

    def test_mode_paranoid(self, capsys, stdin):
        stdin(TEXT)
        _, out, _ = run(capsys, "mask", "--mode", "paranoid")
        assert out == unpii.mask(TEXT, mode="paranoid")

    def test_ignore(self, capsys, stdin):
        stdin(TEXT)
        _, out, _ = run(capsys, "mask", "--ignore", "phone", "--ignore", "EMAIL")
        assert out == unpii.mask(TEXT, ignore_groups=["PHONE", "EMAIL"])
        assert "06 12 34 56 78" in out

    def test_ignore_unknown_group(self, capsys, stdin):
        stdin(TEXT)
        code, out, err = run(capsys, "mask", "--ignore", "PHONEE")
        assert code == 1
        assert out == ""
        assert "PHONEE" in err and "PHONE," in err

    def test_lang(self, capsys, stdin):
        text = "Dr Martin, john.doe@example.org"
        stdin(text)
        code, out, _ = run(capsys, "mask", "--lang", "en")
        assert code == 0
        assert out == "Dr <PERSON>, <EMAIL>"

    def test_lang_unknown(self, capsys, stdin):
        stdin(TEXT)
        code, out, err = run(capsys, "mask", "--lang", "xx")
        assert code == 1
        assert out == ""
        assert "'xx'" in err and "fr, en" in err

    def test_ignore_group_absent_from_language(self, capsys, stdin):
        stdin(TEXT)
        code, out, err = run(capsys, "mask", "--lang", "en", "--ignore", "SSN")
        assert code == 1
        assert out == ""
        assert "SSN" in err and "EMAIL" in err

    def test_lang_many_files_to_dir(self, capsys, tmp_path):
        f = tmp_path / "note.txt"
        f.write_text("Dr Martin, john.doe@example.org", encoding="utf-8")
        out_dir = tmp_path / "out"
        code, _, _ = run(capsys, "mask", "--lang", "en", str(f), "-o", str(out_dir))
        assert code == 0
        assert (out_dir / "note.txt").read_text(encoding="utf-8") == "Dr <PERSON>, <EMAIL>"

    def test_mask(self, capsys, stdin):
        text = "le projet Zorglub avance"
        stdin(text)
        _, out, _ = run(capsys, "mask", "--extra", "Zorglub")
        assert out == unpii.mask(text, extra=["Zorglub"])
        assert "Zorglub" not in out

    def test_replace(self, capsys, stdin):
        stdin(TEXT)
        code, out, _ = run(
            capsys, "mask", "--replace", "person=Dupont", "--replace", "PHONE=01 23 45 67 89",
        )
        assert code == 0
        assert out == "Dr Dupont au 01 23 45 67 89, email: <EMAIL>"

    def test_replace_text_may_contain_equals_or_be_empty(self, capsys, stdin):
        stdin("Dr Martin")
        _, out, _ = run(capsys, "mask", "--replace", "PERSON=a=b")
        assert out == "Dr a=b"
        stdin("Dr Martin")
        _, out, _ = run(capsys, "mask", "--replace", "PERSON=")
        assert out == "Dr "

    def test_replace_extra_words(self, capsys, stdin):
        stdin("le projet Zorglub avance")
        _, out, _ = run(capsys, "mask", "--extra", "Zorglub", "--replace", "PII=X")
        assert out == "le projet X avance"

    def test_replace_malformed(self, capsys, stdin):
        stdin(TEXT)
        code, out, err = run(capsys, "mask", "--replace", "PERSON")
        assert code == 1
        assert out == ""
        assert "GROUP=TEXT" in err

    def test_replace_unknown_group(self, capsys, stdin):
        stdin(TEXT)
        code, out, err = run(capsys, "mask", "--lang", "en", "--replace", "SSN=0")
        assert code == 1
        assert out == ""
        assert "SSN" in err and "EMAIL" in err and "PII" in err

    def test_replace_many_files_to_dir(self, capsys, tmp_path):
        f = tmp_path / "note.txt"
        f.write_text("Dr Martin", encoding="utf-8")
        out_dir = tmp_path / "out"
        code, _, _ = run(capsys, "mask", "--replace", "PERSON=Dupont", str(f), "-o", str(out_dir))
        assert code == 0
        assert (out_dir / "note.txt").read_text(encoding="utf-8") == "Dr Dupont"

    def test_invalid_style(self, capsys):
        with pytest.raises(SystemExit) as exc:
            main(["mask", "--style", "nope"])
        assert exc.value.code == 2

    def test_utf8_preserved(self, capsys, stdin):
        text = "résistance de 5 Ω mesurée à l'été\n"
        stdin(text)
        _, out, _ = run(capsys, "mask")
        assert out == unpii.mask(text)
        assert "Ω" in out

    def test_single_file_to_stdout(self, capsys, tmp_path):
        f = tmp_path / "cr.txt"
        f.write_text(TEXT, encoding="utf-8")
        code, out, _ = run(capsys, "mask", str(f))
        assert code == 0
        assert out == unpii.mask(TEXT)
        assert f.read_text(encoding="utf-8") == TEXT

    def test_single_file_to_dir(self, capsys, tmp_path):
        f = tmp_path / "cr.txt"
        f.write_text(TEXT, encoding="utf-8")
        out_dir = tmp_path / "out"
        code, out, _ = run(capsys, "mask", str(f), "-o", str(out_dir))
        assert code == 0
        assert out == ""
        assert (out_dir / "cr.txt").read_text(encoding="utf-8") == unpii.mask(TEXT)

    def test_many_files_to_dir(self, capsys, tmp_path):
        texts = {f"doc{i}.txt": f"Dr Martin, patient {i}, tel 06 12 34 56 7{i}" for i in range(5)}
        for name, text in texts.items():
            (tmp_path / name).write_text(text, encoding="utf-8")
        out_dir = tmp_path / "nested" / "out"
        code, _, _ = run(
            capsys, "mask", "--style", "stars",
            *[str(tmp_path / n) for n in texts], "-o", str(out_dir),
        )
        assert code == 0
        assert sorted(p.name for p in out_dir.iterdir()) == sorted(texts)
        for name, text in texts.items():
            assert (out_dir / name).read_text(encoding="utf-8") == unpii.mask(text, style="stars")
            assert (tmp_path / name).read_text(encoding="utf-8") == text

    def test_many_files_without_output_dir(self, capsys, tmp_path):
        a, b = tmp_path / "a.txt", tmp_path / "b.txt"
        a.write_text("x", encoding="utf-8")
        b.write_text("y", encoding="utf-8")
        with pytest.raises(SystemExit) as exc:
            main(["mask", str(a), str(b)])
        assert exc.value.code == 2
        assert "-o" in capsys.readouterr().err

    def test_missing_file(self, capsys, tmp_path):
        code, out, err = run(capsys, "mask", str(tmp_path / "absent.txt"))
        assert code == 1
        assert out == ""
        assert "absent.txt" in err

    def test_basename_collision(self, capsys, tmp_path):
        (tmp_path / "a").mkdir()
        (tmp_path / "b").mkdir()
        f1, f2 = tmp_path / "a" / "cr.txt", tmp_path / "b" / "cr.txt"
        f1.write_text("x", encoding="utf-8")
        f2.write_text("y", encoding="utf-8")
        out_dir = tmp_path / "out"
        code, _, err = run(capsys, "mask", str(f1), str(f2), "-o", str(out_dir))
        assert code == 1
        assert "cr.txt" in err
        assert not out_dir.exists() or not any(out_dir.iterdir())

    def test_output_would_overwrite_input(self, capsys, tmp_path):
        f = tmp_path / "cr.txt"
        f.write_text(TEXT, encoding="utf-8")
        code, _, err = run(capsys, "mask", str(f), "-o", str(tmp_path))
        assert code == 1
        assert f.read_text(encoding="utf-8") == TEXT

    def test_real_pipe(self):
        proc = subprocess.run(
            [sys.executable, "-m", "unpii", "mask"],
            input="je suis Raymond, né l'été\n".encode("utf-8"),
            capture_output=True,
        )
        assert proc.returncode == 0
        assert proc.stdout.decode("utf-8") == unpii.mask("je suis Raymond, né l'été\n")


class TestSpans:
    def test_stdin(self, capsys, stdin):
        stdin("je suis Raymond")
        code, out, _ = run(capsys, "spans")
        assert code == 0
        assert out == "8-15\tPERSON\tRaymond\n"

    def test_file_matches_library(self, capsys, tmp_path):
        f = tmp_path / "cr.txt"
        f.write_text(TEXT, encoding="utf-8")
        _, out, _ = run(capsys, "spans", str(f))
        expected = [
            f"{s.start}-{s.end}\t{s.category}\t{TEXT[s.start:s.end]}"
            for s in unpii.find_spans(TEXT)
        ]
        assert out.splitlines() == expected
        assert len(expected) >= 3

    def test_no_pii(self, capsys, stdin):
        stdin("rien à signaler")
        code, out, _ = run(capsys, "spans")
        assert code == 0
        assert out == ""

    def test_ignore(self, capsys, stdin):
        stdin(TEXT)
        _, out, _ = run(capsys, "spans", "--ignore", "PHONE")
        assert "PHONE" not in out
        assert "PERSON" in out

    def test_lang(self, capsys, stdin):
        stdin("Dr Martin, john.doe@example.org")
        code, out, _ = run(capsys, "spans", "--lang", "en")
        assert code == 0
        assert out == "3-9\tPERSON\tMartin\n11-31\tEMAIL\tjohn.doe@example.org\n"

    def test_lang_unknown(self, capsys, stdin):
        stdin(TEXT)
        code, out, err = run(capsys, "spans", "--lang", "xx")
        assert code == 1
        assert out == ""
        assert "'xx'" in err

    def test_newline_in_span_is_escaped(self, capsys, stdin):
        stdin("a\nb")
        _, out, _ = run(capsys, "spans", "--extra", "a\nb")
        assert out.count("\n") == 1
        assert "a\\nb" in out

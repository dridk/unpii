"""Helpers shared by the subcommands."""

from __future__ import annotations

import argparse
import sys

GROUPS = (
    "PERSON", "PHONE", "EMAIL", "DATE", "BIRTH_DATE", "LOCATION",
    "ZIP_CODE", "SSN", "IBAN", "URL", "NUMBER",
)


class CliError(Exception):
    """A runtime failure to report on stderr with exit code 1."""


def _group(value: str) -> str:
    group = value.upper()
    if group not in GROUPS:
        raise argparse.ArgumentTypeError(
            f"unknown group {value!r} (choose from {', '.join(GROUPS)})"
        )
    return group


def add_detection_options(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--mode", choices=("standard", "paranoid"), default="standard",
        help="detection level (default: standard)",
    )
    parser.add_argument(
        "--ignore", metavar="GROUP", type=_group, action="append", default=[],
        help="group to leave untouched, repeatable (%s)" % ", ".join(GROUPS),
    )
    parser.add_argument(
        "--mask", metavar="WORD", action="append", default=[],
        help="extra word to mask, repeatable",
    )


def read_text(path: str) -> str:
    """Read one document as UTF-8, byte-faithful; ``-`` is stdin."""
    try:
        if path == "-":
            data = sys.stdin.buffer.read()
        else:
            with open(path, "rb") as f:
                data = f.read()
        return data.decode("utf-8")
    except OSError as e:
        raise CliError(f"{path}: {e.strerror or e}") from e
    except UnicodeDecodeError as e:
        name = "<stdin>" if path == "-" else path
        raise CliError(f"{name}: not valid UTF-8 ({e.reason} at byte {e.start})") from e


def write_stdout(text: str) -> None:
    """Write UTF-8 to stdout without newline translation."""
    buffer = getattr(sys.stdout, "buffer", None)
    if buffer is None:
        sys.stdout.write(text)
    else:
        sys.stdout.flush()
        buffer.write(text.encode("utf-8"))
        buffer.flush()


def fail(message: str) -> int:
    print(f"unpii: error: {message}", file=sys.stderr)
    return 1

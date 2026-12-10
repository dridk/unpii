"""Helpers shared by the subcommands."""

from __future__ import annotations

import argparse
import sys

class CliError(Exception):
    """A runtime failure to report on stderr with exit code 1."""


def add_detection_options(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--mode", choices=("standard", "paranoid"), default="standard",
        help="detection level (default: standard)",
    )
    parser.add_argument(
        "--ignore", metavar="GROUP", type=str.upper, action="append", default=[],
        help="group to leave untouched, repeatable (PERSON, PHONE, EMAIL, DATE, ...; "
             "the available groups depend on --lang)",
    )
    parser.add_argument(
        "--extra", metavar="WORD", action="append", default=[],
        help="extra word to mask, repeatable",
    )


    parser.add_argument(
        "--lang", metavar="CODE", default="fr",
        help="language of the detection rules (default: fr)",
    )


def check_detection_options(args) -> None:
    """Validate --lang and --ignore against what the library embeds."""
    from .. import groups, languages

    available = languages()
    if args.lang.lower() not in available:
        raise CliError(f"unknown language {args.lang!r} (choose from {', '.join(available)})")
    known = groups(args.lang)
    for group in args.ignore:
        if group not in known:
            raise CliError(
                f"unknown group {group!r} for language {args.lang!r} "
                f"(choose from {', '.join(known)})"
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

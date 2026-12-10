"""Command line interface: ``unpii <command> [options]``.

One subcommand = one module exposing ``add_parser(subparsers)`` and
``run(args) -> int``, registered in ``COMMANDS``.
"""

from __future__ import annotations

import argparse
import os
import sys

from . import bench, mask, spans

COMMANDS = [mask, spans, bench]


def build_parser() -> argparse.ArgumentParser:
    from .. import __version__

    parser = argparse.ArgumentParser(
        prog="unpii",
        description="Mask PII in medical text (pseudonymization).",
    )
    parser.add_argument("--version", action="version", version=f"unpii {__version__}")
    subparsers = parser.add_subparsers(dest="command", metavar="<command>", required=True)
    for command in COMMANDS:
        sub = command.add_parser(subparsers)
        sub.set_defaults(run=command.run, parser=sub)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        code = args.run(args)
        sys.stdout.flush()
        return code
    except BrokenPipeError:
        # Reader went away (e.g. `unpii mask f.txt | head`): stop quietly,
        # and keep the interpreter from failing again when it flushes at exit.
        try:
            os.dup2(os.open(os.devnull, os.O_WRONLY), sys.stdout.fileno())
        except (OSError, ValueError):
            pass
        return 0
    except KeyboardInterrupt:
        return 130

"""``unpii mask``: mask PII in stdin or in files."""

from __future__ import annotations

import os

from ._common import (
    CliError, add_detection_options, check_detection_options, fail, read_text, write_stdout,
)

# Files read, masked (in parallel) and written per round: bounds memory.
BATCH_SIZE = 1000
# Group of the --extra words.
EXTRA_GROUP = "PII"


def add_parser(subparsers):
    parser = subparsers.add_parser(
        "mask",
        help="mask PII in text",
        description=(
            "Mask PII. Without FILE (or with -) read one text from stdin and "
            "write it to stdout. Each FILE is one document; several files are "
            "processed in parallel and need -o."
        ),
    )
    parser.add_argument("files", nargs="*", metavar="FILE", help="input files (default: stdin)")
    parser.add_argument(
        "-o", "--output-dir", metavar="DIR",
        help="write each FILE to DIR/<name> instead of stdout",
    )
    parser.add_argument(
        "--style", choices=("placeholder", "stars"), default="placeholder",
        help="<CATEGORY> placeholders or ***** (default: placeholder)",
    )
    parser.add_argument(
        "--replace", metavar="GROUP=TEXT", action="append", default=[],
        help="write TEXT in place of GROUP instead of what --style gives, repeatable "
             "(PERSON=Dupont; PII is the group of the --extra words)",
    )
    add_detection_options(parser)
    return parser


def run(args) -> int:
    files = args.files or ["-"]
    if len(files) > 1 and not args.output_dir:
        args.parser.error("several input files: use -o DIR to write one output per file")
    try:
        check_detection_options(args)
        args.replacements = _parse_replacements(args)
        if args.output_dir:
            _to_directory(files, args)
        else:
            _to_stdout(files[0], args)
    except CliError as e:
        return fail(str(e))
    return 0


def _parse_replacements(args) -> dict[str, str]:
    """``--replace GROUP=TEXT`` values as a dict, groups checked against --lang."""
    from .. import groups

    known = [*groups(args.lang), EXTRA_GROUP]
    replacements = {}
    for item in args.replace:
        group, sep, text = item.partition("=")
        if not sep:
            raise CliError(f"--replace {item!r}: expected GROUP=TEXT")
        group = group.strip().upper()
        if group not in known:
            raise CliError(
                f"unknown group {group!r} for language {args.lang!r} "
                f"(choose from {', '.join(known)})"
            )
        replacements[group] = text
    return replacements


def _to_stdout(path, args) -> None:
    from .. import mask

    text = read_text(path)
    write_stdout(mask(
        text, style=args.style, mode=args.mode,
        ignore_groups=args.ignore, extra=args.extra, lang=args.lang,
        replacements=args.replacements,
    ))


def _to_directory(files, args) -> None:
    from .. import mask_batch

    out_dir = args.output_dir
    targets = _plan_targets(files, out_dir)
    try:
        os.makedirs(out_dir, exist_ok=True)
    except OSError as e:
        raise CliError(f"{out_dir}: {e.strerror or e}") from e

    for i in range(0, len(files), BATCH_SIZE):
        texts = [read_text(path) for path in files[i:i + BATCH_SIZE]]
        results = mask_batch(
            texts, style=args.style, mode=args.mode,
            ignore_groups=args.ignore, extra=args.extra, lang=args.lang,
            replacements=args.replacements,
        )
        for target, result in zip(targets[i:i + BATCH_SIZE], results):
            try:
                with open(target, "wb") as f:
                    f.write(result.encode("utf-8"))
            except OSError as e:
                raise CliError(f"{target}: {e.strerror or e}") from e


def _plan_targets(files, out_dir) -> list[str]:
    """Output path of each input; refuse collisions and overwriting an input."""
    if "-" in files:
        raise CliError("stdin (-) cannot be used with -o")
    targets = []
    seen = {}
    for path in files:
        name = os.path.basename(os.path.normpath(path))
        if name in seen:
            raise CliError(f"{seen[name]} and {path} would both be written to {name} in {out_dir}")
        seen[name] = path
        target = os.path.join(out_dir, name)
        if os.path.realpath(target) == os.path.realpath(path):
            raise CliError(f"{path}: output would overwrite the input (choose another -o DIR)")
        targets.append(target)
    return targets

"""``unpii spans``: list detected PII without masking."""

from __future__ import annotations

from ._common import (
    CliError, add_detection_options, check_detection_options, fail, read_text, write_stdout,
)

_ESCAPES = str.maketrans({"\\": "\\\\", "\n": "\\n", "\r": "\\r", "\t": "\\t"})


def add_parser(subparsers):
    parser = subparsers.add_parser(
        "spans",
        help="list detected PII without masking",
        description=(
            "Dry run: print one detection per line as START-END, CATEGORY and "
            "the matched text, tab-separated. Offsets are character indices."
        ),
    )
    parser.add_argument("file", nargs="?", default="-", metavar="FILE", help="input file (default: stdin)")
    add_detection_options(parser)
    return parser


def run(args) -> int:
    from .. import find_spans

    try:
        check_detection_options(args)
        text = read_text(args.file)
    except CliError as e:
        return fail(str(e))
    spans = find_spans(
        text, mode=args.mode, ignore_groups=args.ignore, extra=args.extra, lang=args.lang,
    )
    write_stdout("".join(
        f"{s.start}-{s.end}\t{s.category}\t{text[s.start:s.end].translate(_ESCAPES)}\n"
        for s in spans
    ))
    return 0

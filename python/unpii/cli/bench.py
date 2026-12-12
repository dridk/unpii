"""``unpii bench``: detection metrics against an annotated JSONL file."""

from __future__ import annotations

from ._common import CliError, add_detection_options, check_detection_options, fail, write_stdout


def add_parser(subparsers):
    parser = subparsers.add_parser(
        "bench",
        help="score detection against an annotated JSONL file",
        description=(
            "Compare detected PII with annotations and print one row of metrics "
            "per label. FILE holds one JSON document per line: "
            '{"text": "...", "spans": [{"start": 0, "end": 5, "label": "PERSON"}]}. '
            "Offsets are character indices, labels are unpii groups. A label "
            "unknown to the language is only reported for its masked rate."
        ),
    )
    parser.add_argument("file", metavar="FILE", help="annotated JSONL file")
    output = parser.add_mutually_exclusive_group()
    output.add_argument("--json", action="store_true", help="print the rows as JSON instead of a table")
    output.add_argument("--csv", action="store_true", help="print the rows as CSV instead of a table")
    parser.add_argument(
        "--errors", metavar="CSV",
        help="write every false positive and false negative to this CSV file, with its context",
    )
    add_detection_options(parser)
    return parser


def run(args) -> int:
    import json

    from ..bench import bench, format_csv, format_errors_csv, format_table

    try:
        check_detection_options(args)
        errors = [] if args.errors else None
        try:
            rows = bench(
                args.file, mode=args.mode, lang=args.lang,
                ignore_groups=args.ignore, extra=args.extra, errors=errors,
            )
        except OSError as e:
            raise CliError(f"{args.file}: {e.strerror or e}") from e
        except ValueError as e:
            raise CliError(str(e)) from e
        if args.errors:
            try:
                with open(args.errors, "w", encoding="utf-8", newline="") as f:
                    f.write(format_errors_csv(errors))
            except OSError as e:
                raise CliError(f"{args.errors}: {e.strerror or e}") from e
    except CliError as e:
        return fail(str(e))
    if args.json:
        write_stdout(json.dumps(rows, indent=2) + "\n")
    else:
        write_stdout(format_csv(rows) if args.csv else format_table(rows))
    return 0

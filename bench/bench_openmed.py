"""Score OpenMed against an annotated JSONL file, or annotate .txt files with it as JSONL.

    uv run --with 'openmed[hf]' python bench/bench_openmed.py data.jsonl          # table of scores
    uv run --with 'openmed[hf]' python bench/bench_openmed.py data.jsonl --csv
    uv run --with 'openmed[hf]' python bench/bench_openmed.py notes/ -o silver.jsonl   # annotate
    uv run unpii bench data.jsonl          # same table, for unpii

Needs ``openmed[hf]`` (Python >= 3.11.5, pulls ``torch`` and ``transformers``),
which is not a dependency of unpii. The model runs locally: no text leaves
the machine.

Two modes:
- Without ``-o``: FILE is an annotated JSONL file. Same input, same scoring
  code (``unpii.bench.score``) and same output as ``unpii bench``: only the
  detector changes.
- With ``-o``: FILE is a folder of ``.txt`` files (searched recursively) or
  one ``.txt`` file. Writes one ``{"file", "text", "spans"}`` line per file,
  the format of ``unpii bench``. The output holds the raw texts, do not commit
  it. It is a silver reference, not a ground truth, and scoring OpenMed on it
  would be scoring it against itself.

The detector is ``openmed.extract_pii`` with the default model of ``--lang``
(``OpenMed/OpenMed-PII-French-SuperClinical-Small-44M-v1`` for ``fr``) and its
smart merging, which adds OpenMed's own regex rules (``national_id``...).

Labels are mapped to the unpii groups (``LABEL_MAP``), and the scored labels
are the unpii groups of ``--lang``:
- OpenMed has no NUMBER in French: annotated NUMBER spans count as misses.
- Adjacent detections of the same group are merged (first name + last name,
  building number + street + city).
- A text that OpenMed refuses (a line of 100 dashes is "suspicious content")
  has no detection: its annotated spans count as misses.
- Labels that unpii does not target (``PREFIX``, ``AGE``, ``GENDER``,
  ``JOBTITLE``, ``ORGANIZATION``, ``TIME``...) keep their name: they are not
  scored, but they count in the ``masked`` column, and in a JSONL written with
  ``-o`` they show up as labels that unpii leaves unmasked.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from annotate_privacy_filter import find_files, merge_adjacent

# ── OpenMed label → unpii group ──────────────────────────────────────────────
# Keys are lower-cased without underscores: the French model says FIRSTNAME,
# the English one first_name, the regex rules national_id.

LABEL_MAP: dict[str, str] = {
    "firstname": "PERSON",
    "middlename": "PERSON",
    "lastname": "PERSON",
    "name": "PERSON",
    "person": "PERSON",
    "dateofbirth": "BIRTH_DATE",
    "date": "DATE",
    "datetime": "DATE",
    "phone": "PHONE",
    "phonenumber": "PHONE",
    "faxnumber": "PHONE",
    "email": "EMAIL",
    "url": "URL",
    "street": "LOCATION",
    "streetaddress": "LOCATION",
    "buildingnumber": "LOCATION",
    "secondaryaddress": "LOCATION",
    "address": "LOCATION",
    "city": "LOCATION",
    "county": "LOCATION",
    "state": "LOCATION",
    "country": "LOCATION",
    "location": "LOCATION",
    "zipcode": "ZIP_CODE",
    "postcode": "ZIP_CODE",
    "ssn": "SSN",
    "nationalid": "SSN",
    "iban": "IBAN",
    "medicalrecordnumber": "NUMBER",
    "healthplanbeneficiarynumber": "NUMBER",
    "id": "NUMBER",
    "idnum": "NUMBER",
}


def to_spans(text: str, ents) -> list[tuple[int, int, str]]:
    """Map ``(start, end, OpenMed label)`` entities to unpii groups and merge neighbours.

    Detections of the same group separated only by whitespace become one span.
    A label missing from ``LABEL_MAP`` keeps its name, upper-cased.
    """
    spans = [
        {"start": start, "end": end, "label": LABEL_MAP.get(label.lower().replace("_", ""), label.upper())}
        for start, end, label in ents
    ]
    return [(s["start"], s["end"], s["label"]) for s in merge_adjacent(text, spans)]


def load(lang: str, model: str | None, threshold: float, device: str | None, refused: list | None = None,
         loader=None):
    """Return a ``detect(text) -> [(start, end, label)]`` function running OpenMed.

    OpenMed refuses some texts (a run of 100 identical characters such as a
    line of dashes, mostly punctuation...): such a document has no detection,
    and its error is appended to ``refused`` when given. ``loader`` is an
    OpenMed ``ModelLoader`` to share; without one, ``extract_pii`` would load
    the model again at every call.
    """
    import sys

    from openmed import ModelLoader, OpenMedConfig, extract_pii

    config = OpenMedConfig(device=device)
    kwargs = {
        "lang": lang,
        "confidence_threshold": threshold,
        "use_smart_merging": True,
        "config": config,
        "loader": loader or ModelLoader(config),
    }
    if model:
        kwargs["model_name"] = model

    def detect(text: str) -> list[tuple[int, int, str]]:
        if not text.strip():  # extract_pii rejects an empty text
            return []
        try:
            result = extract_pii(text, **kwargs)
        except ValueError as e:  # InputValidationError: the text is refused before the model
            if refused is not None:
                refused.append(str(e))
            else:
                print(f"openmed: document refused, no detection ({e})", file=sys.stderr)
            return []
        ents = [(e.start, e.end, e.label) for e in result.entities if e.start is not None and e.end is not None]
        return to_spans(text, ents)

    return detect


def annotate(args, detect) -> None:
    """Write one JSONL line per .txt file of ``args.input``."""
    files = find_files(args.input)[: args.limit]
    if not files:
        raise SystemExit(f"{args.input}: no .txt file found")
    root = args.input if args.input.is_dir() else args.input.parent

    n_spans = 0
    with open(args.output, "w", encoding="utf-8") as f:
        for i, path in enumerate(files, 1):
            text = path.read_text(encoding=args.encoding)
            spans = [{"start": start, "end": end, "label": label} for start, end, label in detect(text)]
            n_spans += len(spans)
            doc = {"file": str(path.relative_to(root)), "text": text, "spans": spans}
            f.write(json.dumps(doc, ensure_ascii=False) + "\n")
            print(f"\r{i}/{len(files)}", end="", flush=True)
    print(f"\r{len(files)} documents, {n_spans} spans written to {args.output}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("input", metavar="FILE", type=Path,
                        help="annotated JSONL file, as for unpii bench; with -o, folder of .txt files or one .txt file")
    parser.add_argument("-o", "--output", default=None,
                        help="annotate the .txt files of FILE and write them to this JSONL file, instead of scoring")
    output = parser.add_mutually_exclusive_group()
    output.add_argument("--json", action="store_true", help="print the rows as JSON instead of a table")
    output.add_argument("--csv", action="store_true", help="print the rows as CSV instead of a table")
    parser.add_argument("--lang", default="fr",
                        help="language: OpenMed default model and unpii groups that are scored (default: fr)")
    parser.add_argument("--model", default=None,
                        help="OpenMed model name or local path (default: the OpenMed model of --lang)")
    parser.add_argument("--threshold", type=float, default=0.5, help="minimum confidence of an entity (default: 0.5)")
    parser.add_argument("--device", default=None, help="torch device (default: chosen by OpenMed)")
    parser.add_argument("--limit", type=int, default=None, help="with -o: max documents to write")
    parser.add_argument("--encoding", default="utf-8", help="with -o: encoding of the .txt files (default: utf-8)")
    args = parser.parse_args()
    if args.output and (args.json or args.csv):
        parser.error("--json and --csv print scores: not allowed with -o")

    import unpii
    from unpii.bench import format_csv, format_table, score

    try:
        known = unpii.groups(args.lang)
    except ValueError as e:
        raise SystemExit(str(e)) from e

    detect = load(args.lang, args.model, args.threshold, args.device)

    if args.output:
        annotate(args, detect)
        return

    try:
        rows = score(str(args.input), detect, known)
    except OSError as e:
        raise SystemExit(f"{args.input}: {e.strerror or e}") from e
    except ValueError as e:
        raise SystemExit(str(e)) from e
    if args.json:
        print(json.dumps(rows, indent=2))
    else:
        print(format_csv(rows) if args.csv else format_table(rows), end="")


if __name__ == "__main__":
    main()

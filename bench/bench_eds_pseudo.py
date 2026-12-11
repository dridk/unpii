"""Score eds-pseudo against an annotated JSONL file, with the metrics of ``unpii bench``.

    uv run python bench/bench_eds_pseudo.py data.jsonl                  # hybrid: model + rules
    uv run python bench/bench_eds_pseudo.py data.jsonl --engine ml      # model only
    uv run python bench/bench_eds_pseudo.py data.jsonl --engine rules   # rules only
    uv run python bench/bench_eds_pseudo.py data.jsonl --csv            # CSV instead of a table
    uv run unpii bench data.jsonl          # same table, for unpii

Same input, same scoring code (``unpii.bench.score``) and same output as
``unpii bench``: only the detector changes. Needs ``edsnlp``, ``eds-pseudo``
and ``torch``, which are not dependencies of unpii. Everything runs locally.

Three engines:
- ``hybrid`` (default): the published pipeline ``AP-HP/eds-pseudo-public`` as
  it is, a transformer NER plus the eds-pseudo rules.
- ``ml``: the same pipeline with its rule components (``RULE_PIPES``)
  disabled, so that entities come from the NER alone.
- ``rules``: the eds-pseudo rule components alone (simple_rules, addresses,
  dates, context), without any model. ``--model`` is ignored.

The scored labels are the unpii groups of ``--lang``, so that both tables
cover the same labels:
- eds-pseudo has no IBAN or URL: annotated spans of those labels count as
  misses.
- ``IPP`` and ``NDA`` (patient and stay identifiers) are mapped to NUMBER.
- Adjacent detections of the same group (first name + last name) are merged.
"""

from __future__ import annotations

import argparse
import json

MODEL = "AP-HP/eds-pseudo-public"
ENGINES = ("hybrid", "ml", "rules")
# Rule-based detectors of the published pipeline, disabled by ``--engine ml``.
RULE_PIPES = ("simple-rules", "addresses", "context")

# ── eds-pseudo label → unpii group ───────────────────────────────────────────

LABEL_MAP: dict[str, str] = {
    "NOM": "PERSON",
    "PRENOM": "PERSON",
    "TEL": "PHONE",
    "MAIL": "EMAIL",
    "DATE": "DATE",
    "DATE_NAISSANCE": "BIRTH_DATE",
    "ADRESSE": "LOCATION",
    "VILLE": "LOCATION",
    "HOPITAL": "LOCATION",
    "ZIP": "ZIP_CODE",
    "SECU": "SSN",
    "IPP": "NUMBER",
    "NDA": "NUMBER",
}


def to_spans(text: str, ents) -> list[tuple[int, int, str]]:
    """Map ``(start, end, eds label)`` entities to unpii groups and merge neighbours.

    Detections of the same group separated only by whitespace become one span.
    A label missing from ``LABEL_MAP`` keeps its name, upper-cased.
    """
    merged: list[list] = []
    for start, end, label in sorted(ents):
        label = LABEL_MAP.get(label, label.upper())
        last = merged[-1] if merged else None
        if last and last[2] == label and start >= last[1] and not text[last[1]:start].strip():
            last[1] = end
        else:
            merged.append([start, end, label])
    return [(start, end, label) for start, end, label in merged]


def load(engine: str, model: str):
    """Build the edsnlp pipeline of an engine."""
    import edsnlp

    if engine in ("hybrid", "ml"):
        nlp = edsnlp.load(model)
        if engine == "ml":
            missing = [name for name in RULE_PIPES if name not in nlp.pipe_names]
            if missing or "ner" not in nlp.pipe_names:
                raise SystemExit(f"{model}: unexpected components {nlp.pipe_names}, cannot isolate the NER")
            nlp.select_pipes(disable=list(RULE_PIPES))
        return nlp
    nlp = edsnlp.blank("eds")
    nlp.add_pipe("eds.normalizer")
    nlp.add_pipe("eds_pseudo.simple_rules", config={"pattern_keys": ["TEL", "MAIL", "SECU", "PERSON"]})
    nlp.add_pipe("eds_pseudo.addresses")
    nlp.add_pipe("eds_pseudo.dates")
    nlp.add_pipe("eds_pseudo.context")
    return nlp


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("file", metavar="FILE", help="annotated JSONL file, as for unpii bench")
    output = parser.add_mutually_exclusive_group()
    output.add_argument("--json", action="store_true", help="print the rows as JSON instead of a table")
    output.add_argument("--csv", action="store_true", help="print the rows as CSV instead of a table")
    parser.add_argument("--lang", default="fr", help="language whose unpii groups are scored (default: fr)")
    parser.add_argument("--engine", choices=ENGINES, default="hybrid",
                        help="hybrid: model plus rules, ml: model alone, rules: rules alone (default: hybrid)")
    parser.add_argument("--model", default=MODEL,
                        help=f"edsnlp model name or local path, for hybrid and ml (default: {MODEL})")
    args = parser.parse_args()

    import unpii
    from unpii.bench import format_csv, format_table, score

    try:
        known = unpii.groups(args.lang)
    except ValueError as e:
        raise SystemExit(str(e)) from e

    nlp = load(args.engine, args.model)

    def detect(text: str) -> list[tuple[int, int, str]]:
        doc = nlp(text)
        return to_spans(text, [(e.start_char, e.end_char, e.label_) for e in doc.ents])

    try:
        rows = score(args.file, detect, known)
    except OSError as e:
        raise SystemExit(f"{args.file}: {e.strerror or e}") from e
    except ValueError as e:
        raise SystemExit(str(e)) from e
    if args.json:
        print(json.dumps(rows, indent=2))
    else:
        print(format_csv(rows) if args.csv else format_table(rows), end="")


if __name__ == "__main__":
    main()

"""Score Microsoft Presidio against an annotated JSONL file, with the metrics of ``unpii bench``.

    uv run --with presidio-analyzer --with "$FR_MODEL" python bench/bench_presidio.py data.jsonl
    uv run --with presidio-analyzer --with "$FR_MODEL" python bench/bench_presidio.py data.jsonl --csv
    uv run unpii bench data.jsonl          # same table, for unpii

with the spaCy model given as a wheel, since spaCy models are not on PyPI:

    FR_MODEL='fr_core_news_lg @ https://github.com/explosion/spacy-models/releases/download/fr_core_news_lg-3.8.0/fr_core_news_lg-3.8.0-py3-none-any.whl'

Same input, same scoring code (``unpii.bench.score``) and same output as
``unpii bench``: only the detector changes. Needs ``presidio-analyzer`` and a
spaCy model, which are not dependencies of unpii. Everything runs locally.

The detector is the ``AnalyzerEngine`` of Presidio with the recognizers it
ships for ``--lang`` and the spaCy model of ``--model`` (``fr_core_news_lg``
for ``fr``, ``en_core_web_lg`` for ``en``). In French that is the spaCy NER
(persons, locations, organizations) plus the language-independent regex
recognizers (e-mail, phone, IBAN, URL, numeric dates...).

Labels are mapped to the unpii groups (``LABEL_MAP``), and the scored labels
are the unpii groups of ``--lang``:
- Presidio has no BIRTH_DATE and no ZIP_CODE, and in French no SSN and no
  NUMBER: annotated spans of those labels count as misses (a birth date found
  as ``DATE_TIME`` is a DATE false positive, the ``masked`` column stays right).
- The French spaCy models have no date entity: only the numeric dates of the
  regex recognizer are found, not ``3 mars 2021``.
- Presidio returns overlapping results (``URL`` inside an ``EMAIL_ADDRESS``,
  two labels on the same text). As its anonymizer does, a result contained in
  another one is dropped, and of two results on the same text the higher score
  wins.
- Adjacent detections of the same group are merged.
- Labels that unpii does not target (``ORGANIZATION``, ``NRP``,
  ``CREDIT_CARD``, ``IP_ADDRESS``...) keep their name: they are not scored,
  but they count in the ``masked`` column.
"""

from __future__ import annotations

import argparse
import json

from annotate_privacy_filter import merge_adjacent

SPACY_MODELS: dict[str, str] = {"fr": "fr_core_news_lg", "en": "en_core_web_lg"}

# ── Presidio entity → unpii group ────────────────────────────────────────────

LABEL_MAP: dict[str, str] = {
    "PERSON": "PERSON",
    "LOCATION": "LOCATION",
    "PHONE_NUMBER": "PHONE",
    "EMAIL_ADDRESS": "EMAIL",
    "EMAIL": "EMAIL",
    "DATE_TIME": "DATE",
    "IBAN_CODE": "IBAN",
    "URL": "URL",
    "US_SSN": "SSN",
    "MEDICAL_LICENSE": "NUMBER",
    "ID": "NUMBER",
}


def to_spans(text: str, results) -> list[tuple[int, int, str]]:
    """Turn ``(start, end, Presidio entity, score)`` results into unpii spans.

    A result contained in another one is dropped (on the same text, the lower
    score), labels are mapped to unpii groups, then detections of the same
    group separated only by whitespace become one span. An entity missing
    from ``LABEL_MAP`` keeps its name.
    """
    spans: list[dict] = []
    max_end = -1
    # A container sorts before what it contains, and the best score first on equal spans.
    for start, end, label, _ in sorted(results, key=lambda r: (r[0], -r[1], -r[3])):
        if end <= max_end:
            continue
        max_end = end
        spans.append({"start": start, "end": end, "label": LABEL_MAP.get(label, label.upper())})
    return [(s["start"], s["end"], s["label"]) for s in merge_adjacent(text, spans)]


def build_analyzer(lang: str, model: str):
    """Build the Presidio ``AnalyzerEngine`` of a language, with a spaCy model."""
    import logging

    from presidio_analyzer import AnalyzerEngine, RecognizerRegistry
    from presidio_analyzer.nlp_engine import NlpEngineProvider

    # Presidio warns about every spaCy label it has no entity for.
    logging.getLogger("presidio-analyzer").setLevel(logging.ERROR)

    try:
        nlp_engine = NlpEngineProvider(nlp_configuration={
            "nlp_engine_name": "spacy",
            "models": [{"lang_code": lang, "model_name": model}],
        }).create_engine()
    except (OSError, SystemExit) as e:  # spaCy tries to download a missing model, then exits
        raise SystemExit(f"spaCy model {model} is not installed, see the top of {__file__}") from e
    registry = RecognizerRegistry(supported_languages=[lang])
    registry.load_predefined_recognizers(languages=[lang], nlp_engine=nlp_engine)
    return AnalyzerEngine(nlp_engine=nlp_engine, registry=registry, supported_languages=[lang])


def load(lang: str, model: str, threshold: float):
    """Return a ``detect(text) -> [(start, end, label)]`` function running Presidio."""
    analyzer = build_analyzer(lang, model)

    def detect(text: str) -> list[tuple[int, int, str]]:
        results = analyzer.analyze(text, language=lang, score_threshold=threshold)
        return to_spans(text, [(r.start, r.end, r.entity_type, r.score) for r in results])

    return detect


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("file", metavar="FILE", help="annotated JSONL file, as for unpii bench")
    output = parser.add_mutually_exclusive_group()
    output.add_argument("--json", action="store_true", help="print the rows as JSON instead of a table")
    output.add_argument("--csv", action="store_true", help="print the rows as CSV instead of a table")
    parser.add_argument("--lang", default="fr",
                        help="language: Presidio recognizers and unpii groups that are scored (default: fr)")
    parser.add_argument("--model", default=None,
                        help="installed spaCy model (default: fr_core_news_lg for fr, en_core_web_lg for en)")
    parser.add_argument("--threshold", type=float, default=0.0,
                        help="minimum score of a Presidio result (default: 0, as Presidio)")
    args = parser.parse_args()

    import unpii
    from unpii.bench import format_csv, format_table, score

    try:
        known = unpii.groups(args.lang)
    except ValueError as e:
        raise SystemExit(str(e)) from e
    lang = args.lang.lower()
    model = args.model or SPACY_MODELS.get(lang)
    if not model:
        raise SystemExit(f"no default spaCy model for {lang}: pass --model")

    detect = load(lang, model, args.threshold)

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

"""Convert LukasKunhardt/multilingual-clinical-deid-benchmark to the JSONL format of ``unpii bench``.

    uv run --with datasets python bench/convert_clinical_deid.py -o clinical_deid_fr.jsonl
    uv run --with datasets python bench/convert_clinical_deid.py -o clinical_deid_en.jsonl --lang en
    uv run unpii bench clinical_deid_fr.jsonl

Synthetic doctor's letters in 22 European languages (150 per language), with
hospital headers, addresses, phone numbers and identifiers, annotated by
character span. All people and numbers are invented.

The dataset has seven coarse labels. The ones that cover several unpii groups
are split on the annotated text itself, or on the words just before it:
- ``NAME`` → PERSON.
- ``DATE`` → BIRTH_DATE after a birth word (``né le``, ``date de naissance``,
  ``born``, ``DOB``), else DATE.
- ``LOCATION`` → ZIP_CODE when it is only a postal code, else LOCATION.
- ``CONTACT`` → EMAIL with an ``@``, URL with ``http`` or ``www.``, else PHONE.
- ``ID`` → SSN for a French NIR (15 digits starting with 1 or 2), else NUMBER
  (patient and stay identifiers, as ``bench_eds_pseudo.py`` maps IPP and NDA).
- ``AGE`` and ``ORGANIZATION`` have no unpii equivalent and keep their name:
  ``unpii bench`` reports whether they end up masked, without scoring them.
"""

from __future__ import annotations

import argparse
import json
import re

DATASET = "LukasKunhardt/multilingual-clinical-deid-benchmark"
SPLITS = ("train", "dev", "test")

# Characters read before a DATE span to look for a birth word.
BIRTH_WINDOW = 30
BIRTH = re.compile(
    r"(?i)\b(?:n[ée]e?s?(?:\s+le)?|naissance|ddn|born(?:\s+on)?|d\.?o\.?b\.?|date\s+of\s+birth|birth\s*date)"
    r"\s*[:\-]?\s*$"
)
ZIP = re.compile(r"(?:\d{5}|\d{4}|[A-Z]\d{2}\s?[A-Z0-9]{4}|[A-Z]{1,2}\d[A-Z\d]?\s?\d[A-Z]{2})")
NIR = re.compile(r"[12](?:\s?\d){14}")


def label_of(label: str, text: str, start: int, end: int) -> str:
    """unpii group of one annotated span (see the module docstring)."""
    value = text[start:end].strip()
    if label == "NAME":
        return "PERSON"
    if label == "DATE":
        return "BIRTH_DATE" if BIRTH.search(text[max(0, start - BIRTH_WINDOW):start]) else "DATE"
    if label == "LOCATION":
        return "ZIP_CODE" if ZIP.fullmatch(value) else "LOCATION"
    if label == "CONTACT":
        if "@" in value:
            return "EMAIL"
        return "URL" if re.search(r"(?i)https?://|www\.", value) else "PHONE"
    if label == "ID":
        return "SSN" if NIR.fullmatch(value) else "NUMBER"
    return label


def convert(split: str, lang: str) -> list[dict]:
    """One ``{"text", "spans"}`` document per letter of the split in that language."""
    from datasets import load_dataset

    docs = []
    for row in load_dataset(DATASET, split=split):
        if row["language"] != lang:
            continue
        text = row["text"]
        spans = [
            {"start": s["start"], "end": s["end"], "label": label_of(s["label"], text, s["start"], s["end"])}
            for s in sorted(row["spans"], key=lambda s: (s["start"], s["end"]))
        ]
        docs.append({"text": text, "spans": spans})
    return docs


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("-o", "--output", required=True, help="JSONL file to write")
    parser.add_argument("--lang", default="fr", help="language code of the letters (default: fr)")
    parser.add_argument(
        "--split", choices=(*SPLITS, "all"), default="all",
        help="dataset split to convert (default: all)",
    )
    parser.add_argument("--limit", type=int, default=None, help="max documents to write")
    args = parser.parse_args()

    lang = args.lang.lower()
    docs = [doc for split in (SPLITS if args.split == "all" else (args.split,)) for doc in convert(split, lang)]
    if not docs:
        raise SystemExit(f"no letter in language {lang!r}")
    if args.limit is not None:
        docs = docs[: args.limit]

    with open(args.output, "w", encoding="utf-8") as f:
        for doc in docs:
            f.write(json.dumps(doc, ensure_ascii=False) + "\n")
    print(f"{len(docs)} documents written to {args.output}")


if __name__ == "__main__":
    main()

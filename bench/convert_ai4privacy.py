"""Convert ai4privacy/pii-masking-300k to the JSONL format of ``unpii bench``.

    uv run --with datasets python bench/convert_ai4privacy.py -o fr.jsonl
    uv run unpii bench fr.jsonl

Labels without an unpii equivalent become ``OTHER``: ``unpii bench`` reports
whether they end up masked, without scoring them.
"""

from __future__ import annotations

import argparse
import json

# ── Dataset label → unpii group ──────────────────────────────────────────────

LABEL_MAP: dict[str, str] = {
    "GIVENNAME1": "PERSON",
    "GIVENNAME2": "PERSON",
    "LASTNAME1": "PERSON",
    "LASTNAME2": "PERSON",
    "LASTNAME3": "PERSON",
    "TITLE": "PERSON",
    "TEL": "PHONE",
    "EMAIL": "EMAIL",
    "DATE": "DATE",
    "TIME": "DATE",
    "BOD": "BIRTH_DATE",
    "ADDRESS": "LOCATION",
    "STREET": "LOCATION",
    "CITY": "LOCATION",
    "BUILDING": "LOCATION",
    "STATE": "LOCATION",
    "COUNTRY": "LOCATION",
    "POSTCODE": "ZIP_CODE",
    "SOCIALNUMBER": "SSN",
}

OTHER = "OTHER"


def convert(row) -> dict:
    return {
        "text": row["source_text"],
        "spans": [
            {"start": m["start"], "end": m["end"], "label": LABEL_MAP.get(m["label"], OTHER)}
            for m in row["privacy_mask"]
        ],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("-o", "--output", required=True, help="JSONL file to write")
    parser.add_argument("--language", default="French", help="dataset language to keep (default: French)")
    parser.add_argument("--limit", type=int, default=None, help="max documents to write")
    args = parser.parse_args()

    from datasets import load_dataset

    ds = load_dataset("ai4privacy/pii-masking-300k", split="train")
    ds = ds.filter(lambda x: x["language"] == args.language)
    if args.limit is not None:
        ds = ds.select(range(min(args.limit, len(ds))))

    with open(args.output, "w", encoding="utf-8") as f:
        for row in ds:
            f.write(json.dumps(convert(row), ensure_ascii=False) + "\n")
    print(f"{len(ds)} documents written to {args.output}")


if __name__ == "__main__":
    main()

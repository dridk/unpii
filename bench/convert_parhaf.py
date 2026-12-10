"""Convert HealthDataHub/PARHAF-pseudo-annotated to the JSONL format of ``unpii bench``.

    uv run --with datasets python bench/convert_parhaf.py -o parhaf.jsonl
    uv run unpii bench parhaf.jsonl

French clinical reports of fictional patients, annotated by hand. Categories
without an unpii equivalent (FAMILY_STATUS, PATIENT_SOCIAL_IDENTITY, ...) keep
their name: ``unpii bench`` reports whether they end up masked, without
scoring them.
Adjacent spans of the same label (first name + last name) are merged, so the
supports are lower than the counts of the dataset card.
"""

from __future__ import annotations

import argparse
import json

DATASET = "HealthDataHub/PARHAF-pseudo-annotated"
SPLITS = ("train", "dev")

# ── Dataset category → unpii group ───────────────────────────────────────────

LABEL_MAP: dict[str, str] = {
    "LAST_NAME": "PERSON",
    "FIRST_NAME": "PERSON",
    "IDENTIFYING_DATE": "DATE",
    "PATIENT_BIRTHDATE": "BIRTH_DATE",
    "CITY": "LOCATION",
    "COUNTRY": "LOCATION",
    "ADDRESS": "LOCATION",
    "PHONE_NUMBER": "PHONE",
    "URL": "URL",
}


def convert(split: str) -> list[dict]:
    """One ``{"text", "spans"}`` document per report of the split."""
    from datasets import load_dataset

    docs = {
        row["report"]: {"text": row["full_text"], "spans": []}
        for row in load_dataset(DATASET, "document_metadata", split=split)
    }
    for row in load_dataset(DATASET, "spans", split=split):
        report, begin, end = row["report"], row["begin"], row["end"]
        doc = docs[report]
        if doc["text"][begin:end] != row["span_text"]:
            raise SystemExit(
                f"{report}: span {row['span_id']} [{begin}:{end}] is "
                f"{doc['text'][begin:end]!r} in the text, expected {row['span_text']!r}"
            )
        category = row["attribute_Categorie"]
        doc["spans"].append({"start": begin, "end": end, "label": LABEL_MAP.get(category, category)})
    for doc in docs.values():
        doc["spans"] = merge_adjacent(doc["text"], doc["spans"])
    return list(docs.values())


def merge_adjacent(text: str, spans: list[dict]) -> list[dict]:
    """Join spans of the same label separated only by whitespace.

    The dataset annotates first and last names apart; unpii detects
    "Aelia Scala" as one PERSON, which would count as one hit and one miss.
    """
    merged: list[dict] = []
    for span in sorted(spans, key=lambda s: (s["start"], s["end"])):
        last = merged[-1] if merged else None
        if (
            last and last["label"] == span["label"] and span["start"] >= last["end"]
            and not text[last["end"]:span["start"]].strip()
        ):
            last["end"] = span["end"]
        else:
            merged.append(span)
    return merged


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("-o", "--output", required=True, help="JSONL file to write")
    parser.add_argument(
        "--split", choices=(*SPLITS, "all"), default="all",
        help="dataset split to convert (default: all)",
    )
    parser.add_argument("--limit", type=int, default=None, help="max documents to write")
    args = parser.parse_args()

    docs = [doc for split in (SPLITS if args.split == "all" else (args.split,)) for doc in convert(split)]
    if args.limit is not None:
        docs = docs[: args.limit]

    with open(args.output, "w", encoding="utf-8") as f:
        for doc in docs:
            f.write(json.dumps(doc, ensure_ascii=False) + "\n")
    print(f"{len(docs)} documents written to {args.output}")


if __name__ == "__main__":
    main()

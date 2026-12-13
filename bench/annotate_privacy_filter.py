"""Annotate a folder of .txt files with openai/privacy-filter, as JSONL for ``unpii bench``.

    uv run --with 'transformers>=5.6' --with torch python bench/annotate_privacy_filter.py notes/ -o silver.jsonl
    uv run unpii bench silver.jsonl

The model runs locally: no text leaves the machine. The output holds the raw
texts, do not commit it.

This is a silver reference, not a ground truth: the model is primarily
English, and its mistakes on French medical text show up as unpii fp/fn.
- ``private_date`` does not tell birth dates apart: a BIRTH_DATE found by
  unpii counts as a miss on DATE and a false positive on BIRTH_DATE (the
  ``masked`` column stays right).
- The model has no ZIP_CODE, SSN, IBAN or NUMBER: unpii detections of those
  groups count as false positives.
- ``account_number`` and ``secret`` keep their name: ``unpii bench`` reports
  whether they end up masked, without scoring them.
Adjacent spans of the same label (first name + last name) are merged.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

MODEL = "openai/privacy-filter"

LABEL_MAP: dict[str, str] = {
    "private_person": "PERSON",
    "private_address": "LOCATION",
    "private_email": "EMAIL",
    "private_phone": "PHONE",
    "private_url": "URL",
    "private_date": "DATE",
}


def decode(text: str, offsets: list[tuple[int, int]], tags: list[str]) -> list[dict]:
    """Turn per-token BIOES tags into character spans.

    Consecutive tokens of one category form a span, cut on ``B-``/``S-`` and
    after ``E-``/``S-``. Token offsets include the leading space of a word, so
    each span is trimmed of surrounding whitespace.
    """
    raw: list[list] = []  # [start, end, category]
    open_span = False
    for (start, end), tag in zip(offsets, tags):
        if tag == "O" or start == end:  # background or special token
            open_span = False
            continue
        prefix, _, category = tag.partition("-")
        if open_span and prefix in ("I", "E") and raw[-1][2] == category:
            raw[-1][1] = end
        else:
            raw.append([start, end, category])
        open_span = prefix in ("B", "I")

    spans = []
    for start, end, category in raw:
        chunk = text[start:end]
        start += len(chunk) - len(chunk.lstrip())
        end -= len(chunk) - len(chunk.rstrip())
        if start < end:
            spans.append({"start": start, "end": end, "label": LABEL_MAP.get(category, category.upper())})
    return merge_adjacent(text, spans)


def viterbi(logits, id2label: dict[int, str]) -> list[str]:
    """Best tag sequence that is valid BIOES, from ``[tokens, classes]`` logits.

    A per-token argmax can switch category mid-entity ("02 98 11" as an
    account number, "22 33" as a phone). Here ``B-x``/``I-x`` can only be
    followed by ``I-x``/``E-x``, and a sequence cannot end inside an entity.
    """
    return viterbi_batch(logits[None], [logits.shape[0]], id2label)[0]


def viterbi_batch(logits, lengths: list[int], id2label: dict[int, str]) -> list[list[str]]:
    """``viterbi`` on ``[documents, tokens, classes]`` logits padded on the right.

    ``lengths`` gives the tokens of each document. One step per token position
    for the whole batch, instead of one per token of every document.
    """
    import torch

    labels = [id2label[i] for i in range(len(id2label))]
    inside = [tag[0] in "BI" for tag in labels]  # an entity is open after this tag
    category = [tag.partition("-")[2] for tag in labels]
    banned = float("-inf")
    trans = torch.full((len(labels), len(labels)), banned)
    for i in range(len(labels)):
        for j, tag in enumerate(labels):
            if inside[i]:
                ok = tag[0] in "IE" and category[i] == category[j]
            else:
                ok = tag[0] in "OBS"
            if ok:
                trans[i, j] = 0.0
    trans = trans.to(logits.device)
    start = torch.tensor([0.0 if tag[0] in "OBS" else banned for tag in labels], device=logits.device)
    stop = torch.tensor([banned if open_ else 0.0 for open_ in inside], device=logits.device)

    emit = logits.float().log_softmax(-1)
    last = torch.tensor(lengths, device=logits.device) - 1  # position of the last token of each document
    score = start + emit[:, 0]
    back = []
    for t in range(1, emit.shape[1]):
        best, arg = (score[:, :, None] + trans).max(1)
        score = torch.where((t <= last)[:, None], best + emit[:, t], score)  # a finished document keeps its score
        back.append(arg)
    current = (score + stop).argmax(-1)
    rows = torch.arange(emit.shape[0], device=logits.device)
    path = torch.zeros(emit.shape[:2], dtype=torch.long, device=logits.device)
    for t in range(emit.shape[1] - 1, -1, -1):
        path[:, t] = current
        if t:
            current = torch.where(t <= last, back[t - 1][rows, current], current)
    return [[labels[i] for i in row[:n]] for row, n in zip(path.tolist(), lengths)]


def merge_adjacent(text: str, spans: list[dict]) -> list[dict]:
    """Join spans of the same label separated only by whitespace."""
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


def find_files(source: Path) -> list[Path]:
    if source.is_file():
        return [source]
    if not source.is_dir():
        raise SystemExit(f"{source}: no such file or directory")
    return sorted(source.rglob("*.txt"))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("input", type=Path, help="folder of .txt files (searched recursively) or one .txt file")
    parser.add_argument("-o", "--output", required=True, help="JSONL file to write")
    parser.add_argument("--limit", type=int, default=None, help="max documents to write")
    parser.add_argument("--device", default=None, help="torch device (default: cuda if available, else cpu)")
    parser.add_argument("--model", default=MODEL, help=f"model name or local path (default: {MODEL})")
    parser.add_argument("--encoding", default="utf-8", help="encoding of the .txt files (default: utf-8)")
    args = parser.parse_args()

    files = find_files(args.input)[: args.limit]
    if not files:
        raise SystemExit(f"{args.input}: no .txt file found")
    root = args.input if args.input.is_dir() else args.input.parent

    import torch
    from transformers import AutoModelForTokenClassification, AutoTokenizer

    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForTokenClassification.from_pretrained(args.model).to(device).eval()
    id2label = model.config.id2label

    n_spans = 0
    with open(args.output, "w", encoding="utf-8") as f:
        for i, path in enumerate(files, 1):
            text = path.read_text(encoding=args.encoding)
            spans: list[dict] = []
            if text.strip():
                enc = tokenizer(text, return_offsets_mapping=True, return_tensors="pt")
                offsets = [(start, end) for start, end in enc.pop("offset_mapping")[0].tolist()]
                with torch.no_grad():
                    logits = model(**enc.to(device)).logits[0]
                spans = decode(text, offsets, viterbi(logits, id2label))
            n_spans += len(spans)
            doc = {"file": str(path.relative_to(root)), "text": text, "spans": spans}
            f.write(json.dumps(doc, ensure_ascii=False) + "\n")
            print(f"\r{i}/{len(files)}", end="", flush=True)
    print(f"\r{len(files)} documents, {n_spans} spans written to {args.output}")


if __name__ == "__main__":
    main()

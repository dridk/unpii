"""Score openai/privacy-filter against an annotated JSONL file, with the metrics of ``unpii bench``.

    uv run --with 'transformers>=5.6' --with torch python bench/bench_openai.py data.jsonl
    uv run --with 'transformers>=5.6' --with torch python bench/bench_openai.py data.jsonl --csv
    uv run unpii bench data.jsonl          # same table, for unpii

Same input, same scoring code (``unpii.bench.score``) and same output as
``unpii bench``: only the detector changes. Needs ``transformers>=5.6`` and
``torch``, which are not dependencies of unpii. The model runs locally: no
text leaves the machine.

The detector is the one of ``bench/annotate_privacy_filter.py`` (constrained
BIOES decoding, same label mapping, adjacent spans of one label merged). Do
not score it on a file written by that script: it would be its own reference.

The scored labels are the unpii groups of ``--lang``, so that both tables
cover the same labels:
- The model has no ZIP_CODE, SSN, IBAN or NUMBER: annotated spans of those
  labels count as misses.
- ``private_date`` does not tell birth dates apart: an annotated BIRTH_DATE
  counts as a miss on BIRTH_DATE and a false positive on DATE (the ``masked``
  column stays right).
- ``account_number`` and ``secret`` keep their name and are not scored, but
  they count in the ``masked`` column.
"""

from __future__ import annotations

import argparse
import json

from annotate_privacy_filter import MODEL, decode, viterbi


def load_model(model_name: str, device: str | None):
    """Load the model and return ``detect(text) -> [(start, end, label)]`` and
    ``detect_batch(texts, batch_size) -> [[(start, end, label)]]``."""
    import torch
    from transformers import AutoModelForTokenClassification, AutoTokenizer

    from annotate_privacy_filter import viterbi_batch

    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForTokenClassification.from_pretrained(model_name).to(device).eval()
    id2label = model.config.id2label

    def detect(text: str) -> list[tuple[int, int, str]]:
        if not text.strip():
            return []
        enc = tokenizer(text, return_offsets_mapping=True, return_tensors="pt")
        offsets = [(start, end) for start, end in enc.pop("offset_mapping")[0].tolist()]
        with torch.no_grad():
            logits = model(**enc.to(device)).logits[0]
        return [(s["start"], s["end"], s["label"]) for s in decode(text, offsets, viterbi(logits, id2label))]

    def detect_batch(texts: list[str], batch_size: int) -> list[list[tuple[int, int, str]]]:
        """The same detections, the model and the decoding run on ``batch_size`` documents at a time."""
        out: list[list[tuple[int, int, str]]] = [[] for _ in texts]
        # Documents of close lengths together: less padding.
        filled = sorted((i for i, text in enumerate(texts) if text.strip()), key=lambda i: len(texts[i]))
        for n in range(0, len(filled), batch_size):
            ids = filled[n:n + batch_size]
            chunk = [texts[i] for i in ids]
            enc = tokenizer(chunk, return_offsets_mapping=True, return_tensors="pt", padding=True,
                            padding_side="right")
            offsets = enc.pop("offset_mapping").tolist()
            lengths = enc["attention_mask"].sum(-1).tolist()
            with torch.no_grad():
                logits = model(**enc.to(device)).logits
            for i, text, offs, tags in zip(ids, chunk, offsets, viterbi_batch(logits, lengths, id2label)):
                spans = decode(text, [(start, end) for start, end in offs[:len(tags)]], tags)
                out[i] = [(s["start"], s["end"], s["label"]) for s in spans]
        return out

    return detect, detect_batch


def load(model_name: str, device: str | None):
    """Load the model and return a ``detect(text) -> [(start, end, label)]`` function."""
    return load_model(model_name, device)[0]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("file", metavar="FILE", help="annotated JSONL file, as for unpii bench")
    output = parser.add_mutually_exclusive_group()
    output.add_argument("--json", action="store_true", help="print the rows as JSON instead of a table")
    output.add_argument("--csv", action="store_true", help="print the rows as CSV instead of a table")
    parser.add_argument("--lang", default="fr", help="language whose unpii groups are scored (default: fr)")
    parser.add_argument("--device", default=None, help="torch device (default: cuda if available, else cpu)")
    parser.add_argument("--model", default=MODEL, help=f"model name or local path (default: {MODEL})")
    args = parser.parse_args()

    import unpii
    from unpii.bench import format_csv, format_table, score

    try:
        known = unpii.groups(args.lang)
    except ValueError as e:
        raise SystemExit(str(e)) from e

    detect = load(args.model, args.device)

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

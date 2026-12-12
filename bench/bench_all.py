"""Compare unpii with the other tools on an annotated JSONL file: detection and speed.

    uv run python bench/bench_all.py data.jsonl
    uv run python bench/bench_all.py data.jsonl --tools unpii-standard,presidio --repeat 3
    uv run python bench/bench_all.py data.jsonl --detail          # plus one table per tool
    uv run python bench/bench_all.py data.jsonl --csv > all.csv

One row per configuration (``CONFIGS``):
- ``unpii-standard``, ``unpii-paranoid``: unpii in both modes.
- ``presidio``: Microsoft Presidio with the French spaCy model (``bench_presidio.py``).
- ``eds-rules``, ``eds-hybrid``: eds-pseudo, rules alone and model plus rules
  (``bench_eds_pseudo.py``).
- ``openmed-large``: OpenMed with its large French model (``bench_openmed.py``).
- ``openai``: openai/privacy-filter (``bench_openai.py``).

Detection is the ``TOTAL`` row of ``unpii bench`` (same scoring code,
``unpii.bench.score``, same label mappings as the script of each tool).

Speed is in documents per second, over the whole file, measured ``--repeat``
times after a warm-up pass: median and quartiles. Two measures:
- ``seq``: one document at a time, in one process.
- ``par``: the batch API that the tool ships (see ``par`` below the table):
  ``mask_batch`` for unpii, ``n_process`` for Presidio, the multiprocessing
  backend of edsnlp, ``BatchProcessor`` for OpenMed. edsnlp is sized as its
  documentation asks (https://aphp.github.io/eds-pseudo/main/inference/):
  batches of ``EDS_BATCH_SIZE``, ``EDS_CPU_WORKERS_PER_GPU`` CPU workers
  beside the GPU worker, and never more processes than cores minus one;
  ``--workers`` and ``--batch-size`` override it. The start of the worker
  processes is part of every pass, as it is in real use. A tool without a
  batch API (openai/privacy-filter with its constrained decoding) has no
  ``par`` measure: none is written here for it.
Model loading is timed apart (``load s``). Models run on the GPU when there is
one (``device`` column), ``--device cpu`` forces the CPU.

Each configuration runs in its own ``uv run --with ...`` process: the tools
are not dependencies of unpii, and their own dependencies do not all fit in
one environment. A tool that fails is reported as ``failed``, the others go on.
With ``--installed`` the configurations run with the current Python instead,
for a machine where ``bench/requirements.txt`` is installed (no uv needed).
Everything runs locally.
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import os
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path

SPACY_FR = ("fr_core_news_lg @ https://github.com/explosion/spacy-models/releases/download/"
            "fr_core_news_lg-3.8.0/fr_core_news_lg-3.8.0-py3-none-any.whl")
OPENMED_MODEL = "OpenMed/OpenMed-PII-French-SuperClinical-Large-434M-v1"
OPENMED_THRESHOLD = 0.5
BATCH_SIZE = 16
# edsnlp, from the example of its inference page (a GPU of 24 GB or less: 1-2 CPU workers, batches < 32).
EDS_BATCH_SIZE = 32
EDS_CPU_WORKERS_PER_GPU = 4

# name → packages added with ``uv run --with``.
CONFIGS: dict[str, list[str]] = {
    "unpii-standard": [],
    "unpii-paranoid": [],
    "presidio": ["presidio-analyzer", SPACY_FR],
    "eds-rules": ["edsnlp", "eds-pseudo", "torch"],
    "eds-hybrid": ["edsnlp", "eds-pseudo", "torch"],
    "openmed-large": ["openmed[hf]"],
    "openai": ["transformers>=5.6", "torch"],
}

FIELDS = ("tool", "device", "docs", "precision", "recall", "f1", "masked", "load_s",
          "seq_median", "seq_q1", "seq_q3", "par_median", "par_q1", "par_q3", "speedup", "error")


# ── Tools ────────────────────────────────────────────────────────────────────
# A builder returns a dict:
#   detect(text) -> [(start, end, label)]     one document, scored and timed as ``seq``
#   seq(text)                                 optional: timed as ``seq`` instead of detect
#   par(texts) -> [[(start, end, label)]]     optional: the batch API (None when it returns no spans)
#   par_how                                   what ``par`` is, printed below the table
#   device                                    "cpu" or "cuda"

def build_unpii(mode: str, args) -> dict:
    import unpii

    lang = args.lang

    def detect(text):
        return [(s.start, s.end, s.category) for s in unpii.find_spans(text, mode=mode, lang=lang)]

    def par(texts):
        unpii.mask_batch(texts, mode=mode, lang=lang)

    return {
        "detect": detect,
        "seq": lambda text: unpii.mask(text, mode=mode, lang=lang),
        "par": par,
        "par_how": f"mask_batch, {args.workers} rayon threads (seq: mask)",
        "device": "cpu",
    }


def build_presidio(args) -> dict:
    from presidio_analyzer import BatchAnalyzerEngine

    from bench_presidio import SPACY_MODELS, build_analyzer, to_spans

    lang = args.lang.lower()
    analyzer = build_analyzer(lang, SPACY_MODELS[lang])
    batch = BatchAnalyzerEngine(analyzer)

    def spans(text, results):
        return to_spans(text, [(r.start, r.end, r.entity_type, r.score) for r in results])

    def detect(text):
        return spans(text, analyzer.analyze(text, language=lang, score_threshold=0.0))

    def par(texts):
        results = batch.analyze_iterator(texts, language=lang, batch_size=args.batch_size,
                                         n_process=args.workers, score_threshold=0.0)
        return [spans(text, r) for text, r in zip(texts, results)]

    return {
        "detect": detect,
        "par": par,
        "par_how": f"BatchAnalyzerEngine, n_process={args.workers}, batch_size={args.batch_size}",
        "device": "cpu",
    }


def eds_ents(doc) -> list[tuple[int, int, str]]:
    """Entities of a Doc as plain tuples. Runs in the workers of the par measure:
    sending the Doc itself back to the parent costs more than the detection."""
    return [(e.start_char, e.end_char, e.label_) for e in doc.ents]


def build_eds(engine: str, args) -> dict:
    import torch

    from bench_eds_pseudo import MODEL, load, to_spans

    nlp = load(engine, MODEL)
    cuda = engine != "rules" and args.device != "cpu" and torch.cuda.is_available()
    if engine != "rules":
        nlp.to("cuda" if cuda else "cpu")

    def detect(text):
        return to_spans(text, eds_ents(nlp(text)))

    # Sized as the edsnlp documentation asks: the CPU workers and the GPU worker stay under the
    # number of cores, and a GPU is fed by a few CPU workers only. An explicit option wins.
    cores = os.cpu_count() or 1
    batch_size = EDS_BATCH_SIZE if args.auto_batch_size else args.batch_size
    workers = args.workers
    if args.auto_workers:
        workers = max(1, min(EDS_CPU_WORKERS_PER_GPU, cores - 2) if cuda else cores - 1)
    processing = {"backend": "multiprocessing", "num_cpu_workers": workers, "batch_size": batch_size,
                  "deterministic": True}  # keeps the order of the documents
    how = f"multiprocessing backend, {workers} CPU workers"
    if cuda:
        # CUDA is already initialized in this process: the workers cannot be forked.
        processing.update(num_gpu_workers=1, process_start_method="spawn")
        how += " + 1 GPU worker"

    def par(texts):
        ents = nlp.pipe(texts).map(eds_ents).set_processing(**processing)
        return [to_spans(text, found) for text, found in zip(texts, ents)]

    return {"detect": detect, "par": par, "par_how": f"{how}, batch_size={batch_size}",
            "device": "cuda" if cuda else "cpu"}


def build_openmed(args) -> dict:
    import torch
    from openmed import BatchProcessor, ModelLoader, OpenMedConfig

    from bench_openmed import load, to_spans

    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    refused: list[str] = []
    config = OpenMedConfig(device=device)
    loader = ModelLoader(config)  # one copy of the model for both measures
    detect = load(args.lang, OPENMED_MODEL, OPENMED_THRESHOLD, device, refused, loader)
    processor = BatchProcessor(
        model_name=OPENMED_MODEL, operation="extract_pii", batch_size=args.batch_size,
        config=config, loader=loader, confidence_threshold=OPENMED_THRESHOLD,
        continue_on_error=True, lang=args.lang, use_smart_merging=True,
    )

    def par(texts):
        filled = [i for i, text in enumerate(texts) if text.strip()]  # extract_pii rejects an empty text
        out = [[] for _ in texts]
        items = processor.process_texts([texts[i] for i in filled]).items
        for i, item in zip(filled, items):
            if item.error or item.result is None:  # refused text: no detection, as in seq
                continue
            ents = [(e.start, e.end, e.label) for e in item.result.entities
                    if e.start is not None and e.end is not None]
            out[i] = to_spans(texts[i], ents)
        return out

    return {"detect": detect, "par": par, "refused": refused,
            "par_how": f"BatchProcessor(extract_pii), batch_size={args.batch_size}", "device": device}


def build_openai(args) -> dict:
    from annotate_privacy_filter import MODEL
    from bench_openai import load

    import torch

    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    return {"detect": load(MODEL, device), "device": device}  # no batch API: its decoding is per document


BUILDERS = {
    "unpii-standard": lambda args: build_unpii("standard", args),
    "unpii-paranoid": lambda args: build_unpii("paranoid", args),
    "presidio": build_presidio,
    "eds-rules": lambda args: build_eds("rules", args),
    "eds-hybrid": lambda args: build_eds("hybrid", args),
    "openmed-large": build_openmed,
    "openai": build_openai,
}


# ── Worker: one configuration, in its own environment ────────────────────────

def timed(fn, repeat: int, n_docs: int) -> list[float]:
    """Documents per second of ``repeat`` calls of ``fn``."""
    rates = []
    for _ in range(repeat):
        start = time.perf_counter()
        fn()
        rates.append(n_docs / (time.perf_counter() - start))
    return rates


def run_worker(args) -> None:
    import unpii
    from unpii.bench import _documents, score

    docs = [{"text": text, "spans": [{"start": s, "end": e, "label": label} for s, e, label in gold]}
            for text, gold in _documents(args.file)][: args.limit]
    texts = [doc["text"] for doc in docs]
    if not texts:
        raise SystemExit(f"{args.file}: no document")

    start = time.perf_counter()
    tool = BUILDERS[args.worker](args)
    load_s = time.perf_counter() - start

    detect = tool["detect"]
    preds = [detect(text) for text in texts]  # warm-up, and the detections that are scored
    found = iter(preds)
    rows = score(docs, lambda text: next(found), unpii.groups(args.lang))

    seq = tool.get("seq", detect)
    refused = len(tool.get("refused", ()))  # counted on the scored pass only
    result = {
        "refused": refused, "tool": args.worker, "device": tool["device"], "docs": len(texts), "rows": rows, "load_s": load_s,
        "seq": timed(lambda: [seq(text) for text in texts], args.repeat, len(texts)),
        "par": None, "par_how": tool.get("par_how"), "par_differs": None, "par_error": None,
    }

    par = tool.get("par")
    if par:
        try:
            batch = par(texts)  # warm-up
            if batch is not None:
                result["par_differs"] = sum(a != b for a, b in zip(preds, batch))
            result["par"] = timed(lambda: par(texts), args.repeat, len(texts))
        except Exception as e:  # the seq measure is kept
            result["par_error"] = f"{type(e).__name__}: {e}"

    Path(args.result).write_text(json.dumps(result), encoding="utf-8")


# ── Orchestrator ─────────────────────────────────────────────────────────────

def summary(rates: list[float] | None) -> tuple[float, float, float] | None:
    """``(median, first quartile, third quartile)`` of the measures."""
    if not rates:
        return None
    if len(rates) == 1:
        return rates[0], rates[0], rates[0]
    q1, median, q3 = statistics.quantiles(rates, n=4, method="inclusive")
    return median, q1, q3


def launch(name: str, args) -> dict:
    """Run one configuration in its own process and return its result.

    The process is ``uv run --with`` the packages of the configuration, or the
    current Python with ``--installed``.
    """
    root = Path(__file__).resolve().parent.parent
    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp) / "result.json"
        if args.installed:
            cmd = [sys.executable]
        else:
            cmd = ["uv", "run"]
            for package in CONFIGS[name]:
                cmd += ["--with", package]
            cmd += ["python"]
        cmd += [str(Path(__file__).resolve()), str(Path(args.file).resolve()),
                "--worker", name, "--result", str(out), "--repeat", str(args.repeat),
                "--lang", args.lang]
        if not args.auto_workers:
            cmd += ["--workers", str(args.workers)]
        if not args.auto_batch_size:
            cmd += ["--batch-size", str(args.batch_size)]
        if args.device:
            cmd += ["--device", args.device]
        if args.limit is not None:
            cmd += ["--limit", str(args.limit)]
        # rayon (unpii) and the BLAS/tokenizer pools follow --workers.
        env = {**os.environ, "RAYON_NUM_THREADS": str(args.workers), "TOKENIZERS_PARALLELISM": "false"}
        try:
            proc = subprocess.run(cmd, cwd=root, env=env, capture_output=True, text=True)
        except FileNotFoundError:
            raise SystemExit("uv is not installed: https://docs.astral.sh/uv/") from None
        if proc.returncode != 0 or not out.exists():
            lines = [line for line in proc.stderr.strip().splitlines() if line.strip()]
            return {"tool": name, "error": lines[-1] if lines else f"exit code {proc.returncode}"}
        return json.loads(out.read_text(encoding="utf-8"))


def flatten(result: dict) -> dict:
    """One flat row of ``FIELDS`` per configuration."""
    row = dict.fromkeys(FIELDS)
    row["tool"] = result["tool"]
    if result.get("error"):
        row["error"] = result["error"]
        return row
    total = result["rows"][-1]
    row.update(device=result["device"], docs=result["docs"], load_s=result["load_s"],
               **{key: total[key] for key in ("precision", "recall", "f1", "masked")})
    for key in ("seq", "par"):
        stats = summary(result[key])
        if stats:
            row[f"{key}_median"], row[f"{key}_q1"], row[f"{key}_q3"] = stats
    if row["par_median"] is not None:
        row["speedup"] = row["par_median"] / row["seq_median"]
    row["error"] = result.get("par_error")
    return row


def _rate(value: float) -> str:
    return f"{value:,.0f}" if value >= 100 else f"{value:.1f}" if value >= 10 else f"{value:.2f}"


def _speed(row: dict, key: str) -> str:
    if row[f"{key}_median"] is None:
        return "-"
    return f"{_rate(row[f'{key}_median'])} [{_rate(row[f'{key}_q1'])}–{_rate(row[f'{key}_q3'])}]"


def format_comparison(rows: list[dict]) -> str:
    """Render the flat rows as an aligned text table."""
    def pct(value):
        return "-" if value is None else f"{value:.1%}"

    header = ["tool", "device", "precision", "recall", "f1", "masked", "load s",
              "seq docs/s [Q1–Q3]", "par docs/s [Q1–Q3]", "speedup"]
    table = [header]
    for row in rows:
        if row["device"] is None:
            table.append([row["tool"], "failed"] + ["-"] * 8)
            continue
        table.append([
            row["tool"], row["device"], pct(row["precision"]), pct(row["recall"]), pct(row["f1"]),
            pct(row["masked"]), f"{row['load_s']:.1f}", _speed(row, "seq"), _speed(row, "par"),
            "-" if row["speedup"] is None else f"x{row['speedup']:.1f}",
        ])
    widths = [max(len(line[i]) for line in table) for i in range(len(header))]
    lines = []
    for n, line in enumerate(table):
        cells = [line[0].ljust(widths[0]), line[1].ljust(widths[1])]
        cells += [cell.rjust(width) for cell, width in zip(line[2:], widths[2:])]
        lines.append("  ".join(cells).rstrip())
        if n == 0:
            lines.append("  ".join("-" * width for width in widths))
    return "\n".join(lines) + "\n"


def format_notes(results: list[dict]) -> str:
    """What ``par`` is for each tool, and what went wrong."""
    width = max(len(r["tool"]) for r in results)
    lines = []
    for r in results:
        if r.get("error"):
            note = f"failed: {r['error']}"
        elif r.get("par_error"):
            note = f"{r['par_how']}: failed, {r['par_error']}"
        else:
            note = r.get("par_how") or "no batch API"
            if r.get("refused"):
                note += f" ({r['refused']} documents refused by the tool: no detection)"
            if r.get("par_differs"):
                note += f" ({r['par_differs']} documents with other spans than seq)"
        lines.append(f"  {r['tool']:<{width}}  {note}")
    return "par:\n" + "\n".join(lines) + "\n"


def format_comparison_csv(rows: list[dict]) -> str:
    out = io.StringIO()
    writer = csv.DictWriter(out, fieldnames=FIELDS, lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return out.getvalue()


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("file", metavar="FILE", help="annotated JSONL file, as for unpii bench")
    parser.add_argument("--tools", default=None,
                        help=f"comma-separated configurations (default: all): {', '.join(CONFIGS)}")
    parser.add_argument("--repeat", type=int, default=5, help="timed passes over the file (default: 5)")
    parser.add_argument("--workers", type=int, default=None,
                        help="threads or processes of the par measure (default: all cores; "
                             f"edsnlp: all but one, {EDS_CPU_WORKERS_PER_GPU} beside a GPU)")
    parser.add_argument("--batch-size", type=int, default=None,
                        help=f"documents per batch of the par measure (default: {BATCH_SIZE}; edsnlp: {EDS_BATCH_SIZE})")
    parser.add_argument("--device", default=None, help="torch device of the models (default: cuda if available, else cpu)")
    parser.add_argument("--lang", default="fr", help="language (default: fr)")
    parser.add_argument("--limit", type=int, default=None, help="only the first N documents")
    parser.add_argument("--detail", action="store_true", help="also print the table per label of each tool")
    parser.add_argument("--installed", action="store_true",
                        help="run the tools with the current Python, where bench/requirements.txt "
                             "is installed, instead of one uv environment per tool")
    output = parser.add_mutually_exclusive_group()
    output.add_argument("--json", action="store_true", help="print the full results as JSON instead of a table")
    output.add_argument("--csv", action="store_true", help="print the comparison as CSV instead of a table")
    parser.add_argument("--worker", choices=list(CONFIGS), help=argparse.SUPPRESS)
    parser.add_argument("--result", help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    if args.repeat < 1 or (args.workers or 1) < 1 or (args.batch_size or 1) < 1:
        parser.error("--repeat, --workers and --batch-size must be at least 1")
    # The builders of edsnlp size themselves when the option is not given.
    args.auto_workers, args.auto_batch_size = args.workers is None, args.batch_size is None
    args.workers = args.workers or os.cpu_count() or 1
    args.batch_size = args.batch_size or BATCH_SIZE

    if args.worker:
        run_worker(args)
        return

    names = list(CONFIGS) if args.tools is None else [name.strip() for name in args.tools.split(",") if name.strip()]
    unknown = [name for name in names if name not in CONFIGS]
    if unknown or not names:
        parser.error(f"unknown tool {', '.join(unknown) or '(none)'}: choose from {', '.join(CONFIGS)}")
    if not Path(args.file).is_file():
        raise SystemExit(f"{args.file}: no such file")

    results = []
    for n, name in enumerate(names, 1):
        print(f"[{n}/{len(names)}] {name}...", end="", file=sys.stderr, flush=True)
        start = time.perf_counter()
        result = launch(name, args)
        print(f" {'failed' if result.get('error') else 'done'} in {time.perf_counter() - start:.0f} s", file=sys.stderr)
        results.append(result)

    rows = [flatten(result) for result in results]
    if args.json:
        print(json.dumps(results, indent=2))
        return
    if args.csv:
        print(format_comparison_csv(rows), end="")
        return

    from unpii.bench import format_table

    docs = next((r["docs"] for r in results if not r.get("error")), "?")
    print(f"\n{args.file}: {docs} documents, {args.repeat} timed passes, "
          f"{args.workers} workers, batches of {args.batch_size} (edsnlp: see par below)\n")
    print(format_comparison(rows))
    print(format_notes(results), end="")
    if args.detail:
        for result in results:
            if not result.get("error"):
                print(f"\n{result['tool']}\n{format_table(result['rows'])}", end="")


if __name__ == "__main__":
    main()

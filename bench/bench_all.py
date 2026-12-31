"""Compare unpii with the other tools on an annotated JSONL file: detection and speed.

    uv run python bench/bench_all.py data.jsonl
    uv run python bench/bench_all.py data.jsonl --tools unpii-standard,presidio --repeat 3
    uv run python bench/bench_all.py data.jsonl --detail          # plus one table per tool
    uv run python bench/bench_all.py data.jsonl --csv > all.csv
    uv run python bench/bench_all.py data.jsonl -o report.json   # everything, in one file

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
times after a warm-up pass: median and quartiles. Each tool is timed once, the
fastest way it offers: with the batch API that it ships (``batch`` column:
``yes``, detailed below the table): ``mask_batch`` for unpii, ``n_process``
for Presidio, the multiprocessing backend of edsnlp, ``BatchProcessor`` for
OpenMed; openai/privacy-filter ships none, its model and its constrained
decoding are run on batches of documents (``bench_openai.py``). A tool whose
batch run fails is timed one document at a time (``batch``: ``no``).

Every tool is given its best settings, found the same way for all:
- batch size: each of ``BATCH_SIZES`` is timed on the first ``SWEEP_DOCS``
  documents and the fastest is kept (a size that fails, out of GPU memory for
  instance, ends the search); ``--batch-size`` sets it for every tool instead.
- workers: all the cores (``--workers``). edsnlp is sized as its documentation
  asks (https://aphp.github.io/eds-pseudo/main/inference/): never more
  processes than cores minus one, and beside a GPU the CPU workers and the
  largest batch that its table gives for the memory of that GPU
  (``eds_gpu_sizing``).
- the start of the worker processes (Presidio, edsnlp start them at every
  call) is measured apart on one document (``start s``) and taken out of every
  pass: it does not grow with the number of documents. That measure is rough,
  so a pass of such a tool lasts at least ``MIN_STARTS`` times the start: the
  documents are repeated as many times as it takes (``copies`` in the report,
  given below the table), for the timed passes and for the batch sizes alike.
- models run on the GPU when there is one, and nothing is set in the
  environment of a tool that would slow it down (``TOKENIZERS_PARALLELISM`` is
  turned off only for edsnlp, whose workers are other processes).

Model loading is timed apart (``load s``). Models run on the GPU when there is
one (``device`` column), ``--device cpu`` forces the CPU.

Each configuration runs in its own ``uv run --with ...`` process: the tools
are not dependencies of unpii, and their own dependencies do not all fit in
one environment. A tool that fails is reported as ``failed``, the others go on.
With ``--timeout SECONDS`` a tool that runs longer is stopped, with its worker
processes, and reported as ``failed`` with the step it was in: without it a
tool that hangs is waited for, for ever (spaCy never notices that one of its
``n_process`` workers was killed, by the kernel out of memory for instance).
Presidio gets one process per ``PRESIDIO_GB_PER_PROCESS`` GB of available
memory, at most ``--workers``; an explicit ``--workers`` is taken as given.

Progress goes to stderr as it happens: the command of each tool, the loading
of its model, the scored pass every ``LOG_EVERY_S`` seconds, each timed pass.
``-o`` keeps those lines (``log``).
With ``--installed`` the configurations run with the current Python instead,
for a machine where ``bench/requirements.txt`` is installed (no uv needed).
Everything runs locally.

``-o FILE`` writes a JSON report beside what is printed: the full results of
every tool (rows per label, each timed pass, versions of its packages, model,
complete stderr when it failed), the machine (CPU, cores, RAM, GPU), the
options of the run, the version and commit of unpii, and the size of the
documents. The file is rewritten after each tool, so an interrupted run keeps
what was measured. It holds counts only, no text of the documents, except
what a failing tool may quote in its error message (``error``, ``batch_error``,
``stderr``): read those before the file leaves the machine.
Beside it, ``FILE`` with the suffix ``.docs.jsonl`` holds the counts of every
document (``unpii.bench.score(per_doc=...)``), one line per tool:
``{"tool", "columns", "docs": [{label: [counts]}]}``, the documents in the
order of the input. Counts only as well; they are what a confidence interval
by bootstrap over the documents, or a paired comparison of two tools, needs.
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import math
import os
import platform
import signal
import statistics
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

SPACY_FR = ("fr_core_news_lg @ https://github.com/explosion/spacy-models/releases/download/"
            "fr_core_news_lg-3.8.0/fr_core_news_lg-3.8.0-py3-none-any.whl")
OPENMED_MODEL = "OpenMed/OpenMed-PII-French-SuperClinical-Large-434M-v1"
OPENMED_THRESHOLD = 0.5
OPENMED_MAX_BATCH_SIZE = 100  # openmed refuses a larger one (validate_batch_size)
# Documents per batch: the fastest is kept, for each tool. Up to what a GPU of 141 GB (H200) can take;
# a smaller GPU ends the search at the first size that does not fit.
BATCH_SIZES = (8, 16, 32, 64, 128, 256, 512)
SWEEP_DOCS = 256  # documents on which each batch size is timed
START_REPEAT = 3  # measures of the start of the worker processes (median)
# A timed pass lasts at least that many times the start of the workers: the start is measured on
# one document, within a few seconds, and what is left of a shorter pass once it is taken out
# is mostly the error of that measure.
MIN_STARTS = 10
OPEN_FILES = 1_048_576  # limit of open files asked for a tool, when the system allows it
STDERR_KEPT = 20_000  # characters of the stderr of a failed tool kept in the report
# Presidio: memory of one spaCy process with fr_core_news_lg (measured: 1.7 GB), to size n_process.
PRESIDIO_GB_PER_PROCESS = 2
LOG_PREFIX = "[bench] "  # stderr lines of a worker that the orchestrator shows as they come
LOG_EVERY_S = 10  # seconds between two progress lines of a pass over the documents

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

FIELDS = ("tool", "device", "docs", "precision", "recall", "f1", "masked", "precision_any", "load_s", "start_s",
          "batch", "batch_size", "docs_s_median", "docs_s_q1", "docs_s_q3", "error")


# name → distributions whose version goes in the report (those installed).
PACKAGES: dict[str, list[str]] = {
    "unpii-standard": [],
    "unpii-paranoid": [],
    "presidio": ["presidio-analyzer", "spacy", "fr_core_news_lg", "en_core_web_lg"],
    "eds-rules": ["edsnlp", "eds-pseudo", "spacy", "torch"],
    "eds-hybrid": ["edsnlp", "eds-pseudo", "spacy", "transformers", "torch"],
    "openmed-large": ["openmed", "transformers", "torch"],
    "openai": ["transformers", "torch"],
}


# ── Tools ────────────────────────────────────────────────────────────────────
# A builder returns a dict:
#   detect(text) -> [(start, end, label)]     one document: scored, and timed when the batch run fails
#   batch(texts, batch_size) -> [[(start, end, label)]]   the batch run, timed (None when it returns no spans)
#   how                                       what ``batch`` is, printed below the table
#   batch_sizes                               the sizes to try, when ``batch`` has a batch size
#   starts_workers                            ``batch`` starts worker processes at every call
#   device                                    "cpu" or "cuda"

def build_unpii(mode: str, args) -> dict:
    import unpii

    lang = args.lang

    def detect(text):
        return [(s.start, s.end, s.category) for s in unpii.find_spans(text, mode=mode, lang=lang)]

    def batch(texts, batch_size):
        unpii.mask_batch(texts, mode=mode, lang=lang)

    return {
        "detect": detect,
        "batch": batch,
        "how": f"mask_batch, {args.workers} rayon threads",
        "device": "cpu",
    }


def build_presidio(args) -> dict:
    from presidio_analyzer import BatchAnalyzerEngine

    from bench_presidio import SPACY_MODELS, build_analyzer, to_spans

    lang = args.lang.lower()
    analyzer = build_analyzer(lang, SPACY_MODELS[lang])
    engine = BatchAnalyzerEngine(analyzer)
    # Every process holds its copy of the spaCy model: more processes than the memory can hold,
    # and the kernel kills one, which spaCy waits for, for ever.
    processes = args.workers
    available = available_gb()
    if args.auto_workers and available is not None:
        processes = max(1, min(processes, int(available // PRESIDIO_GB_PER_PROCESS)))
    log(f"n_process={processes} ({args.workers} workers asked, "
        f"{'?' if available is None else format(available, '.0f')} GB of memory available)")

    def spans(text, results):
        return to_spans(text, [(r.start, r.end, r.entity_type, r.score) for r in results])

    def detect(text):
        return spans(text, analyzer.analyze(text, language=lang, score_threshold=0.0))

    def batch(texts, batch_size):
        results = engine.analyze_iterator(texts, language=lang, batch_size=batch_size,
                                         n_process=processes, score_threshold=0.0)
        return [spans(text, r) for text, r in zip(texts, results)]

    return {
        "detect": detect,
        "batch": batch,
        "how": f"BatchAnalyzerEngine, n_process={processes}",
        "batch_sizes": BATCH_SIZES,
        "starts_workers": True,
        "device": "cpu",
        "model": SPACY_MODELS[lang],
    }


def eds_ents(doc) -> list[tuple[int, int, str]]:
    """Entities of a Doc as plain tuples. Runs in the workers of the batch measure:
    sending the Doc itself back to the parent costs more than the detection."""
    return [(e.start_char, e.end_char, e.label_) for e in doc.ents]


def eds_gpu_sizing(gpu_gb: float) -> tuple[int, int]:
    """``(CPU workers per GPU, largest batch size)`` for a GPU of ``gpu_gb`` GB: the table of the
    inference page of eds-pseudo (24 GB: 1-2 workers, batches < 32; 32 GB: 3-4, < 48; 80 GB: 6-8, < 128).
    Beyond its table (H200, 141 GB), the workers of the largest GPU it lists and one more batch size."""
    if gpu_gb <= 26:
        return 2, 32
    if gpu_gb <= 48:
        return 4, 32
    if gpu_gb <= 100:
        return 8, 128
    return 8, 256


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
    workers = args.workers
    sizes = BATCH_SIZES
    if cuda:
        per_gpu, largest = eds_gpu_sizing(torch.cuda.get_device_properties(0).total_memory / 2**30)
        sizes = tuple(size for size in BATCH_SIZES if size <= largest)
    if args.auto_workers:
        workers = max(1, min(per_gpu, cores - 2) if cuda else cores - 1)
    processing = {"backend": "multiprocessing", "num_cpu_workers": workers,
                  "deterministic": True}  # keeps the order of the documents
    how = f"multiprocessing backend, {workers} CPU workers"
    if cuda:
        # CUDA is already initialized in this process: the workers cannot be forked.
        processing.update(num_gpu_workers=1, process_start_method="spawn")
        how += " + 1 GPU worker"

    def batch(texts, batch_size):
        ents = nlp.pipe(texts).map(eds_ents).set_processing(**processing, batch_size=batch_size)
        return [to_spans(text, found) for text, found in zip(texts, ents)]

    return {"detect": detect, "batch": batch, "how": how, "batch_sizes": sizes, "starts_workers": True,
            "device": "cuda" if cuda else "cpu", "model": None if engine == "rules" else MODEL}


def build_openmed(args) -> dict:
    import torch
    from openmed import BatchProcessor, ModelLoader, OpenMedConfig

    from bench_openmed import load, to_spans

    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    refused: list[str] = []
    config = OpenMedConfig(device=device)
    loader = ModelLoader(config)  # one copy of the model for the scored pass and the batch
    detect = load(args.lang, OPENMED_MODEL, OPENMED_THRESHOLD, device, refused, loader)
    processors = {}  # batch size → BatchProcessor, on the one copy of the model

    def batch(texts, batch_size):
        if batch_size not in processors:
            processors[batch_size] = BatchProcessor(
                model_name=OPENMED_MODEL, operation="extract_pii", batch_size=batch_size,
                config=config, loader=loader, confidence_threshold=OPENMED_THRESHOLD,
                continue_on_error=True, lang=args.lang, use_smart_merging=True,
            )
        filled = [i for i, text in enumerate(texts) if text.strip()]  # extract_pii rejects an empty text
        out = [[] for _ in texts]
        items = processors[batch_size].process_texts([texts[i] for i in filled]).items
        failed = [item.error for item in items if item.error]
        if len(failed) > len(refused):  # more than the texts it refuses: the batch itself failed (GPU memory)
            raise RuntimeError(f"{len(failed)} documents failed: {str(failed[0])[:200]}")
        for i, item in zip(filled, items):
            if item.error or item.result is None:  # refused text: no detection, as in detect
                continue
            ents = [(e.start, e.end, e.label) for e in item.result.entities
                    if e.start is not None and e.end is not None]
            out[i] = to_spans(texts[i], ents)
        return out

    # BatchProcessor runs the documents one after the other (openmed 4.0): its batch size groups the
    # chunks of one document, and hardly changes the speed.
    sizes = tuple(size for size in BATCH_SIZES if size <= OPENMED_MAX_BATCH_SIZE)
    return {"detect": detect, "batch": batch, "refused": refused, "batch_sizes": sizes,
            "how": "BatchProcessor(extract_pii)", "device": device, "model": OPENMED_MODEL}


def build_openai(args) -> dict:
    from annotate_privacy_filter import MODEL
    from bench_openai import load_model

    import torch

    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    detect, detect_batch = load_model(MODEL, device)
    # No batch API of its own: the model and the constrained decoding on batches of documents.
    return {"detect": detect, "batch": detect_batch, "batch_sizes": BATCH_SIZES,
            "how": "model and decoding on batches of documents", "device": device, "model": MODEL}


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

def log(message: str) -> None:
    """Progress line of a worker, on stderr: the orchestrator shows it as it comes."""
    print(f"{LOG_PREFIX}{message}", file=sys.stderr, flush=True)


def available_gb() -> float | None:
    """Memory that new processes can use, in GB (Linux only)."""
    try:
        for line in Path("/proc/meminfo").read_text(encoding="utf-8").splitlines():
            if line.startswith("MemAvailable:"):
                return int(line.split()[1]) / 2**20
    except (OSError, ValueError, IndexError):
        pass
    return None


def logged_pass(detect, texts: list[str], what: str) -> list:
    """``detect`` on every text, with a progress line every ``LOG_EVERY_S`` seconds."""
    out = []
    start = last = time.perf_counter()
    for n, text in enumerate(texts, 1):
        out.append(detect(text))
        now = time.perf_counter()
        if now - last >= LOG_EVERY_S and n < len(texts):
            last = now
            log(f"{what}: {n}/{len(texts)} documents, {n / (now - start):.1f} docs/s")
    return out


def timed(fn, repeat: int, n_docs: int, what: str = "timed pass") -> list[float]:
    """Documents per second of ``repeat`` calls of ``fn``."""
    rates = []
    for n in range(1, repeat + 1):
        log(f"{what} {n}/{repeat}...")
        start = time.perf_counter()
        fn()
        elapsed = time.perf_counter() - start
        rates.append(n_docs / elapsed)
        log(f"{what} {n}/{repeat}: {elapsed:.1f} s, {rates[-1]:.1f} docs/s")
    return rates


def versions(packages: list[str]) -> dict[str, str]:
    """Version of each of ``packages`` that is installed."""
    from importlib import metadata

    found = {}
    for package in packages:
        try:
            found[package] = metadata.version(package)
        except metadata.PackageNotFoundError:
            pass
    return found


def torch_gpu(device: str) -> str | None:
    """Name of the GPU that torch used, when the tool ran on one."""
    torch = sys.modules.get("torch")
    if torch is None or not str(device).startswith("cuda"):
        return None
    try:
        return torch.cuda.get_device_name(torch.cuda.current_device())
    except Exception:
        return None


def without_start(rate: float, n_docs: int, start_s: float | None) -> float:
    """Documents per second of a pass, the start of the worker processes taken out of it.
    The pass has to be much longer than the start (``copies_for_start``)."""
    elapsed = n_docs / rate
    if not start_s or start_s >= elapsed:  # a pass shorter than the start: nothing to take out of it
        return rate
    return n_docs / (elapsed - start_s)


def copies_for_start(run, start_s: float | None, elapsed: float) -> int:
    """How many times the documents are repeated in a pass for it to last ``MIN_STARTS`` times the
    start of the workers. ``run(copies)`` is the batch run on that many copies, ``elapsed`` the
    seconds of the run on one. The last run is a warm-up of the passes to come."""
    copies = 1
    if not start_s:
        return copies
    target = MIN_STARTS * start_s
    while elapsed < target:
        copies *= math.ceil(target / elapsed)  # too few when the start is most of the pass: goes on
        log(f"pass of {elapsed:.1f} s, under {MIN_STARTS} times the start of the workers: "
            f"{copies} copies of the documents...")
        start = time.perf_counter()
        run(copies)
        elapsed = time.perf_counter() - start
    return copies


def release_gpu() -> None:
    """Free the GPU memory that a failed batch left cached."""
    torch = sys.modules.get("torch")
    if torch is not None and torch.cuda.is_available():
        torch.cuda.empty_cache()


def start_of_workers(tool: dict, texts: list[str], size: int | None) -> float | None:
    """Seconds that the batch run takes to start its worker processes, for a tool that starts them
    at every call: the batch run on one document. It does not depend on the number of documents."""
    if not tool.get("starts_workers"):
        return None
    one = [next((text for text in texts if text.strip()), texts[0])]
    tool["batch"](one, size)  # warm-up
    rates = timed(lambda: tool["batch"](one, size), START_REPEAT, 1, "start of the workers")
    start_s = statistics.median(1 / rate for rate in rates)
    log(f"start of the workers: {start_s:.1f} s, taken out of the timed passes")
    return start_s


def best_batch_size(tool: dict, texts: list[str], args, result: dict) -> int | None:
    """The batch size of the batch run: ``--batch-size``, else the fastest of the sizes of the tool
    on the first ``SWEEP_DOCS`` documents, the start of the workers (``result["start_s"]``) taken
    out, those documents repeated for a pass to be long enough for that (``copies_for_start``).
    ``None`` for a tool without a batch size."""
    sizes = tool.get("batch_sizes")
    if not sizes:
        return None
    if args.batch_size:
        result["batch_size"] = args.batch_size
        return args.batch_size
    sample = texts[:SWEEP_DOCS]
    log(f"batch sizes {', '.join(map(str, sizes))} on {len(sample)} documents...")
    start = time.perf_counter()
    tool["batch"](sample, sizes[0])  # warm-up
    elapsed = time.perf_counter() - start
    start_s = result.get("start_s")
    sample = sample * copies_for_start(lambda copies: tool["batch"](sample * copies, sizes[0]), start_s, elapsed)
    rates: dict[int, float] = {}
    for size in sizes:
        try:
            rate = timed(lambda: tool["batch"](sample, size), 1, len(sample), f"batch_size={size}")[0]
            rates[size] = without_start(rate, len(sample), start_s)
        except Exception as e:  # out of GPU memory, most often: a larger size would fail too
            log(f"batch_size={size} failed, {type(e).__name__}: {str(e)[:200]}")
            release_gpu()
            if not rates:
                raise
            break
    result["batch_size_rates"] = rates
    result["batch_size"] = max(rates, key=rates.get)
    log(f"batch_size={result['batch_size']} is the fastest")
    return result["batch_size"]


def raise_open_files() -> None:
    """Raise the limit of open files of this process, and of the workers it starts, to the most
    the system allows. The multiprocessing runs (edsnlp, Presidio) open several files per worker
    process: with the usual limit of 1024, a machine with many cores fails with "Too many open files"."""
    try:
        import resource

        soft, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
        if hard == resource.RLIM_INFINITY or hard > OPEN_FILES:
            hard = OPEN_FILES
        if soft != resource.RLIM_INFINITY and soft < hard:
            resource.setrlimit(resource.RLIMIT_NOFILE, (hard, resource.getrlimit(resource.RLIMIT_NOFILE)[1]))
            log(f"limit of open files raised from {soft} to {hard}")
    except (ImportError, OSError, ValueError) as e:
        log(f"limit of open files not raised, {type(e).__name__}: {e}")


def run_worker(args) -> None:
    import unpii
    from unpii.bench import COUNTS, _documents, score

    raise_open_files()
    docs = [{"text": text, "spans": [{"start": s, "end": e, "label": label} for s, e, label in gold]}
            for text, gold in _documents(args.file)][: args.limit]
    texts = [doc["text"] for doc in docs]
    if not texts:
        raise SystemExit(f"{args.file}: no document")

    log(f"{len(texts)} documents, {sum(map(len, texts)):,} characters, the longest {max(map(len, texts)):,}")
    log("loading the tool...")
    start = time.perf_counter()
    tool = BUILDERS[args.worker](args)
    load_s = time.perf_counter() - start
    log(f"loaded in {load_s:.1f} s, device {tool['device']}")

    detect = tool["detect"]
    log("scored pass, one document at a time...")
    start = time.perf_counter()
    preds = logged_pass(detect, texts, "scored pass")  # warm-up, and the detections that are scored
    first_pass_s = time.perf_counter() - start
    log(f"scored pass: {first_pass_s:.1f} s, {len(texts) / first_pass_s:.1f} docs/s")
    found = iter(preds)
    per_doc: list[dict] = []
    rows = score(docs, lambda text: next(found), unpii.groups(args.lang), per_doc=per_doc)

    refused = len(tool.get("refused", ()))  # counted on the scored pass only
    result = {
        "refused": refused, "tool": args.worker, "device": tool["device"], "docs": len(texts), "rows": rows, "load_s": load_s,
        "rates": None, "batch": False, "how": tool.get("how"), "batch_differs": None, "batch_error": None,
        # The batch run: its batch size and the docs/s of each size tried, the start of its worker
        # processes, and the passes with that start (``rates`` is without it).
        # ``copies``: how many times the documents are repeated in a timed pass.
        "batch_size": None, "batch_size_rates": None, "start_s": None, "rates_with_start": None,
        "copies": 1,
        # For the report (-o): the scored pass, one document at a time and not warmed up.
        "first_pass_s": first_pass_s, "model": tool.get("model"),
        "python": platform.python_version(), "versions": versions(["unpii", *PACKAGES[args.worker]]),
        "torch_gpu": torch_gpu(tool["device"]),
        # The counts of each document, for the file beside the report (not kept in the report).
        "doc_counts": {"columns": list(COUNTS),
                       "docs": [{label: [c[key] for key in COUNTS] for label, c in doc.items()} for doc in per_doc]},
    }

    # One speed measure: the batch run of the tool, else one document at a time.
    batch = tool.get("batch")
    if batch:
        try:
            sizes = tool.get("batch_sizes")
            result["start_s"] = start_of_workers(tool, texts, (args.batch_size or sizes[0]) if sizes else None)
            size = best_batch_size(tool, texts, args, result)
            how = tool["how"] if size is None else f"{tool['how']}, batch_size={size}"
            if len(result["batch_size_rates"] or ()) > 1:
                how += f" (the fastest of {', '.join(map(str, result['batch_size_rates']))})"
            result["how"] = how
            log(f"batch warm-up ({how})...")
            start = time.perf_counter()
            found = batch(texts, size)  # warm-up
            elapsed = time.perf_counter() - start
            log(f"batch warm-up: {elapsed:.1f} s")
            if found is not None:
                result["batch_differs"] = sum(a != b for a, b in zip(preds, found))
            del found
            copies = copies_for_start(lambda copies: batch(texts * copies, size), result["start_s"], elapsed)
            result["copies"] = copies
            passed = texts * copies
            whole = timed(lambda: batch(passed, size), args.repeat, len(passed), "timed batch pass")
            result["rates_with_start"] = whole
            result["rates"] = [without_start(rate, len(passed), result["start_s"]) for rate in whole]
            result["batch"] = True
        except Exception as e:  # timed one document at a time instead
            result["batch_error"] = f"{type(e).__name__}: {e}"
            log(f"batch failed, {result['batch_error']}: timed one document at a time")
    if result["rates"] is None:
        result["rates"] = timed(lambda: logged_pass(detect, texts, "timed pass"), args.repeat, len(texts))

    Path(args.result).write_text(json.dumps(result), encoding="utf-8")
    log("result written")


# ── Orchestrator ─────────────────────────────────────────────────────────────

def summary(rates: list[float] | None) -> tuple[float, float, float] | None:
    """``(median, first quartile, third quartile)`` of the measures."""
    if not rates:
        return None
    if len(rates) == 1:
        return rates[0], rates[0], rates[0]
    q1, median, q3 = statistics.quantiles(rates, n=4, method="inclusive")
    return median, q1, q3


def stop_group(proc: subprocess.Popen) -> None:
    """Stop a process started in its own session, with every process it started."""
    if not hasattr(os, "killpg"):  # Windows: no process group signals, taskkill walks the tree
        subprocess.run(["taskkill", "/F", "/T", "/PID", str(proc.pid)], capture_output=True)
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()
        return
    for sig in (signal.SIGTERM, signal.SIGKILL):
        try:
            os.killpg(proc.pid, sig)
        except (ProcessLookupError, PermissionError):
            pass
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            continue
        if sig == signal.SIGTERM:
            time.sleep(0.2)  # orphaned workers get the time to end before SIGKILL


def follow(stream, lines: list[str], log_lines: list[str]) -> None:
    """Keep the stderr of a worker, and show its progress lines as they come."""
    for line in stream:
        lines.append(line)
        if line.startswith(LOG_PREFIX):
            message = line[len(LOG_PREFIX):].rstrip()
            log_lines.append(f"{time.strftime('%H:%M:%S')} {message}")
            print(f"    {log_lines[-1]}", file=sys.stderr, flush=True)


def launch(name: str, args) -> dict:
    """Run one configuration in its own process and return its result.

    The process is ``uv run --with`` the packages of the configuration, or the
    current Python with ``--installed``. Its progress lines are shown as they
    come and kept in ``log``. After ``--timeout`` seconds it is stopped, with
    its own worker processes, and the tool has failed.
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
        if args.batch_size:
            cmd += ["--batch-size", str(args.batch_size)]
        if args.device:
            cmd += ["--device", args.device]
        if args.limit is not None:
            cmd += ["--limit", str(args.limit)]
        # rayon (unpii) follows --workers. The tokenizers keep their threads, except in edsnlp:
        # its workers are other processes, which already take the cores.
        env = {**os.environ, "RAYON_NUM_THREADS": str(args.workers)}
        if name.startswith("eds-"):
            env["TOKENIZERS_PARALLELISM"] = "false"
        print(f"    {time.strftime('%H:%M:%S')} {' '.join(cmd[:cmd.index(str(Path(__file__).resolve()))])} "
              f"bench_all.py --worker {name}", file=sys.stderr, flush=True)
        try:
            # Its own session: the tool and the workers it starts are stopped together.
            proc = subprocess.Popen(cmd, cwd=root, env=env, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                                    stderr=subprocess.PIPE, text=True, errors="replace", start_new_session=True)
        except FileNotFoundError:
            raise SystemExit("uv is not installed: https://docs.astral.sh/uv/") from None
        stderr: list[str] = []
        log_lines: list[str] = []
        reader = threading.Thread(target=follow, args=(proc.stderr, stderr, log_lines), daemon=True)
        reader.start()
        timed_out = False
        try:
            proc.wait(timeout=args.timeout)
        except subprocess.TimeoutExpired:
            timed_out = True
        finally:  # also on Ctrl-C, and for the workers that outlive a tool
            stop_group(proc)
        reader.join(timeout=5)
        kept = "".join(stderr)[-STDERR_KEPT:]
        if timed_out:
            last = log_lines[-1] if log_lines else "nothing logged: still installing or importing"
            return {"tool": name, "error": f"stopped after {args.timeout:.0f} s (--timeout), last step: {last}",
                    "stderr": kept, "log": log_lines}
        if proc.returncode != 0 or not out.exists():
            lines = [line for line in stderr if line.strip() and not line.startswith(LOG_PREFIX)]
            return {"tool": name, "error": lines[-1].strip() if lines else f"exit code {proc.returncode}",
                    "stderr": kept, "log": log_lines}
        return {**json.loads(out.read_text(encoding="utf-8")), "log": log_lines}


# ── Report (-o) ──────────────────────────────────────────────────────────────

def machine_info() -> dict:
    """CPU, cores, memory and GPUs of this machine. No host name."""
    info = {"platform": platform.platform(), "machine": platform.machine(), "cpu": platform.processor() or None,
            "cores": os.cpu_count(), "ram_gb": None, "gpus": []}
    try:
        for line in Path("/proc/cpuinfo").read_text(encoding="utf-8").splitlines():
            if line.startswith("model name"):
                info["cpu"] = line.split(":", 1)[1].strip()
                break
    except OSError:
        pass
    try:
        info["ram_gb"] = round(os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 2**30, 1)
    except (AttributeError, OSError, ValueError):
        pass
    try:
        proc = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader"],
                              capture_output=True, text=True, timeout=30)
        if proc.returncode == 0:
            info["gpus"] = [line.strip() for line in proc.stdout.splitlines() if line.strip()]
    except (OSError, subprocess.SubprocessError):
        pass
    return info


def unpii_info() -> dict:
    """Version of unpii, and the commit of this checkout when it is one."""
    import unpii

    info = {"version": versions(["unpii"]).get("unpii"), "languages": unpii.languages(), "commit": None, "dirty": None}
    root = Path(__file__).resolve().parent.parent
    try:
        head = subprocess.run(["git", "rev-parse", "HEAD"], cwd=root, capture_output=True, text=True, timeout=30)
        if head.returncode == 0:
            info["commit"] = head.stdout.strip()
            status = subprocess.run(["git", "status", "--porcelain", "--untracked-files=no"], cwd=root,
                                    capture_output=True, text=True, timeout=30)
            info["dirty"] = bool(status.stdout.strip()) if status.returncode == 0 else None
    except (OSError, subprocess.SubprocessError):
        pass
    return info


def _spread(values: list[int]) -> dict:
    q1, median, q3 = statistics.quantiles(values, n=4, method="inclusive") if len(values) > 1 else [values[0]] * 3
    return {"total": sum(values), "mean": statistics.fmean(values), "min": min(values), "q1": q1,
            "median": median, "q3": q3, "max": max(values)}


def dataset_info(args) -> dict:
    """Size of the documents that are benchmarked: counts only, no text."""
    from unpii.bench import _documents

    docs = list(_documents(args.file))[: args.limit]
    info = {"file": Path(args.file).name, "docs": len(docs)}
    if docs:
        labels: dict[str, int] = {}
        for _, gold in docs:
            for _, _, label in gold:
                labels[label] = labels.get(label, 0) + 1
        info.update(
            chars=_spread([len(text) for text, _ in docs]),
            words=_spread([len(text.split()) for text, _ in docs]),
            utf8_bytes=sum(len(text.encode("utf-8")) for text, _ in docs),
            spans=_spread([len(gold) for _, gold in docs]),
            spans_per_label=dict(sorted(labels.items())),
        )
    return info


def write_report(path: str, report: dict) -> None:
    """Write the report whole, through a temporary file: never a half-written one."""
    target = Path(path)
    tmp = target.with_name(target.name + ".tmp")
    tmp.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    os.replace(tmp, target)


def doc_counts_path(path: str) -> Path:
    """The file of the counts per document that goes with the report ``path``."""
    target = Path(path)
    return target.with_name(target.stem + ".docs.jsonl")


def write_doc_counts(path: str, counts: dict[str, dict]) -> None:
    """Write the counts per document of every tool, one compact line per tool, as ``write_report`` does."""
    target = doc_counts_path(path)
    tmp = target.with_name(target.name + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        for tool, found in counts.items():
            f.write(json.dumps({"tool": tool, **found}, ensure_ascii=False, separators=(",", ":")) + "\n")
    os.replace(tmp, target)


def flatten(result: dict) -> dict:
    """One flat row of ``FIELDS`` per configuration."""
    row = dict.fromkeys(FIELDS)
    row["tool"] = result["tool"]
    if result.get("error"):
        row["error"] = result["error"]
        return row
    total = result["rows"][-1]
    row.update(device=result["device"], docs=result["docs"], load_s=result["load_s"],
               start_s=result.get("start_s"), batch_size=result.get("batch_size"),
               **{key: total.get(key) for key in ("precision", "recall", "f1", "masked", "precision_any")})
    row["batch"] = "yes" if result["batch"] else "no"
    row["docs_s_median"], row["docs_s_q1"], row["docs_s_q3"] = summary(result["rates"])
    row["error"] = result.get("batch_error")
    return row


def _rate(value: float) -> str:
    return f"{value:,.0f}" if value >= 100 else f"{value:.1f}" if value >= 10 else f"{value:.2f}"


def _speed(row: dict) -> str:
    return f"{_rate(row['docs_s_median'])} [{_rate(row['docs_s_q1'])}–{_rate(row['docs_s_q3'])}]"


def format_comparison(rows: list[dict]) -> str:
    """Render the flat rows as an aligned text table."""
    def pct(value):
        return "-" if value is None else f"{value:.1%}"

    header = ["tool", "device", "precision", "recall", "f1", "masked", "precision_any", "load s", "start s",
              "batch", "docs/s [Q1–Q3]"]
    table = [header]
    for row in rows:
        if row["device"] is None:
            table.append([row["tool"], "failed"] + ["-"] * (len(header) - 2))
            continue
        table.append([
            row["tool"], row["device"], pct(row["precision"]), pct(row["recall"]), pct(row["f1"]),
            pct(row["masked"]), pct(row["precision_any"]), f"{row['load_s']:.1f}",
            "-" if row["start_s"] is None else f"{row['start_s']:.1f}", row["batch"], _speed(row),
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
    """How each tool was timed (its batch API, or one document at a time), and what went wrong."""
    width = max(len(r["tool"]) for r in results)
    lines = []
    for r in results:
        if r.get("error"):
            note = f"failed: {r['error']}"
        else:
            if r.get("batch_error"):
                note = f"{r['how']}: failed, {r['batch_error']}; timed one document at a time"
            else:
                note = r.get("how") or "no batch API: one document at a time"
                if r.get("start_s") is not None:
                    note += f"; start of the workers ({r['start_s']:.1f} s) not in docs/s"
                    if (r.get("copies") or 1) > 1:
                        note += f", timed on {r['copies']} copies of the documents"
            if r.get("refused"):
                note += f" ({r['refused']} documents refused by the tool: no detection)"
            if r.get("batch_differs"):
                note += f" ({r['batch_differs']} documents with other spans than one at a time)"
        lines.append(f"  {r['tool']:<{width}}  {note}")
    return "batch:\n" + "\n".join(lines) + "\n"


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
                        help="threads or processes of the batch API (default: all cores; "
                             "edsnlp: all but one, a few beside a GPU)")
    parser.add_argument("--batch-size", type=int, default=None,
                        help="documents per batch, for every tool (default: for each tool, the fastest of "
                             f"{', '.join(map(str, BATCH_SIZES))})")
    parser.add_argument("--device", default=None, help="torch device of the models (default: cuda if available, else cpu)")
    parser.add_argument("--lang", default="fr", help="language (default: fr)")
    parser.add_argument("--limit", type=int, default=None, help="only the first N documents")
    parser.add_argument("--timeout", type=float, default=None, metavar="SECONDS",
                        help="stop a tool that runs longer, and report it as failed (default: no limit)")
    parser.add_argument("--detail", action="store_true", help="also print the table per label of each tool")
    parser.add_argument("--installed", action="store_true",
                        help="run the tools with the current Python, where bench/requirements.txt "
                             "is installed, instead of one uv environment per tool")
    parser.add_argument("-o", "--output", metavar="FILE",
                        help="also write a JSON report: full results, machine, versions, options, size of the "
                             "documents (rewritten after each tool)")
    output = parser.add_mutually_exclusive_group()
    output.add_argument("--json", action="store_true", help="print the full results as JSON instead of a table")
    output.add_argument("--csv", action="store_true", help="print the comparison as CSV instead of a table")
    parser.add_argument("--worker", choices=list(CONFIGS), help=argparse.SUPPRESS)
    parser.add_argument("--result", help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    if args.repeat < 1 or (args.workers or 1) < 1 or (args.batch_size or 1) < 1:
        parser.error("--repeat, --workers and --batch-size must be at least 1")
    if args.timeout is not None and args.timeout <= 0:
        parser.error("--timeout must be positive")
    # The builders of edsnlp size themselves when the option is not given.
    args.auto_workers = args.workers is None
    args.workers = args.workers or os.cpu_count() or 1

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
    doc_counts: dict[str, dict] = {}
    report = None
    if args.output:
        report = {
            "started": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
            "finished": None,
            "options": {"tools": names, "repeat": args.repeat, "lang": args.lang, "limit": args.limit,
                        "timeout": args.timeout, "device": args.device, "installed": args.installed,
                        "workers": None if args.auto_workers else args.workers,
                        "batch_size": args.batch_size, "default_workers": args.workers,
                        "batch_sizes": list(BATCH_SIZES), "sweep_docs": SWEEP_DOCS, "min_starts": MIN_STARTS,
                        "openmed_threshold": OPENMED_THRESHOLD},
            "unpii": unpii_info(),
            "machine": machine_info(),
            "dataset": dataset_info(args),
            "doc_counts_file": doc_counts_path(args.output).name,
            "summary": [],
            "results": results,
        }
        write_report(args.output, report)  # fails now, not after hours, when the path is wrong
    for n, name in enumerate(names, 1):
        print(f"[{n}/{len(names)}] {name}", file=sys.stderr, flush=True)
        start = time.perf_counter()
        result = launch(name, args)
        result["elapsed_s"] = time.perf_counter() - start
        print(f"[{n}/{len(names)}] {name}: {'failed' if result.get('error') else 'done'} "
              f"in {result['elapsed_s']:.0f} s", file=sys.stderr, flush=True)
        counts = result.pop("doc_counts", None)
        results.append(result)
        if report:
            if counts:
                doc_counts[name] = counts
            write_doc_counts(args.output, doc_counts)
            report["summary"] = [flatten(r) for r in results]
            write_report(args.output, report)
    if report:
        report["finished"] = time.strftime("%Y-%m-%dT%H:%M:%S%z")
        write_report(args.output, report)
        print(f"report: {args.output}", file=sys.stderr)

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
          f"{args.workers} workers (edsnlp: see batch below), "
          + (f"batches of {args.batch_size}" if args.batch_size else "the fastest batch size of each tool") + "\n")
    print(format_comparison(rows))
    print(format_notes(results), end="")
    if args.detail:
        for result in results:
            if not result.get("error"):
                print(f"\n{result['tool']}\n{format_table(result['rows'])}", end="")


if __name__ == "__main__":
    main()

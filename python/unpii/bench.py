"""Detection metrics against an annotated dataset.

Input, one document per JSONL line (or per dict)::

    {"text": "Dr Martin", "spans": [{"start": 3, "end": 9, "label": "PERSON"}]}

Offsets are character indices, labels are unpii groups. An annotated label
that the language does not declare (e.g. ``OTHER``) is reported for its
``masked`` rate only, and a detection overlapping it is not a false positive.
"""

from __future__ import annotations

import csv
import io
import json
import os
from collections.abc import Iterable, Iterator

from .unpii import find_spans, groups

COLUMNS = ("label", "support", "tp", "fp", "fn", "precision", "recall", "f1", "masked",
           "detected", "spurious", "precision_any")
COUNTS = ("support", "tp", "fp", "fn", "masked", "detected", "spurious")  # what is counted, per label
ERROR_COLUMNS = ("doc", "kind", "label", "reason", "start", "end", "text", "other_label", "other_text", "context")
TOTAL = "TOTAL"
CONTEXT = 40


def bench(
    data,
    *,
    mode: str = "standard",
    lang: str = "fr",
    ignore_groups: list[str] | None = None,
    extra: list[str] | None = None,
    iou: float = 0.5,
    errors: list[dict] | None = None,
    per_doc: list[dict] | None = None,
) -> list[dict]:
    """Score ``find_spans`` against annotated documents.

    Args:
        data: Path to a JSONL file, or an iterable of ``{"text", "spans"}`` dicts.
        mode, lang, ignore_groups, extra: Passed to ``find_spans``.
        iou: Minimum intersection-over-union for a detection to match an
            annotated span of the same label.
        errors: A list that receives one dict per false positive and false
            negative, see :func:`score`.
        per_doc: A list that receives the counts of each document, see
            :func:`score`.

    Returns:
        One dict per label (sorted) then a ``TOTAL`` row (micro-average), with
        the keys of ``COLUMNS``. ``masked`` is the share of annotated spans
        entirely covered by detections of any label. ``detected`` is the
        number of detections of that label, ``spurious`` those that overlap
        no annotated span at all, and ``precision_any`` the share of
        detections that are not spurious: a precision that does not depend
        on the label, nor on the boundaries. A value that is not defined is
        ``None``.
    """
    def detect(text: str) -> list[tuple[int, int, str]]:
        return [
            (s.start, s.end, s.category)
            for s in find_spans(text, mode=mode, ignore_groups=ignore_groups, extra=extra, lang=lang)
        ]

    return score(data, detect, groups(lang), iou=iou, errors=errors, per_doc=per_doc)


def score(
    data,
    detect,
    known,
    *,
    iou: float = 0.5,
    errors: list[dict] | None = None,
    per_doc: list[dict] | None = None,
) -> list[dict]:
    """Score any detector against annotated documents.

    Args:
        data: Path to a JSONL file, or an iterable of ``{"text", "spans"}`` dicts.
        detect: ``detect(text)`` returns the detections of one document as
            ``(start, end, label)`` tuples (character offsets).
        known: Labels to score. An annotated label outside of it is reported
            for its ``masked`` rate only.
        iou: Minimum intersection-over-union for a detection to match an
            annotated span of the same label.
        errors: A list that receives one dict per false positive (``kind``
            ``"fp"``) and false negative (``"fn"``), with the keys of
            ``ERROR_COLUMNS``: ``doc`` is the 1-based document number,
            ``text`` the span, ``context`` the span between ``[[ ]]`` with the
            characters around it. ``reason`` is ``"label"`` when a span of
            another label overlaps on the other side (annotation for a ``fp``,
            detection for a ``fn``), ``"boundary"`` when a span of the same
            label overlaps but does not match, else ``"spurious"`` (``fp``)
            or ``"missed"`` (``fn``); ``other_label`` and ``other_text``
            describe that overlapping span.
        per_doc: A list that receives one dict per document, in order:
            ``{label: {count: n}}`` with the counts of ``COUNTS`` for the
            labels annotated or detected in that document (``masked`` is
            the number of spans, not the rate). Their sums over the
            documents are the counts of the rows, which makes a bootstrap
            over documents possible.

    Returns:
        Same rows as :func:`bench`, which is this function with unpii as the
        detector and the groups of the language as ``known``.
    """
    known = set(known)
    counts: dict[str, dict[str, int]] = {}
    docs: list[dict[str, dict[str, int]]] = []

    for n, (text, gold) in enumerate(_documents(data), 1):
        report = None
        if errors is not None:
            def report(kind, span, others, n=n, text=text):
                errors.append(_error(n, text, kind, span, others))
        doc: dict[str, dict[str, int]] = {}
        _score(gold, list(detect(text)), known, iou, lambda label, doc=doc: doc.setdefault(label, _zeros()), report)
        for label, c in doc.items():
            summed = counts.setdefault(label, _zeros())
            for key, value in c.items():
                summed[key] += value
        docs.append(doc)

    # A label outside of ``known`` that is annotated is not scored: nor are the detections of it.
    unscored = {label for label, c in counts.items() if label not in known and c["support"]}
    for doc in [counts, *docs]:
        for label in unscored & doc.keys():
            doc[label].update(tp=0, fp=0, fn=0)
    if per_doc is not None:
        per_doc.extend(docs)
    rows = [_row(label, counts[label], label not in unscored) for label in sorted(counts)]
    total = {key: sum(c[key] for c in counts.values()) for key in COUNTS}
    rows.append(_row(TOTAL, total, True))
    return rows


def bench_to_dataframe(data, **kwargs):
    """Same as :func:`bench`, as a Polars DataFrame (one row per label)."""
    import polars as pl

    return pl.DataFrame(bench(data, **kwargs), schema=_schema(pl))


def format_table(rows: list[dict]) -> str:
    """Render the rows of :func:`bench` as an aligned text table."""
    width = max([12] + [len(r["label"]) for r in rows])
    lines = [f"{'label':<{width}} {'support':>8} {'tp':>7} {'fp':>7} {'fn':>7} "
             f"{'precision':>10} {'recall':>7} {'f1':>7} {'masked':>7} "
             f"{'detected':>9} {'spurious':>9} {'precision_any':>14}"]
    for r in rows:
        lines.append(
            f"{r['label']:<{width}} {r['support']:>8} {_int(r['tp']):>7} {_int(r['fp']):>7} "
            f"{_int(r['fn']):>7} {_pct(r['precision']):>10} {_pct(r['recall']):>7} "
            f"{_pct(r['f1']):>7} {_pct(r['masked']):>7} "
            f"{r['detected']:>9} {r['spurious']:>9} {_pct(r['precision_any']):>14}"
        )
    return "\n".join(lines) + "\n"


def format_csv(rows: list[dict]) -> str:
    """Render the rows of :func:`bench` as CSV, with a header line.

    Values are raw (rates between 0 and 1), an undefined value is an empty field.
    """
    return _csv(rows, COLUMNS)


def format_errors_csv(errors: list[dict]) -> str:
    """Render the ``errors`` of :func:`bench` as CSV, with a header line."""
    return _csv(errors, ERROR_COLUMNS)


def _csv(rows: list[dict], columns) -> str:
    out = io.StringIO()
    writer = csv.DictWriter(out, fieldnames=columns, lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return out.getvalue()


# ── Scoring ──────────────────────────────────────────────────────────────────

def _zeros() -> dict[str, int]:
    return dict.fromkeys(COUNTS, 0)


def _score(gold, preds, known, iou, count, report=None) -> None:
    for p_start, p_end, p_label in preds:
        c = count(p_label)
        c["detected"] += 1
        if not any(p_start < end and start < p_end for start, end, _ in gold):
            c["spurious"] += 1

    used: set[int] = set()
    for start, end, label in gold:
        c = count(label)
        c["support"] += 1
        if _covered(start, end, preds):
            c["masked"] += 1
        if label not in known:
            continue
        best, best_iou = None, 0.0
        for i, (p_start, p_end, p_label) in enumerate(preds):
            if i in used or p_label != label:
                continue
            score = _iou(start, end, p_start, p_end)
            if score > best_iou:
                best, best_iou = i, score
        if best is not None and best_iou >= iou:
            used.add(best)
            c["tp"] += 1
        else:
            c["fn"] += 1
            if report:
                report("fn", (start, end, label), preds)

    unknown = [(s, e) for s, e, label in gold if label not in known]
    for i, (p_start, p_end, p_label) in enumerate(preds):
        if i in used or any(p_start < e and s < p_end for s, e in unknown):
            continue
        count(p_label)["fp"] += 1
        if report:
            report("fp", (p_start, p_end, p_label), gold)


def _error(doc: int, text: str, kind: str, span, others) -> dict:
    """One row of ``ERROR_COLUMNS``; ``others`` are the spans of the other side."""
    start, end, label = span
    overlaps = [o for o in others if o[0] < end and start < o[1]]
    # The overlapping span that explains the error best: same label first, then the widest overlap.
    other = max(
        overlaps, default=None,
        key=lambda o: (o[2] == label, min(end, o[1]) - max(start, o[0])),
    )
    if other is None:
        reason = "spurious" if kind == "fp" else "missed"
    else:
        reason = "boundary" if other[2] == label else "label"
    before = text[max(0, start - CONTEXT):start]
    after = text[end:end + CONTEXT]
    return {
        "doc": doc, "kind": kind, "label": label, "reason": reason,
        "start": start, "end": end, "text": text[start:end],
        "other_label": other[2] if other else None,
        "other_text": text[other[0]:other[1]] if other else None,
        "context": " ".join(f"{before}[[{text[start:end]}]]{after}".split()),
    }


def _iou(a_start: int, a_end: int, b_start: int, b_end: int) -> float:
    inter = max(0, min(a_end, b_end) - max(a_start, b_start))
    union = (a_end - a_start) + (b_end - b_start) - inter
    return inter / union if union else 0.0


def _covered(start: int, end: int, preds) -> bool:
    """True if every character of [start, end) lies in some detection."""
    pos = start
    for p_start, p_end, _ in sorted(preds):
        if p_start > pos:
            break
        pos = max(pos, p_end)
        if pos >= end:
            return True
    return False


def _row(label: str, c: dict[str, int], scored: bool) -> dict:
    support = c["support"]
    row = dict.fromkeys(COLUMNS)
    row["label"] = label
    row["support"] = support
    row["masked"] = c["masked"] / support if support else None
    detected, spurious = c["detected"], c["spurious"]
    row.update(detected=detected, spurious=spurious,
               precision_any=1 - spurious / detected if detected else None)
    if not scored:
        return row
    tp, fp, fn = c["tp"], c["fp"], c["fn"]
    precision = tp / (tp + fp) if tp + fp else None
    recall = tp / (tp + fn) if tp + fn else None
    f1 = 2 * tp / (2 * tp + fp + fn) if tp + fp + fn else None
    row.update(tp=tp, fp=fp, fn=fn, precision=precision, recall=recall, f1=f1)
    return row


def _int(value) -> str:
    return "-" if value is None else str(value)


def _pct(value) -> str:
    return "-" if value is None else f"{value:.1%}"


def _schema(pl) -> dict:
    schema = {"label": pl.String}
    schema.update(dict.fromkeys(("support", "tp", "fp", "fn", "detected", "spurious"), pl.Int64))
    schema.update(dict.fromkeys(("precision", "recall", "f1", "masked", "precision_any"), pl.Float64))
    return schema


# ── Input ────────────────────────────────────────────────────────────────────

def _documents(data) -> Iterator[tuple[str, list[tuple[int, int, str]]]]:
    if isinstance(data, (str, os.PathLike)):
        yield from _read_jsonl(data)
    elif isinstance(data, Iterable):
        for n, doc in enumerate(data, 1):
            yield _parse(doc, f"document {n}")
    else:
        raise TypeError("data must be a path to a JSONL file or an iterable of documents")


def _read_jsonl(path):
    with open(path, encoding="utf-8") as f:
        for n, line in enumerate(f, 1):
            if not line.strip():
                continue
            where = f"{os.fspath(path)}: line {n}"
            try:
                doc = json.loads(line)
            except json.JSONDecodeError as e:
                raise ValueError(f"{where}: invalid JSON ({e.msg})") from e
            yield _parse(doc, where)


def _parse(doc, where: str):
    if not isinstance(doc, dict) or not isinstance(doc.get("text"), str):
        raise ValueError(f'{where}: expected an object with a "text" string')
    text = doc["text"]
    spans = doc.get("spans", [])
    if not isinstance(spans, list):
        raise ValueError(f'{where}: "spans" must be a list')
    gold = []
    for span in spans:
        try:
            start, end, label = span["start"], span["end"], span["label"]
        except (TypeError, KeyError):
            raise ValueError(f'{where}: a span needs "start", "end" and "label"') from None
        if (
            type(start) is not int or type(end) is not int
            or not isinstance(label, str) or not 0 <= start < end <= len(text)
        ):
            raise ValueError(f"{where}: invalid span {span!r}")
        gold.append((start, end, label.upper()))
    return text, gold

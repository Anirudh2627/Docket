"""Statistical evaluation over per-document prediction records.

Everything here consumes ``predictions.jsonl`` records (the evaluation output),
never raw labels at inference time. The rules:

- **The resampling unit is the document.** Fields inside one document are
  dependent (shared OCR, shared receipt), so field-level intervals resample
  whole documents and recompute the field rate inside each sample. Fields are
  never treated as independent observations.
- **Missing fields stay missing.** Outcomes ``skipped`` and ``gt_unparseable``
  are outside every denominator; a sampled replicate that ends up with an
  empty denominator is discarded, and the number of usable replicates is
  reported.
- **Undefined metrics are unavailable with a reason.** A rate with a zero
  denominator, a bootstrap with no usable replicate, or a score with only one
  observed class is ``None`` plus ``reason`` -- never a placeholder number.
- **Deterministic.** ``random.Random(seed)`` drives every resample, so the
  same records and seed give identical intervals.
- **No significance claim without a test.** Paired comparisons report a
  paired bootstrap distribution *and* an exact McNemar test on discordant
  document pairs; both name their method.

Correctness scores: the rule-based extraction run carries no calibrated
field-correctness probability. The only available score is the OCR engine's
text confidence, which is *not* a correctness probability; when it is used as
a predictor the output says so in ``score_source`` and ``score_note``.
"""

from __future__ import annotations

import math
import random
from typing import Any

__all__ = [
    "DEFAULT_BOOTSTRAP_RESAMPLES",
    "DEFAULT_BOOTSTRAP_SEED",
    "average_precision",
    "auroc",
    "bootstrap_document_metrics",
    "bootstrap_field_metrics",
    "compare_runs",
    "compute_statistics",
    "mcnemar_exact_p",
    "reliability_bins",
    "risk_coverage_curve",
]

DEFAULT_BOOTSTRAP_RESAMPLES = 2000
DEFAULT_BOOTSTRAP_SEED = 20261212
STATISTICS_SCHEMA_VERSION = "docket-statistics/1.0"

_SCORED_OUTCOMES = ("correct", "incorrect", "missed", "false_positive", "correct_absent")
_CORRECT_OUTCOMES = ("correct", "correct_absent")


# ---------------------------------------------------------------------------
# Record extraction
# ---------------------------------------------------------------------------


def _field_scores(record: dict[str, Any]) -> dict[str, float]:
    """OCR-confidence per field, only when the pipeline produced a value."""
    out: dict[str, float] = {}
    inference = record.get("inference") or {}
    for name, fld in (inference.get("fields") or {}).items():
        if fld.get("status") not in ("extracted", "validated", "needs_review"):
            continue
        if fld.get("value") is None:
            continue
        ev = fld.get("evidence") or {}
        score = ev.get("ocr_confidence")
        if isinstance(score, (int, float)) and math.isfinite(score):
            out[name] = float(score)
    return out


def _document_rows(predictions: list[dict[str, Any]]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for record in predictions:
        fields: dict[str, str] = {}
        for name, rec in (record.get("fields") or {}).items():
            outcome = rec.get("outcome")
            if outcome is not None:
                # Keep skipped/gt_unparseable so the field appears with an
                # explicit zero denominator instead of silently disappearing.
                fields[name] = outcome
        rows.append(
            {
                "document_id": record.get("document_id"),
                "exact_match": record.get("exact_match"),
                "fields": fields,
                "scores": _field_scores(record),
            }
        )
    return rows


# ---------------------------------------------------------------------------
# Unweighted statistics
# ---------------------------------------------------------------------------


def _rate(num: float, den: float) -> float | None:
    return (num / den) if den else None


def _precision_tp_fp(rows: list[dict[str, Any]], field: str) -> tuple[int, int, int]:
    """(tp, precision_denominator, recall_denominator) for one field."""
    tp = wrong = missed = 0
    for row in rows:
        outcome = row["fields"].get(field)
        if outcome is None:
            continue
        if outcome == "correct":
            tp += 1
        elif outcome in ("incorrect", "false_positive"):
            wrong += 1
        elif outcome == "missed":
            missed += 1
        # "correct_absent" is a true negative; outside precision and recall.
    return tp, tp + wrong, tp + wrong + missed


def _field_rates(rows: list[dict[str, Any]], field: str) -> dict[str, float | None]:
    outcomes = [
        outcome
        for row in rows
        if (outcome := row["fields"].get(field)) in _SCORED_OUTCOMES
    ]
    n = len(outcomes)
    correct = sum(1 for o in outcomes if o in _CORRECT_OUTCOMES)
    tp, pden, rden = _precision_tp_fp(rows, field)
    precision = _rate(tp, pden)
    recall = _rate(tp, rden)
    # Coverage is over GT-present fields only. False positives have no GT
    # value, so they belong in neither the numerator nor the denominator.
    produced_gt = sum(1 for o in outcomes if o in ("correct", "incorrect"))
    gt_present = sum(1 for o in outcomes if o in ("correct", "incorrect", "missed"))
    f1 = (
        2 * precision * recall / (precision + recall)
        if precision is not None and recall is not None and (precision + recall) > 0
        else None
    )
    return {
        "n_scored": n,
        "accuracy": _rate(correct, n),
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "coverage": _rate(produced_gt, gt_present),
    }


def _percentile(sorted_values: list[float], q: float) -> float:
    """Linear-interpolation percentile; ``sorted_values`` must be non-empty."""
    if not sorted_values:
        raise ValueError("percentile of an empty sequence")
    if len(sorted_values) == 1:
        return sorted_values[0]
    pos = (len(sorted_values) - 1) * q
    lo = math.floor(pos)
    hi = math.ceil(pos)
    if lo == hi:
        return sorted_values[lo]
    frac = pos - lo
    return sorted_values[lo] * (1 - frac) + sorted_values[hi] * frac


def _bootstrap_samples(n: int, resamples: int, seed: int) -> list[list[int]]:
    rng = random.Random(seed)
    return [[rng.randrange(n) for _ in range(n)] for _ in range(resamples)]


def _interval(values: list[float], level: float) -> dict[str, Any]:
    values = sorted(values)
    alpha = (1.0 - level) / 2.0
    return {
        "ci_low": round(_percentile(values, alpha), 6),
        "ci_high": round(_percentile(values, 1.0 - alpha), 6),
        "n_usable_resamples": len(values),
    }


# ---------------------------------------------------------------------------
# Bootstrap
# ---------------------------------------------------------------------------


def bootstrap_document_metrics(
    predictions: list[dict[str, Any]],
    *,
    n_resamples: int = DEFAULT_BOOTSTRAP_RESAMPLES,
    seed: int = DEFAULT_BOOTSTRAP_SEED,
    confidence_level: float = 0.95,
) -> dict[str, Any]:
    """Document-level exact-match rate with a percentile bootstrap CI.

    Resamples documents with replacement. Documents whose exact match is
    ``None`` (no scoreable field) are never in the denominator, matching
    ``summary.json``.
    """
    rows = _document_rows(predictions)
    scoreable = [row["exact_match"] for row in rows if row["exact_match"] is not None]
    point = _rate(sum(1 for v in scoreable if v), len(scoreable))
    samples = _bootstrap_samples(len(rows), n_resamples, seed)
    replicates: list[float] = []
    for idx in samples:
        values = [rows[i]["exact_match"] for i in idx if rows[i]["exact_match"] is not None]
        rate = _rate(sum(1 for v in values if v), len(values))
        if rate is not None:
            replicates.append(rate)
    out: dict[str, Any] = {
        "point": None if point is None else round(point, 6),
        "n_documents": len(rows),
        "n_scored_documents": len(scoreable),
    }
    if replicates:
        out.update(_interval(replicates, confidence_level))
    else:
        out.update(
            {
                "ci_low": None,
                "ci_high": None,
                "n_usable_resamples": 0,
                "reason": "no scoreable document in any replicate",
            }
        )
    return out


def bootstrap_field_metrics(
    predictions: list[dict[str, Any]],
    *,
    n_resamples: int = DEFAULT_BOOTSTRAP_RESAMPLES,
    seed: int = DEFAULT_BOOTSTRAP_SEED,
    confidence_level: float = 0.95,
) -> dict[str, Any]:
    """Per-field accuracy/precision/recall/bootstrap CIs.

    The resampling unit is still the document: whole documents are drawn with
    replacement and the field rates are recomputed inside each sample.
    """
    rows = _document_rows(predictions)
    fields = sorted({name for row in rows for name in row["fields"]})
    samples = _bootstrap_samples(len(rows), n_resamples, seed)

    out: dict[str, Any] = {}
    for field in fields:
        point = _field_rates(rows, field)
        metrics: dict[str, Any] = {}
        for metric in ("accuracy", "precision", "recall"):
            point_value = point[metric]
            replicates: list[float] = []
            for idx in samples:
                rate = _field_rates([rows[i] for i in idx], field)[metric]
                if rate is not None:
                    replicates.append(rate)
            entry: dict[str, Any] = {
                "point": None if point_value is None else round(point_value, 6),
            }
            if replicates:
                entry.update(_interval(replicates, confidence_level))
            else:
                entry.update(
                    {
                        "ci_low": None,
                        "ci_high": None,
                        "n_usable_resamples": 0,
                        "reason": "undefined in every replicate (zero denominator)",
                    }
                )
            metrics[metric] = entry
        metrics["n_scored"] = point["n_scored"]
        metrics["coverage"] = (
            None if point["coverage"] is None else round(point["coverage"], 6)
        )
        out[field] = metrics
    return out


# ---------------------------------------------------------------------------
# Ranking metrics (AUROC / AP / reliability / risk-coverage)
# ---------------------------------------------------------------------------


def _rankdata(values: list[float]) -> list[float]:
    """Average ranks (1-based), ties share the mean rank."""
    order = sorted(range(len(values)), key=lambda i: values[i])
    ranks = [0.0] * len(values)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and values[order[j + 1]] == values[order[i]]:
            j += 1
        avg = (i + j) / 2.0 + 1.0
        for k in range(i, j + 1):
            ranks[order[k]] = avg
        i = j + 1
    return ranks


def auroc(scores: list[float], labels: list[bool]) -> float | None:
    """Area under the ROC curve via the Mann-Whitney U statistic.

    Ties get half credit (equivalent to average ranks). Returns ``None`` when
    only one class is present.
    """
    if len(scores) != len(labels):
        raise ValueError("scores and labels must have equal length")
    n_pos = sum(1 for label in labels if label)
    n_neg = len(labels) - n_pos
    if n_pos == 0 or n_neg == 0:
        return None
    ranks = _rankdata(scores)
    rank_sum = sum(rank for rank, label in zip(ranks, labels, strict=True) if label)
    return (rank_sum - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg)


def average_precision(scores: list[float], labels: list[bool]) -> float | None:
    """Step-wise average precision (sum of precision@rank over positives)."""
    if len(scores) != len(labels):
        raise ValueError("scores and labels must have equal length")
    n_pos = sum(1 for label in labels if label)
    if n_pos == 0:
        return None
    order = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)
    tp = 0
    total = 0.0
    for rank, i in enumerate(order, start=1):
        if labels[i]:
            tp += 1
            total += tp / rank
    return total / n_pos


def reliability_bins(
    scores: list[float], labels: list[bool], *, n_bins: int = 10
) -> dict[str, Any]:
    """Reliability diagram data plus Brier score and ECE."""
    if len(scores) != len(labels):
        raise ValueError("scores and labels must have equal length")
    if n_bins < 1:
        raise ValueError("n_bins must be >= 1")
    bins: list[dict[str, Any]] = []
    total = len(scores)
    ece = 0.0
    for b in range(n_bins):
        lo = b / n_bins
        hi = (b + 1) / n_bins
        members = [
            (s, label)
            for s, label in zip(scores, labels, strict=True)
            if (lo <= s < hi) or (b == n_bins - 1 and s == 1.0)
        ]
        if not members:
            bins.append(
                {
                    "bin_low": round(lo, 4),
                    "bin_high": round(hi, 4),
                    "n": 0,
                    "mean_score": None,
                    "fraction_correct": None,
                    "gap": None,
                }
            )
            continue
        mean_score = sum(s for s, _ in members) / len(members)
        frac = sum(1 for _, label in members if label) / len(members)
        ece += (len(members) / total) * abs(frac - mean_score)
        bins.append(
            {
                "bin_low": round(lo, 4),
                "bin_high": round(hi, 4),
                "n": len(members),
                "mean_score": round(mean_score, 6),
                "fraction_correct": round(frac, 6),
                "gap": round(frac - mean_score, 6),
            }
        )
    brier = (
        sum((s - (1.0 if label else 0.0)) ** 2 for s, label in zip(scores, labels, strict=True))
        / total
        if total
        else None
    )
    return {
        "n": total,
        "bins": bins,
        "brier": None if brier is None else round(brier, 6),
        "ece": round(ece, 6) if total else None,
    }


def risk_coverage_curve(
    scores: list[float],
    labels: list[bool],
    *,
    coverage_levels: tuple[float, ...] = (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0),
) -> list[dict[str, Any]]:
    """Accuracy of the retained top-scoring fraction at each coverage level."""
    if len(scores) != len(labels):
        raise ValueError("scores and labels must have equal length")
    if not scores:
        return []
    order = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)
    curve: list[dict[str, Any]] = []
    for coverage in coverage_levels:
        if not 0.0 < coverage <= 1.0:
            raise ValueError("coverage levels must be in (0, 1]")
        keep = max(1, math.ceil(coverage * len(order)))
        kept = [labels[i] for i in order[:keep]]
        curve.append(
            {
                "coverage": round(keep / len(order), 6),
                "n_kept": keep,
                "accuracy": round(sum(1 for v in kept if v) / keep, 6),
            }
        )
    return curve


def _score_observations(
    predictions: list[dict[str, Any]],
) -> tuple[list[float], list[bool], int]:
    """(scores, labels, n_scored_fields) from fields that carry OCR confidence."""
    scores: list[float] = []
    labels: list[bool] = []
    n_scored = 0
    for record in predictions:
        field_scores = _field_scores(record)
        for name, rec in (record.get("fields") or {}).items():
            if rec.get("outcome") not in _SCORED_OUTCOMES:
                continue
            n_scored += 1
            score = field_scores.get(name)
            if score is None:
                continue
            scores.append(score)
            labels.append(rec.get("outcome") == "correct")
    return scores, labels, n_scored


# ---------------------------------------------------------------------------
# Paired comparison
# ---------------------------------------------------------------------------


def mcnemar_exact_p(b: int, c: int) -> float | None:
    """Two-sided exact McNemar p-value for discordant counts ``b`` and ``c``."""
    n = b + c
    if n == 0:
        return None
    k = min(b, c)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / (2**n)
    return min(1.0, 2.0 * tail)


def compare_runs(
    run_a: list[dict[str, Any]],
    run_b: list[dict[str, Any]],
    *,
    label_a: str = "a",
    label_b: str = "b",
    n_resamples: int = DEFAULT_BOOTSTRAP_RESAMPLES,
    seed: int = DEFAULT_BOOTSTRAP_SEED,
    confidence_level: float = 0.95,
) -> dict[str, Any]:
    """Paired document-level comparison of two runs on the same documents.

    Resamples documents (the paired unit) and computes the difference in
    exact-match rate ``a - b`` per replicate. Also reports the exact McNemar
    test over documents where the two runs disagree.
    """
    ids_a = [r.get("document_id") for r in run_a]
    ids_b = [r.get("document_id") for r in run_b]
    if len(set(ids_a)) != len(ids_a) or len(set(ids_b)) != len(ids_b):
        raise ValueError("duplicate document ids in a run")
    if set(ids_a) != set(ids_b):
        missing_a = sorted(set(ids_b) - set(ids_a))
        missing_b = sorted(set(ids_a) - set(ids_b))
        raise ValueError(
            "paired comparison requires identical document sets: "
            f"missing from {label_a}={missing_a[:5]}, missing from {label_b}={missing_b[:5]}"
        )
    by_id_a = {r["document_id"]: r for r in run_a}
    by_id_b = {r["document_id"]: r for r in run_b}
    ids = sorted(by_id_a)

    paired = [
        (by_id_a[i].get("exact_match"), by_id_b[i].get("exact_match")) for i in ids
    ]
    usable = [(a, b) for a, b in paired if a is not None and b is not None]
    if not usable:
        return {
            "available": False,
            "reason": "no document is scoreable in both runs",
            "document_ids": {"a": label_a, "b": label_b},
        }
    point_a = sum(1 for a, _ in usable if a) / len(usable)
    point_b = sum(1 for _, b in usable if b) / len(usable)
    diff_point = point_a - point_b

    rng = random.Random(seed)
    replicates: list[float] = []
    for _ in range(n_resamples):
        sample = [usable[rng.randrange(len(usable))] for _ in range(len(usable))]
        ra = sum(1 for a, _ in sample if a) / len(sample)
        rb = sum(1 for _, b in sample if b) / len(sample)
        replicates.append(ra - rb)
    replicates.sort()
    alpha = (1.0 - confidence_level) / 2.0
    below = sum(1 for d in replicates if d <= 0.0)
    above = sum(1 for d in replicates if d >= 0.0)
    p_boot = min(1.0, 2.0 * min(below, above) / len(replicates))

    # Exact McNemar on documents where the runs disagree.
    a_only = sum(1 for a, b in usable if a and not b)
    b_only = sum(1 for a, b in usable if b and not a)

    return {
        "available": True,
        "document_ids": {"a": label_a, "b": label_b},
        "n_paired_documents": len(usable),
        "exact_match_rate": {"a": round(point_a, 6), "b": round(point_b, 6)},
        "difference_a_minus_b": {
            "point": round(diff_point, 6),
            "ci_low": round(_percentile(replicates, alpha), 6),
            "ci_high": round(_percentile(replicates, 1.0 - alpha), 6),
            "n_resamples": len(replicates),
        },
        "tests": {
            "bootstrap": {
                "method": (
                    "paired document-level percentile bootstrap of the "
                    "exact-match-rate difference (two-sided)"
                ),
                "p_value": round(p_boot, 6),
            },
            "mcnemar_exact": {
                "method": "exact McNemar test on discordant document pairs (two-sided)",
                "a_only": a_only,
                "b_only": b_only,
                "p_value": (
                    None if mcnemar_exact_p(a_only, b_only) is None
                    else round(mcnemar_exact_p(a_only, b_only), 6)
                ),
            },
        },
        "seed": seed,
        "confidence_level": confidence_level,
    }


# ---------------------------------------------------------------------------
# Aggregated report
# ---------------------------------------------------------------------------


def compute_statistics(
    predictions: list[dict[str, Any]],
    *,
    n_resamples: int = DEFAULT_BOOTSTRAP_RESAMPLES,
    seed: int = DEFAULT_BOOTSTRAP_SEED,
    confidence_level: float = 0.95,
    n_reliability_bins: int = 10,
) -> dict[str, Any]:
    """All statistics for one run, JSON-serializable and deterministic."""
    scores, labels, n_scored = _score_observations(predictions)
    field_stats: dict[str, Any] = {}
    for field in sorted({name for r in predictions for name in (r.get("fields") or {})}):
        f_scores: list[float] = []
        f_labels: list[bool] = []
        for record in predictions:
            rec = (record.get("fields") or {}).get(field)
            if rec is None or rec.get("outcome") not in _SCORED_OUTCOMES:
                continue
            score = _field_scores(record).get(field)
            if score is None:
                continue
            f_scores.append(score)
            f_labels.append(rec.get("outcome") == "correct")
        n_pos = sum(1 for v in f_labels if v)
        n_neg = len(f_labels) - n_pos
        auc = auroc(f_scores, f_labels)
        ap = average_precision(f_scores, f_labels)
        field_stats[field] = {
            "n_scored_with_score": len(f_scores),
            "n_positive": n_pos,
            "n_negative": n_neg,
            "auroc": None if auc is None else round(auc, 6),
            "average_precision": None if ap is None else round(ap, 6),
            "auroc_reason": (
                None
                if auc is not None
                else "AUROC is undefined with only one observed class"
            ),
            "average_precision_reason": (
                None
                if ap is not None
                else "average precision is undefined without positive fields"
            ),
        }

    has_scores = bool(scores)
    correctness: dict[str, Any] = {
        "available": has_scores,
        "score_source": "ocr_confidence" if has_scores else None,
        "score_note": (
            "OCR engine text confidence, used as a correctness predictor here; "
            "it is not a calibrated correctness probability."
            if has_scores
            else "no field carried a correctness score (the rule-based backend "
            "produces none, and no OCR confidence was recorded)"
        ),
        "n_scored_fields": n_scored,
        "n_with_score": len(scores),
    }
    if has_scores:
        overall_auc = auroc(scores, labels)
        overall_ap = average_precision(scores, labels)
        rel = reliability_bins(scores, labels, n_bins=n_reliability_bins)
        correctness.update(
            {
                "overall": {
                    "auroc": None if overall_auc is None else round(overall_auc, 6),
                    "average_precision": (
                        None if overall_ap is None else round(overall_ap, 6)
                    ),
                    "brier": rel["brier"],
                    "ece": rel["ece"],
                    "n": rel["n"],
                },
                "fields": field_stats,
                "reliability_bins": rel["bins"],
                "risk_coverage": risk_coverage_curve(scores, labels),
            }
        )

    return {
        "schema_version": STATISTICS_SCHEMA_VERSION,
        "bootstrap": {
            "n_resamples": n_resamples,
            "seed": seed,
            "confidence_level": confidence_level,
            "unit": "document",
            "documents": bootstrap_document_metrics(
                predictions,
                n_resamples=n_resamples,
                seed=seed,
                confidence_level=confidence_level,
            ),
            "fields": bootstrap_field_metrics(
                predictions,
                n_resamples=n_resamples,
                seed=seed,
                confidence_level=confidence_level,
            ),
        },
        "correctness_prediction": correctness,
    }

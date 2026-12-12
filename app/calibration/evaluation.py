"""Reliability-model evaluation: metrics, bootstrap intervals, and metadata.

Rules:

- Rows are grouped by document. The bootstrap resamples whole documents and
  pools their field rows, so fields from one receipt are never treated as
  independent observations.
- A metric that is undefined in a replicate (e.g. AUROC with one class) is
  skipped, and the number of usable replicates is reported.
- Every reported number is computed from prediction artifacts; the metadata
  blocks record which files and splits produced it.
"""

from __future__ import annotations

import hashlib
import math
import random
from collections.abc import Callable
from pathlib import Path
from typing import Any

from app.calibration.metrics import brier, coverage_risk, ece, reliability_bins
from app.evaluation.statistics import auroc

__all__ = [
    "bootstrap_difference",
    "bootstrap_metric",
    "bootstrap_metric_ci",
    "evaluate_scores",
    "prediction_sha256",
]

DEFAULT_BOOTSTRAP_RESAMPLES = 2000
DEFAULT_BOOTSTRAP_SEED = 20261212


def _percentile(values: list[float], q: float) -> float:
    values = sorted(values)
    if len(values) == 1:
        return values[0]
    pos = (len(values) - 1) * q
    lo, hi = math.floor(pos), math.ceil(pos)
    if lo == hi:
        return values[lo]
    return values[lo] * (1 - (pos - lo)) + values[hi] * (pos - lo)


def _ci(values: list[float], level: float) -> dict[str, Any]:
    alpha = (1 - level) / 2
    return {
        "ci_low": round(_percentile(values, alpha), 6),
        "ci_high": round(_percentile(values, 1 - alpha), 6),
        "n_usable_resamples": len(values),
    }


def bootstrap_difference(
    doc_ids: list[str],
    scores_a: list[float],
    scores_b: list[float],
    labels: list[int],
    metric: Callable[[list[float], list[int]], float | None],
    *,
    point_a: float | None,
    point_b: float | None,
    n_resamples: int = DEFAULT_BOOTSTRAP_RESAMPLES,
    seed: int = DEFAULT_BOOTSTRAP_SEED,
    level: float = 0.95,
) -> dict[str, Any]:
    """Paired document bootstrap of ``metric(a) - metric(b)``.

    Both scores come from the same documents, so each replicate evaluates
    both models on the same resampled document set.
    """
    if not (len(doc_ids) == len(scores_a) == len(scores_b) == len(labels)):
        raise ValueError("doc_ids, both score lists and labels must have equal length")
    groups: dict[str, list[int]] = {}
    for i, doc in enumerate(doc_ids):
        groups.setdefault(doc, []).append(i)
    docs = sorted(groups)
    rng = random.Random(seed)
    diffs: list[float] = []
    for _ in range(n_resamples):
        sample = [docs[rng.randrange(len(docs))] for _ in range(len(docs))]
        idx = [i for doc in sample for i in groups[doc]]
        y = [labels[i] for i in idx]
        a = metric([scores_a[i] for i in idx], y)
        b = metric([scores_b[i] for i in idx], y)
        if a is not None and b is not None and math.isfinite(a) and math.isfinite(b):
            diffs.append(float(a) - float(b))
    point = (
        None if point_a is None or point_b is None else round(point_a - point_b, 6)
    )
    out: dict[str, Any] = {"point": point, "a": point_a, "b": point_b}
    if diffs:
        out.update(_ci(diffs, level))
        below = sum(1 for d in diffs if d <= 0)
        above = sum(1 for d in diffs if d >= 0)
        out["p_two_sided"] = round(min(1.0, 2.0 * min(below, above) / len(diffs)), 6)
        out["method"] = (
            "paired document-level percentile bootstrap of the metric "
            "difference (two-sided)"
        )
    else:
        out.update(
            {
                "ci_low": None,
                "ci_high": None,
                "n_usable_resamples": 0,
                "p_two_sided": None,
                "reason": "difference undefined in every replicate",
            }
        )
    return out


def bootstrap_metric_ci(
    doc_ids: list[str],
    scores: list[float],
    labels: list[int],
    metric: Callable[[list[float], list[int]], float | None],
    *,
    point: float | None,
    n_resamples: int = DEFAULT_BOOTSTRAP_RESAMPLES,
    seed: int = DEFAULT_BOOTSTRAP_SEED,
    level: float = 0.95,
) -> dict[str, Any]:
    """Percentile CI for one metric, resampling documents with replacement."""
    if not (len(doc_ids) == len(scores) == len(labels)):
        raise ValueError("doc_ids, scores and labels must have equal length")
    groups: dict[str, list[int]] = {}
    for i, doc in enumerate(doc_ids):
        groups.setdefault(doc, []).append(i)
    docs = sorted(groups)
    if not docs:
        return {
            "point": point,
            "ci_low": None,
            "ci_high": None,
            "n_usable_resamples": 0,
            "reason": "no rows",
        }
    rng = random.Random(seed)
    replicates: list[float] = []
    for _ in range(n_resamples):
        sample = [docs[rng.randrange(len(docs))] for _ in range(len(docs))]
        idx = [i for doc in sample for i in groups[doc]]
        value = metric([scores[i] for i in idx], [labels[i] for i in idx])
        if value is not None and math.isfinite(value):
            replicates.append(float(value))
    out: dict[str, Any] = {"point": None if point is None else round(point, 6)}
    if replicates:
        out.update(_ci(replicates, level))
    else:
        out.update(
            {
                "ci_low": None,
                "ci_high": None,
                "n_usable_resamples": 0,
                "reason": "metric undefined in every replicate",
            }
        )
    return out


def average_precision(scores: list[float], labels: list[int]) -> float | None:
    """Step-wise AP (precision at each positive), matching the report's method."""
    if not labels or not any(labels):
        return None
    order = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)
    tp = 0
    total = 0.0
    for rank, i in enumerate(order, start=1):
        if labels[i]:
            tp += 1
            total += tp / rank
    return total / sum(labels)


def evaluate_scores(
    scores: list[float],
    labels: list[int],
    *,
    bins: int = 10,
    coverage_levels: tuple[float, ...] = (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0),
) -> dict[str, Any]:
    """Point metrics, reliability bins, and a risk-coverage grid."""
    if not scores:
        return {
            "n": 0,
            "brier": None,
            "ece10": None,
            "auroc": None,
            "average_precision": None,
            "reliability_bins": [],
            "risk_coverage": [],
            "reason": "no rows",
        }
    rel = reliability_bins(scores, labels, bins=bins)
    curve = coverage_risk(scores, labels)
    grid = []
    for coverage in coverage_levels:
        k = max(1, round(coverage * len(scores)))
        point = curve[k - 1]
        grid.append(
            {
                "coverage": round(k / len(scores), 6),
                "n_accepted": k,
                "accuracy": round(1 - point["risk"], 6),
            }
        )
    return {
        "n": len(scores),
        "base_rate": round(sum(labels) / len(labels), 6),
        "brier": round(brier(scores, labels), 6),
        "ece10": round(ece(scores, labels, bins=bins), 6),
        "auroc": None if auroc(scores, labels) is None else round(auroc(scores, labels), 6),
        "average_precision": (
            None if average_precision(scores, labels) is None
            else round(average_precision(scores, labels), 6)
        ),
        "reliability_bins": rel,
        "risk_coverage": grid,
    }


def bootstrap_metric(
    doc_ids: list[str],
    scores: list[float],
    labels: list[int],
    *,
    n_resamples: int = DEFAULT_BOOTSTRAP_RESAMPLES,
    seed: int = DEFAULT_BOOTSTRAP_SEED,
    level: float = 0.95,
) -> dict[str, Any]:
    """CIs for all headline metrics plus the point estimates."""
    point = evaluate_scores(scores, labels)
    metrics: dict[str, Callable[[list[float], list[int]], float | None]] = {
        "brier": brier,
        "ece10": lambda s, y: ece(s, y, bins=10),
        "auroc": auroc,
        "average_precision": average_precision,
    }
    out: dict[str, Any] = {"point": point}
    for name, fn in metrics.items():
        out[name] = bootstrap_metric_ci(
            doc_ids,
            scores,
            labels,
            fn,
            point=point.get(name),
            n_resamples=n_resamples,
            seed=seed,
            level=level,
        )
    return out


def prediction_sha256(paths: list[Path] | tuple[Path, ...]) -> list[dict[str, Any]]:
    """File name and SHA-256 for each predictions artifact used."""
    out = []
    for path in paths:
        digest = hashlib.sha256(Path(path).read_bytes()).hexdigest()
        out.append({"path": str(Path(path)), "sha256": digest})
    return out

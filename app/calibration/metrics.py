"""Calibration and selective-prediction metrics. Small, hand-testable, no deps.

Conventions (documented, since numbers are meaningless without them):
- ECE: equal-width bins (default 10) over [0,1], weighted by bin count,
  |mean score - mean label| per bin. Equal-width, not equal-mass.
- Coverage-risk: accept items in descending score order; coverage = fraction
  accepted; risk = error rate among accepted.
"""

from __future__ import annotations

from typing import Any


def brier(scores: list[float], y: list[int]) -> float:
    _check(scores, y)
    return sum((s - label) ** 2 for s, label in zip(scores, y, strict=True)) / len(scores)


def reliability_bins(
    scores: list[float], y: list[int], bins: int = 10
) -> list[dict[str, Any]]:
    _check(scores, y)
    out = []
    for b in range(bins):
        lo, hi = b / bins, (b + 1) / bins
        idx = [
            i for i, s in enumerate(scores)
            if (lo <= s < hi or (b == bins - 1 and s == 1.0))
        ]
        out.append(
            {
                "bin": b,
                "lo": lo,
                "hi": hi,
                "n": len(idx),
                "mean_score": (sum(scores[i] for i in idx) / len(idx)) if idx else None,
                "mean_label": (sum(y[i] for i in idx) / len(idx)) if idx else None,
            }
        )
    return out


def ece(scores: list[float], y: list[int], bins: int = 10) -> float:
    total = len(scores)
    err = 0.0
    for b in reliability_bins(scores, y, bins):
        if b["n"]:
            err += b["n"] / total * abs(b["mean_score"] - b["mean_label"])
    return err


def coverage_risk(scores: list[float], y: list[int]) -> list[dict[str, Any]]:
    """Risk (error rate) among the top-k scored items, for every k."""
    _check(scores, y)
    order = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)
    out, errors = [], 0
    for k, i in enumerate(order, start=1):
        errors += 1 - y[i]
        out.append({"coverage": k / len(scores), "risk": errors / k, "n": k})
    return out


def risk_at_coverage(scores: list[float], y: list[int], coverage: float) -> dict[str, Any] | None:
    curve = coverage_risk(scores, y)
    k = int(round(coverage * len(scores)))
    if k < 1 or k > len(curve):
        return None
    point = curve[k - 1]
    return {**point, "precision": 1.0 - point["risk"]}


def pr_points(scores: list[float], y: list[int]) -> list[dict[str, Any]]:
    order = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)
    tp = fp = 0
    out = []
    for i in order:
        if y[i]:
            tp += 1
        else:
            fp += 1
        out.append(
            {
                "precision": tp / (tp + fp),
                "recall": tp / sum(y) if sum(y) else None,
                "score": scores[i],
            }
        )
    return out


def _check(scores: list[float], y: list[int]) -> None:
    if len(scores) != len(y):
        raise ValueError("scores/labels length mismatch")
    if not scores:
        raise ValueError("empty input")
    for s in scores:
        if not (0.0 <= s <= 1.0):
            raise ValueError(f"score out of [0,1]: {s}")
    for label in y:
        if label not in (0, 1):
            raise ValueError(f"label must be 0/1, got {label!r}")

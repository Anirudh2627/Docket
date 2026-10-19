"""Threshold selection on calibration data.

For each field: pick the LOWEST threshold on a fixed grid whose precision
among accepted values meets the target (max coverage subject to the
constraint). If no threshold reaches the target, say so explicitly and keep
the highest grid point — an unreachable target is a finding, not something
to paper over with a lower bar.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

GRID: tuple[float, ...] = tuple(round(0.05 + i * 0.01, 2) for i in range(95))  # 0.05..0.99


@dataclass
class ThresholdSelection:
    threshold: float
    target_precision: float
    precision_at_threshold: float | None
    n_accepted: int
    target_unreachable: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "threshold": self.threshold,
            "target_precision": self.target_precision,
            "precision_at_threshold": self.precision_at_threshold,
            "n_accepted": self.n_accepted,
            "target_unreachable": self.target_unreachable,
        }


def select_threshold(
    scores: list[float],
    labels: list[int],
    target_precision: float,
    *,
    min_accepted: int = 5,
    grid: tuple[float, ...] = GRID,
) -> ThresholdSelection:
    """Lowest threshold with precision >= target and >= min_accepted items."""
    if len(scores) != len(labels):
        raise ValueError("scores/labels length mismatch")
    if not (0.0 < target_precision <= 1.0):
        raise ValueError("target_precision must be in (0, 1]")

    pairs = list(zip(scores, labels, strict=True))
    stats: dict[float, tuple[int, float]] = {}
    for t in grid:
        acc = [y for s, y in pairs if s >= t]
        if acc:
            stats[t] = (len(acc), sum(acc) / len(acc))

    for t in grid:
        n, prec = stats.get(t, (0, 0.0))
        if n >= min_accepted and prec >= target_precision:
            return ThresholdSelection(t, target_precision, prec, n, False)

    # target unreachable: keep the most precise operating point (strictest
    # threshold on ties) and flag it — an unreachable target is a finding.
    if not stats:
        return ThresholdSelection(grid[-1], target_precision, None, 0, True)
    best_prec = max(prec for _, prec in stats.values())
    t_best = max(t for t, (_, prec) in stats.items() if prec == best_prec)
    n, prec = stats[t_best]
    return ThresholdSelection(t_best, target_precision, prec, n, True)


def select_field_thresholds(
    rows: list[tuple[str, float, int]],
    target_precision: float,
    *,
    min_accepted: int = 5,
) -> dict[str, ThresholdSelection]:
    """rows: (field_name, score, label). Returns per-field selections plus a
    pooled 'default' entry."""
    by_field: dict[str, tuple[list[float], list[int]]] = {}
    for name, score, label in rows:
        s, y = by_field.setdefault(name, ([], []))
        s.append(score)
        y.append(label)
    out = {
        name: select_threshold(s, y, target_precision, min_accepted=min_accepted)
        for name, (s, y) in sorted(by_field.items())
    }
    all_s = [r[1] for r in rows]
    all_y = [r[2] for r in rows]
    out["default"] = select_threshold(all_s, all_y, target_precision, min_accepted=min_accepted)
    return out

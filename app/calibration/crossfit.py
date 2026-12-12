"""Document-level cross-fitting for probability calibration.

Why this exists: fitting a calibrator on the calibration split and then
scoring the same rows with it is optimistic. The calibrator has seen each
row's label. To measure calibration honestly, split the calibration
documents into folds. For every fold, fit the calibrator on the OTHER folds
and score the held-out fold. No document is ever scored by a calibrator
fitted on its own label.

All rows of one document stay in one fold: fields of a receipt are
dependent, and cross-fitting must respect the same clustering as the
bootstrap used for intervals.

The calibration split is used ONLY here (and for the final deployment
calibrator). It never trains the base estimator.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass
from typing import Any

from app.calibration.estimator import ReliabilityModel

DEFAULT_FOLDS = 5
DEFAULT_SEED = 20261212
TEMPERATURE_GRID: tuple[float, ...] = tuple(round(0.05 * i, 2) for i in range(1, 61))


@dataclass
class FoldAssignment:
    doc_to_fold: dict[str, int]
    fold_documents: dict[int, list[str]]

    def to_dict(self) -> dict[str, Any]:
        return {
            "n_folds": len(self.fold_documents),
            "fold_sizes": {str(k): len(v) for k, v in sorted(self.fold_documents.items())},
            "document_folds_sha256": _assignment_hash(self.doc_to_fold),
        }


def _assignment_hash(doc_to_fold: dict[str, int]) -> str:
    import hashlib

    payload = "\n".join(f"{k}:{doc_to_fold[k]}" for k in sorted(doc_to_fold))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def assign_folds(
    doc_ids: list[str], n_folds: int = DEFAULT_FOLDS, seed: int = DEFAULT_SEED
) -> FoldAssignment:
    if n_folds < 2:
        raise ValueError("cross-fitting needs at least 2 folds")
    unique = sorted(set(doc_ids))
    if len(unique) < n_folds:
        raise ValueError(
            f"cannot make {n_folds} folds from {len(unique)} documents"
        )
    rng = random.Random(seed)
    shuffled = list(unique)
    rng.shuffle(shuffled)
    doc_to_fold = {doc: i % n_folds for i, doc in enumerate(shuffled)}
    fold_documents: dict[int, list[str]] = {k: [] for k in range(n_folds)}
    for doc in sorted(doc_to_fold):
        fold_documents[doc_to_fold[doc]].append(doc)
    return FoldAssignment(doc_to_fold, fold_documents)


def temperature_nll(logits: list[float], labels: list[int], temperature: float) -> float:
    eps = 1e-12
    total = 0.0
    for z, y in zip(logits, labels, strict=True):
        p = 1.0 / (1.0 + math.exp(-max(-35.0, min(35.0, z / temperature))))
        p = min(max(p, eps), 1.0 - eps)
        total += -(y * math.log(p) + (1 - y) * math.log(1 - p))
    return total / max(len(logits), 1)


def fit_temperature(
    logits: list[float],
    labels: list[int],
    grid: tuple[float, ...] = TEMPERATURE_GRID,
) -> float:
    """Grid-search the temperature with the lowest NLL (ties keep T=1.0)."""
    if len(logits) != len(labels):
        raise ValueError("logits/labels length mismatch")
    if not logits:
        raise ValueError("no rows to fit a temperature on")
    best_t = 1.0
    best = temperature_nll(logits, labels, 1.0)
    for t in grid:
        nll = temperature_nll(logits, labels, t)
        if nll < best - 1e-12:
            best_t, best = t, nll
    return round(best_t, 3)


def cross_fitted_probabilities(
    model: ReliabilityModel,
    rows: list[dict[str, float]],
    labels: list[int],
    doc_ids: list[str],
    *,
    n_folds: int = DEFAULT_FOLDS,
    seed: int = DEFAULT_SEED,
) -> tuple[list[float], dict[str, Any]]:
    """Out-of-fold calibrated probabilities for every calibration row.

    The calibrator that scores a fold is fitted only on the other folds'
    labels. Fold membership is by document, so no document's rows are split.
    """
    if not (len(rows) == len(labels) == len(doc_ids)):
        raise ValueError("rows/labels/doc_ids length mismatch")
    folds = assign_folds(doc_ids, n_folds=n_folds, seed=seed)
    logits = [model.raw_logit(r) for r in rows]
    scores = [0.0] * len(rows)
    per_fold: dict[str, Any] = {}
    for k in range(n_folds):
        held_out = [i for i, d in enumerate(doc_ids) if folds.doc_to_fold[d] == k]
        fit_idx = [i for i, d in enumerate(doc_ids) if folds.doc_to_fold[d] != k]
        if not held_out or not fit_idx:
            raise ValueError(f"fold {k} is empty")
        t = fit_temperature([logits[i] for i in fit_idx], [labels[i] for i in fit_idx])
        for i in held_out:
            scores[i] = model.score_with_temperature(rows[i], t)
        per_fold[str(k)] = {
            "temperature": t,
            "n_fit_rows": len(fit_idx),
            "n_fit_documents": len({doc_ids[i] for i in fit_idx}),
            "n_held_out_rows": len(held_out),
            "n_held_out_documents": len({doc_ids[i] for i in held_out}),
        }
    info = {
        "method": "document-level K-fold cross-fitting of temperature scaling",
        "n_folds": n_folds,
        "seed": seed,
        "folds": per_fold,
        "assignment": folds.to_dict(),
    }
    return scores, info

"""Paired, field-level comparison of two extraction runs.

The unit of resampling is the DOCUMENT, never the field: fields of one
document share OCR, layout, and annotation quality, so treating them as
independent would understate uncertainty. Each bootstrap replicate draws
whole documents with replacement, then recomputes pooled field outcomes.

Metrics per field (same definitions as app.evaluation.metrics):
- accuracy: (correct + correctly-absent) / scored
- precision: correct / (correct + incorrect + false_positive)
- recall: correct / (correct + incorrect + missed)
- f1: harmonic mean of precision and recall
- coverage: values produced / values whose GT exists
  = (correct + incorrect) / (correct + incorrect + missed)

A metric whose denominator is zero is reported as null, with a note. A test
is only reported as a p-value when its null distribution is defined; for a
metric that is not a per-document binary outcome, the paired bootstrap is
the only available test and is labelled as such.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass
from typing import Any

FIELDS: tuple[str, ...] = (
    "supplier_name",
    "supplier_address",
    "document_date",
    "total",
)
METRICS: tuple[str, ...] = ("accuracy", "precision", "recall", "f1", "coverage")
BAD = {"incorrect", "missed", "false_positive"}
UNSCORED = {"skipped", "gt_unparseable", None}


@dataclass
class FieldCounts:
    correct: int = 0
    incorrect: int = 0
    missed: int = 0
    false_positive: int = 0
    correct_absent: int = 0
    unscored: int = 0

    @property
    def scored(self) -> int:
        return (
            self.correct
            + self.incorrect
            + self.missed
            + self.false_positive
            + self.correct_absent
        )

    def add(self, outcome: str | None) -> None:
        if outcome in UNSCORED:
            self.unscored += 1
        elif outcome == "correct":
            self.correct += 1
        elif outcome == "missed":
            self.missed += 1
        elif outcome == "false_positive":
            self.false_positive += 1
        elif outcome == "correct_absent":
            self.correct_absent += 1
        elif outcome == "incorrect":
            self.incorrect += 1
        else:  # unknown outcome strings must not be silently dropped
            raise ValueError(f"unknown field outcome: {outcome!r}")

    def metric(self, name: str) -> float | None:
        if name == "accuracy":
            return _ratio(self.correct + self.correct_absent, self.scored)
        if name == "precision":
            return _ratio(self.correct, self.correct + self.incorrect + self.false_positive)
        if name == "recall":
            return _ratio(self.correct, self.correct + self.incorrect + self.missed)
        if name == "coverage":
            return _ratio(self.correct + self.incorrect,
                          self.correct + self.incorrect + self.missed)
        if name == "f1":
            p = self.metric("precision")
            r = self.metric("recall")
            if p is None or r is None or p + r == 0:
                return None
            return 2 * p * r / (p + r)
        raise ValueError(f"unknown metric {name!r}")


def _ratio(num: int, den: int) -> float | None:
    return num / den if den else None


def counts_for(field: str, records: list[dict[str, Any]]) -> FieldCounts:
    counts = FieldCounts()
    for rec in records:
        counts.add((rec.get("fields") or {}).get(field, {}).get("outcome"))
    return counts


def doc_is_field_correct(rec: dict[str, Any], field: str) -> bool:
    outcome = (rec.get("fields") or {}).get(field, {}).get("outcome")
    if outcome in UNSCORED:
        raise ValueError("document has no scoreable outcome for this field")
    return outcome in {"correct", "correct_absent"}


def mcnemar_exact(b: int, c: int) -> float | None:
    """Two-sided exact McNemar p-value for discordant counts b and c."""
    n = b + c
    if n == 0:
        return None
    k = min(b, c)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / (2 ** n)
    return min(1.0, 2 * tail)


def bootstrap_field_metrics(
    records_a: list[dict[str, Any]],
    records_b: list[dict[str, Any]],
    *,
    field: str,
    resamples: int = 2000,
    seed: int = 20261212,
) -> dict[str, Any]:
    if len(records_a) != len(records_b):
        raise ValueError("runs cover different numbers of documents")
    ids_a = [r["document_id"] for r in records_a]
    ids_b = [r["document_id"] for r in records_b]
    if ids_a != ids_b:
        raise ValueError("runs are not aligned on the same documents")

    n = len(records_a)
    rng = random.Random(seed)
    diffs: dict[str, list[float]] = {m: [] for m in METRICS}
    usable: dict[str, int] = {m: 0 for m in METRICS}
    for _ in range(resamples):
        sample = [rng.randrange(n) for _ in range(n)]
        ca, cb = FieldCounts(), FieldCounts()
        for i in sample:
            ca.add((records_a[i].get("fields") or {}).get(field, {}).get("outcome"))
            cb.add((records_b[i].get("fields") or {}).get(field, {}).get("outcome"))
        for metric in METRICS:
            va, vb = ca.metric(metric), cb.metric(metric)
            if va is None or vb is None:
                continue
            diffs[metric].append(va - vb)
            usable[metric] += 1

    counts_a, counts_b = counts_for(field, records_a), counts_for(field, records_b)
    out: dict[str, Any] = {"field": field, "n_documents": n, "metrics": {}}
    for metric in METRICS:
        a, b = counts_a.metric(metric), counts_b.metric(metric)
        series = sorted(diffs[metric])
        entry: dict[str, Any] = {
            "a": a,
            "b": b,
            "difference": None if a is None or b is None else a - b,
            "ci_low": None,
            "ci_high": None,
            "p_bootstrap_two_sided": None,
            "test": "paired document-level bootstrap",
            "n_usable_resamples": usable[metric],
            "note": None,
        }
        if series and entry["difference"] is not None:
            lo = int(0.025 * (len(series) - 1))
            hi = int(0.975 * (len(series) - 1))
            entry["ci_low"], entry["ci_high"] = series[lo], series[hi]
            le = sum(1 for d in series if d <= 0)
            ge = sum(1 for d in series if d >= 0)
            entry["p_bootstrap_two_sided"] = min(
                1.0, 2 * min(le + 1, ge + 1) / (len(series) + 1)
            )
        elif entry["difference"] is None:
            entry["note"] = "metric undefined (zero denominator) in at least one run"
        else:
            entry["note"] = "no replicate produced a defined metric for both runs"
        out["metrics"][metric] = entry

    # Exact McNemar is defined only for a per-document binary outcome. A
    # document without a scoreable outcome for this field in either run is
    # excluded from the paired test (and counted, never silently dropped).
    paired = []
    excluded = 0
    for ra, rb in zip(records_a, records_b, strict=True):
        oa = (ra.get("fields") or {}).get(field, {}).get("outcome")
        ob = (rb.get("fields") or {}).get(field, {}).get("outcome")
        if oa in UNSCORED or ob in UNSCORED:
            excluded += 1
            continue
        paired.append((doc_is_field_correct(ra, field), doc_is_field_correct(rb, field)))
    b = sum(1 for a_ok, b_ok in paired if a_ok and not b_ok)
    c = sum(1 for a_ok, b_ok in paired if b_ok and not a_ok)
    p = mcnemar_exact(b, c)
    out["mcnemar_accuracy"] = {
        "b": b,
        "c": c,
        "n_paired": len(paired),
        "n_excluded_unscored": excluded,
        "n_discordant": b + c,
        "p_two_sided": p,
        "test": "exact McNemar (field-level accuracy, documents paired)",
        "note": (
            "undefined: no discordant documents, so the test has no information"
            if p is None
            else ("underpowered: fewer than 10 discordant documents" if b + c < 10 else None)
        ),
    }
    return out


def compare_runs_field_level(
    records_a: list[dict[str, Any]],
    records_b: list[dict[str, Any]],
    *,
    resamples: int = 2000,
    seed: int = 20261212,
    fields: tuple[str, ...] = FIELDS,
) -> dict[str, Any]:
    return {
        "seed": seed,
        "resamples": resamples,
        "unit": "document (clustered bootstrap)",
        "n_documents": len(records_a),
        "fields": {
            field: bootstrap_field_metrics(
                records_a, records_b, field=field, resamples=resamples, seed=seed
            )
            for field in fields
        },
    }

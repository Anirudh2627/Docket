from __future__ import annotations

import json

import pytest

from app.evaluation.field_comparison import (
    FieldCounts,
    bootstrap_field_metrics,
    compare_runs_field_level,
    counts_for,
    mcnemar_exact,
)


def rec(doc_id: str, field: str, outcome: str) -> dict:
    return {"document_id": doc_id, "fields": {field: {"outcome": outcome}}}


def test_field_counts_metric_definitions():
    c = FieldCounts(correct=6, incorrect=1, missed=2, false_positive=1, correct_absent=0)
    assert c.scored == 10
    assert c.metric("accuracy") == pytest.approx(0.6)
    assert c.metric("precision") == pytest.approx(6 / 8)
    assert c.metric("recall") == pytest.approx(6 / 9)
    assert c.metric("coverage") == pytest.approx(7 / 9)
    assert c.metric("f1") == pytest.approx(2 * (6 / 8) * (6 / 9) / ((6 / 8) + (6 / 9)))


def test_undefined_metric_is_none():
    c = FieldCounts(correct=0, missed=3)
    assert c.metric("precision") is None
    assert c.metric("f1") is None
    assert c.metric("recall") == 0.0


def test_unknown_outcome_raises():
    with pytest.raises(ValueError):
        FieldCounts().add("banana")


def test_mcnemar_exact_known_values():
    assert mcnemar_exact(0, 0) is None
    assert mcnemar_exact(5, 5) == 1.0
    assert mcnemar_exact(0, 6) == pytest.approx(2 / 64)


def test_bootstrap_is_deterministic_and_clustered():
    a = [rec(f"d{i}", "total", "correct") for i in range(20)]
    b = [rec(f"d{i}", "total", "incorrect") for i in range(20)]
    first = bootstrap_field_metrics(a, b, field="total", resamples=200, seed=7)
    second = bootstrap_field_metrics(a, b, field="total", resamples=200, seed=7)
    assert first == second
    assert first["metrics"]["accuracy"]["difference"] == 1.0
    assert first["metrics"]["accuracy"]["n_usable_resamples"] == 200
    assert first["mcnemar_accuracy"]["n_discordant"] == 20


def test_bootstrap_rejects_unaligned_runs():
    a = [rec("d1", "total", "correct")]
    b = [rec("d2", "total", "correct")]
    with pytest.raises(ValueError):
        bootstrap_field_metrics(a, b, field="total", resamples=10)


def test_p_value_is_never_above_one_when_all_differences_are_zero():
    records = [rec(f"d{i}", "total", "correct") for i in range(10)]
    out = bootstrap_field_metrics(records, records, field="total", resamples=100)
    for metric in out["metrics"].values():
        assert metric["p_bootstrap_two_sided"] == 1.0


def test_identical_runs_have_zero_difference():
    records = [
        rec(f"d{i}", "document_date", "correct" if i % 2 else "missed") for i in range(12)
    ]
    out = bootstrap_field_metrics(records, records, field="document_date", resamples=100)
    assert out["metrics"]["accuracy"]["difference"] == 0.0
    assert out["metrics"]["accuracy"]["ci_low"] == 0.0
    assert out["mcnemar_accuracy"]["p_two_sided"] is None
    assert "no discordant" in out["mcnemar_accuracy"]["note"]


def test_compare_runs_covers_all_fields():
    records = [rec(f"d{i}", "total", "correct") for i in range(5)]
    out = compare_runs_field_level(records, records, resamples=20)
    assert set(out["fields"]) == {
        "supplier_name",
        "supplier_address",
        "document_date",
        "total",
    }
    json.dumps(out)  # must be JSON-serializable for the artifact


def test_counts_for_skips_unscoreable():
    records = [rec("d1", "total", "skipped"), rec("d2", "total", "correct")]
    counts = counts_for("total", records)
    assert counts.scored == 1
    assert counts.unscored == 1

"""Statistical evaluation: ranking metrics, bootstrap, and paired tests."""

from __future__ import annotations

import pytest

from app.evaluation.statistics import (
    auroc,
    average_precision,
    bootstrap_document_metrics,
    bootstrap_field_metrics,
    compare_runs,
    compute_statistics,
    mcnemar_exact_p,
    reliability_bins,
    risk_coverage_curve,
)


def _record(
    doc_id: str,
    outcomes: dict[str, str],
    *,
    exact_match: bool | None = False,
    scores: dict[str, float] | None = None,
) -> dict[str, object]:
    scores = scores or {}
    inference_fields = {}
    for name, outcome in outcomes.items():
        if outcome in ("skipped", "gt_unparseable"):
            continue
        produced = outcome != "missed"
        inference_fields[name] = {
            "status": "validated" if produced else "missing",
            "value": "x" if produced else None,
            "evidence": {"ocr_confidence": scores.get(name)} if produced else None,
        }
    return {
        "document_id": doc_id,
        "exact_match": exact_match,
        "pipeline": {"status": "completed"},
        "inference": {"fields": inference_fields},
        "fields": {
            name: {"outcome": outcome}
            for name, outcome in outcomes.items()
        },
    }


class TestRankingMetrics:
    def test_auroc_perfect_separation(self) -> None:
        assert auroc([0.1, 0.4, 0.8, 0.9], [False, False, True, True]) == 1.0

    def test_auroc_reversed_separation(self) -> None:
        assert auroc([0.9, 0.8, 0.4, 0.1], [False, False, True, True]) == 0.0

    def test_auroc_ties_get_half_credit(self) -> None:
        assert auroc([0.5, 0.5], [True, False]) == 0.5

    def test_auroc_undefined_with_one_class(self) -> None:
        assert auroc([0.1, 0.2], [True, True]) is None

    def test_auroc_length_mismatch_raises(self) -> None:
        with pytest.raises(ValueError):
            auroc([0.1], [True, False])

    def test_average_precision_perfect_ranking(self) -> None:
        assert average_precision([0.9, 0.8, 0.2], [True, True, False]) == 1.0

    def test_average_precision_without_positives_is_none(self) -> None:
        assert average_precision([0.2, 0.3], [False, False]) is None


class TestReliabilityAndRisk:
    def test_reliability_bins_cover_all_samples(self) -> None:
        rel = reliability_bins([0.05, 0.15, 0.95], [False, False, True], n_bins=10)
        assert rel["n"] == 3
        assert sum(b["n"] for b in rel["bins"]) == 3
        assert rel["brier"] == pytest.approx((0.05**2 + 0.15**2 + 0.05**2) / 3, abs=1e-6)
        # ECE: each bin holds one sample; |0-0.05| + |0-0.15| + |1-0.95| over 3.
        assert rel["ece"] == pytest.approx((0.05 + 0.15 + 0.05) / 3, abs=1e-6)

    def test_empty_reliability_is_not_fabricated(self) -> None:
        rel = reliability_bins([], [], n_bins=4)
        assert rel["n"] == 0
        assert rel["brier"] is None
        assert rel["ece"] is None

    def test_risk_coverage_keeps_top_scores(self) -> None:
        curve = risk_coverage_curve(
            [0.9, 0.8, 0.2, 0.1], [True, False, False, False],
            coverage_levels=(0.25, 1.0),
        )
        assert curve[0] == {"coverage": 0.25, "n_kept": 1, "accuracy": 1.0}
        assert curve[1]["n_kept"] == 4
        assert curve[1]["accuracy"] == 0.25

    def test_risk_coverage_empty(self) -> None:
        assert risk_coverage_curve([], []) == []


class TestBootstrap:
    def test_document_bootstrap_is_deterministic(self) -> None:
        rows = [
            _record(f"d{i}", {"total": "correct" if i % 2 else "incorrect"},
                    exact_match=bool(i % 2))
            for i in range(10)
        ]
        a = bootstrap_document_metrics(rows, n_resamples=200, seed=7)
        b = bootstrap_document_metrics(rows, n_resamples=200, seed=7)
        assert a == b
        assert a["point"] == 0.5
        assert a["ci_low"] <= a["point"] <= a["ci_high"]

    def test_single_document_has_zero_width_interval(self) -> None:
        rows = [_record("d1", {"total": "correct"}, exact_match=True)]
        out = bootstrap_document_metrics(rows, n_resamples=50, seed=1)
        assert out["ci_low"] == out["ci_high"] == 1.0

    def test_unscoreable_documents_are_outside_the_denominator(self) -> None:
        rows = [
            _record("d1", {"total": "gt_unparseable"}, exact_match=None),
            _record("d2", {"total": "correct"}, exact_match=True),
        ]
        out = bootstrap_document_metrics(rows, n_resamples=50, seed=1)
        assert out["n_scored_documents"] == 1
        assert out["point"] == 1.0

    def test_field_bootstrap_excludes_unscored_outcomes(self) -> None:
        rows = [
            _record("d1", {"total": "correct", "document_date": "skipped"}),
            _record("d2", {"total": "missed", "document_date": "gt_unparseable"}),
            _record("d3", {"total": "incorrect"}),
        ]
        out = bootstrap_field_metrics(rows, n_resamples=100, seed=3)
        assert out["total"]["n_scored"] == 3
        # recall denominator includes incorrect fields: 1 of 3.
        assert out["total"]["recall"]["point"] == pytest.approx(1 / 3)
        assert out["total"]["precision"]["point"] == pytest.approx(1 / 2)
        assert out["total"]["coverage"] == pytest.approx(2 / 3)
        assert out["document_date"]["n_scored"] == 0
        assert out["document_date"]["accuracy"]["point"] is None
        assert out["document_date"]["accuracy"]["reason"]

    def test_false_positives_do_not_inflate_coverage(self) -> None:
        rows = [
            _record("d1", {"total": "correct"}),
            _record("d2", {"total": "false_positive"}),
            _record("d3", {"total": "missed"}),
        ]
        out = bootstrap_field_metrics(rows, n_resamples=50, seed=3)
        # One of two GT-present fields produced a value. The FP has no GT.
        assert out["total"]["coverage"] == pytest.approx(0.5)
        assert out["total"]["coverage"] <= 1.0

    def test_coverage_is_none_without_gt_present_fields(self) -> None:
        rows = [
            _record("d1", {"total": "false_positive"}),
            _record("d2", {"total": "correct_absent"}),
        ]
        out = bootstrap_field_metrics(rows, n_resamples=50, seed=3)
        assert out["total"]["coverage"] is None

    def test_empty_denominator_is_unavailable(self) -> None:
        out = bootstrap_document_metrics([], n_resamples=10, seed=1)
        assert out["point"] is None
        assert out["n_usable_resamples"] == 0


class TestPairedComparison:
    def test_identical_runs_show_no_difference(self) -> None:
        rows = [_record(f"d{i}", {"total": "correct"}, exact_match=True) for i in range(5)]
        out = compare_runs(rows, rows, n_resamples=200, seed=11)
        assert out["difference_a_minus_b"]["point"] == 0.0
        assert out["tests"]["bootstrap"]["p_value"] == 1.0
        assert out["tests"]["mcnemar_exact"]["p_value"] is None

    def test_different_document_sets_raise(self) -> None:
        a = [_record("d1", {"total": "correct"})]
        b = [_record("d2", {"total": "correct"})]
        with pytest.raises(ValueError, match="identical document sets"):
            compare_runs(a, b)

    def test_mcnemar_exact_p_values(self) -> None:
        assert mcnemar_exact_p(0, 5) == pytest.approx(0.0625)
        assert mcnemar_exact_p(2, 2) == 1.0
        assert mcnemar_exact_p(0, 0) is None


class TestComputeStatistics:
    def test_scores_enable_correctness_prediction(self) -> None:
        rows = [
            _record("d1", {"total": "correct"}, scores={"total": 0.9}),
            _record("d2", {"total": "incorrect"}, scores={"total": 0.2}),
            _record("d3", {"total": "missed", "document_date": "skipped"}),
        ]
        stats = compute_statistics(rows, n_resamples=100, seed=5)
        correctness = stats["correctness_prediction"]
        assert correctness["available"] is True
        assert correctness["score_source"] == "ocr_confidence"
        assert correctness["overall"]["auroc"] == 1.0
        assert correctness["fields"]["total"]["n_positive"] == 1
        assert correctness["fields"]["total"]["n_negative"] == 1
        assert len(correctness["reliability_bins"]) == 10
        assert stats["bootstrap"]["unit"] == "document"
        assert stats["bootstrap"]["seed"] == 5

    def test_no_scores_is_unavailable_with_reason(self) -> None:
        rows = [_record("d1", {"total": "correct"})]
        stats = compute_statistics(rows, n_resamples=50, seed=5)
        correctness = stats["correctness_prediction"]
        assert correctness["available"] is False
        assert correctness["score_note"]
        assert "reliability_bins" not in correctness

    def test_statistics_are_json_serializable_and_deterministic(self) -> None:
        import json

        rows = [
            _record(f"d{i}", {"total": "correct" if i % 3 else "incorrect"},
                    scores={"total": 0.9 if i % 3 else 0.1})
            for i in range(6)
        ]
        a = compute_statistics(rows, n_resamples=100, seed=9)
        b = compute_statistics(rows, n_resamples=100, seed=9)
        assert json.dumps(a, sort_keys=True) == json.dumps(b, sort_keys=True)

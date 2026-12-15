"""Unit tests for evidence and selective-automation metrics."""

from __future__ import annotations

from app.evaluation.evidence_metrics import (
    DocEval,
    FieldEval,
    risk_coverage_curve,
    summarize_evidence,
    summarize_selective,
)


def _f(
    name,
    outcome,
    *,
    status="validated",
    has_value=True,
    evidence=True,
    issues=(),
    gt_present=True,
    accepted=False,
):
    return FieldEval(
        field=name,
        outcome=outcome,
        pred_status=status,
        pred_has_value=has_value,
        evidence_found=evidence,
        source_type="ocr_assisted_vlm",
        issue_codes=tuple(issues),
        gt_present=gt_present,
        accepted=accepted,
        routing_decision="approve" if accepted else "review",
    )


def _docs():
    return [
        DocEval(
            document_id="d1",
            pipeline_status="completed",
            exact_match=False,
            routing_decision="human_review",
            fields={
                "total": _f("total", "correct", accepted=True),
                "subtotal": _f(
                    "subtotal",
                    "incorrect",
                    evidence=False,
                    accepted=True,
                ),
                "tax": _f(
                    "tax",
                    "incorrect",
                    status="needs_review",
                    evidence=False,
                ),
                "currency": _f(
                    "currency",
                    "gt_unparseable",
                    evidence=True,
                    accepted=True,
                ),
            },
        )
    ]


def test_evidence_rates_use_checked_and_produced_denominators():
    ev = summarize_evidence(_docs())
    assert ev["produced_fields"] == 4
    assert ev["evidence_checked_fields"] == 4
    assert ev["evidence_grounded_fields"] == 2
    assert ev["evidence_unsupported_fields"] == 2
    assert ev["evidence_match_rate"] == 0.5
    assert ev["unsupported_prediction_rate"] == 0.5


def test_selective_precision_excludes_unscoreable_gt():
    sel = summarize_selective(_docs())
    assert sel["accepted_fields"] == 2  # total + subtotal; GT-unparseable excluded
    assert sel["accepted_unscoreable_fields"] == 1
    assert sel["accepted_correct_fields"] == 1
    assert sel["accepted_field_precision"] == 0.5
    assert sel["accepted_field_error_rate"] == 0.5
    assert sel["unsupported_accepted_field_rate"] == 0.5
    assert sel["field_automation_coverage_of_produced"] == 0.5


def test_risk_coverage_is_monotonic_in_coverage():
    curve = risk_coverage_curve(_docs())
    coverages = [p["coverage"] for p in curve["points"]]
    assert coverages == sorted(coverages)
    assert curve["points"][-1]["coverage"] == 1.0
    assert curve["points"][-1]["risk"] == 0.5

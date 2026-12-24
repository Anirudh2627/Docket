from __future__ import annotations

import json

import pytest

from app.routing.partial import (
    automation_metrics,
    bootstrap_automation,
    target_check,
    verify_frozen_policy,
)
from app.routing.policy import (
    Decision,
    DocumentView,
    FieldDecision,
    FieldView,
    RoutingPolicy,
    RoutingResult,
    route,
)

BUSINESS = {
    "expected_fields": ("supplier_name", "total"),
    "mandatory_fields": ("total",),
}


def routed(doc_id, fields, decision=Decision.HUMAN_REVIEW):
    """fields: name -> (decision, score, outcome)."""
    result = RoutingResult(
        decision=decision,
        reasons=["test"],
        fields={
            name: FieldDecision(name, dec, score, 0.5, ["r"])
            for name, (dec, score, _outcome) in fields.items()
        },
    )
    rec = {
        "document_id": doc_id,
        "fields": {name: {"outcome": outcome}
                   for name, (_, _, outcome) in fields.items()},
    }
    return result, rec


def test_metrics_use_the_documented_denominators():
    entries = [
        routed("d1", {
            "supplier_name": ("approve", 0.9, "correct"),
            "total": ("approve", 0.9, "incorrect"),
        }, Decision.AUTO_APPROVE),
        routed("d2", {
            "supplier_name": ("review", 0.2, "missed"),
            "total": ("invalid_value", 0.4, "incorrect"),
        }),
        routed("d3", {
            "supplier_name": ("not_produced", None, "correct_absent"),
            "total": ("missing_required", None, "missed"),
        }),
    ]
    m = automation_metrics(
        entries,
        expected_fields=BUSINESS["expected_fields"],
        mandatory_fields=BUSINESS["mandatory_fields"],
    )
    f = m["fields"]
    assert f["expected"] == 5  # 4 GT-present + 1 absent name
    assert f["produced"] == 4  # approve x2, review, invalid; missing has no value
    assert f["accepted"] == 2
    assert f["accepted_correct"] == 1
    assert f["accepted_incorrect"] == 1
    assert f["accepted_precision"] == 0.5
    assert f["coverage_produced"] == pytest.approx(2 / 4)
    assert f["coverage_expected"] == pytest.approx(2 / 5)
    assert f["review_rate"] == pytest.approx(1 / 4)
    assert f["rejection_rate"] == pytest.approx(1 / 4)
    assert f["missing_field_rate"] == pytest.approx(1 / 5)
    assert m["documents"]["auto_approve"] == pytest.approx(1 / 3)
    assert m["documents"]["completion_rate"] == pytest.approx(2 / 3)
    assert m["documents"]["mandatory_satisfaction"] == pytest.approx(1 / 3)


def test_partial_automation_does_not_require_whole_document():
    entries = [
        routed("d1", {
            "supplier_name": ("approve", 0.9, "correct"),
            "total": ("review", 0.2, "correct"),
        })
    ]
    m = automation_metrics(
        entries,
        expected_fields=BUSINESS["expected_fields"],
        mandatory_fields=BUSINESS["mandatory_fields"],
    )
    assert m["fields"]["accepted"] == 1  # supplier_name accepted anyway
    assert m["documents"]["auto_approve"] == 0.0
    assert m["documents"]["mandatory_satisfaction"] == 0.0


def test_threshold_boundary_approves_at_equality():
    view = DocumentView(
        fields={
            "total": FieldView(
                status="extracted", score=0.62, has_value=True, evidence_found=True
            )
        }
    )
    policy = RoutingPolicy(
        field_thresholds={"default": 0.62},
        required_fields=("total",),
        approval_fields=("total",),
    )
    result = route(view, policy)
    assert result.fields["total"].decision == "approve"
    assert result.decision is Decision.AUTO_APPROVE


def test_missing_mandatory_field_goes_to_review():
    view = DocumentView(
        fields={"total": FieldView(status="missing", has_value=False)}
    )
    policy = RoutingPolicy(
        field_thresholds={"default": 0.5},
        required_fields=("total",),
        approval_fields=("total",),
    )
    result = route(view, policy)
    assert result.fields["total"].decision == "missing_required"
    assert result.decision is Decision.HUMAN_REVIEW


def test_bootstrap_is_document_level_and_deterministic():
    entries = [
        routed(f"d{i}", {
            "supplier_name": ("approve", 0.9, "correct" if i % 2 else "incorrect"),
            "total": ("approve", 0.9, "correct"),
        }, Decision.AUTO_APPROVE)
        for i in range(10)
    ]
    a = bootstrap_automation(
        entries,
        expected_fields=BUSINESS["expected_fields"],
        mandatory_fields=BUSINESS["mandatory_fields"],
        resamples=200, seed=5,
    )
    b = bootstrap_automation(
        entries,
        expected_fields=BUSINESS["expected_fields"],
        mandatory_fields=BUSINESS["mandatory_fields"],
        resamples=200, seed=5,
    )
    assert a == b
    assert a["fields.accepted_precision"]["n_usable_resamples"] == 200


def test_target_check_requires_point_and_interval_and_n():
    ok = target_check(
        {"fields": {"accepted_precision": 0.97, "accepted_scored": 40}},
        {"ci_low": 0.95}, target=0.95, min_accepted=30,
    )
    assert ok["demonstrated"] is True
    weak = target_check(
        {"fields": {"accepted_precision": 0.97, "accepted_scored": 40}},
        {"ci_low": 0.90}, target=0.95, min_accepted=30,
    )
    assert weak["demonstrated"] is False
    small = target_check(
        {"fields": {"accepted_precision": 1.0, "accepted_scored": 3}},
        {"ci_low": 1.0}, target=0.95, min_accepted=30,
    )
    assert small["demonstrated"] is False


def test_policy_verification_rejects_unfrozen_or_mismatched_policy():
    good = {
        "split": "calibration",
        "method": "cross_fitted",
        "model_sha256": "m",
        "manifest_assignment_hash": "h",
        "business_config_sha256": "b",
    }
    assert verify_frozen_policy(
        good, model_sha256="m", manifest_hash="h", business_config_sha256="b"
    ) == []
    bad = {**good, "method": "in_sample", "model_sha256": "other"}
    problems = verify_frozen_policy(
        bad, model_sha256="m", manifest_hash="h", business_config_sha256="b"
    )
    assert len(problems) == 2


def test_automation_metrics_are_json_serializable():
    entries = [
        routed("d1", {"total": ("approve", 0.9, "correct")}, Decision.AUTO_APPROVE)
    ]
    m = automation_metrics(
        entries,
        expected_fields=("total",),
        mandatory_fields=("total",),
    )
    json.dumps(m)

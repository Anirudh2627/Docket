from __future__ import annotations

import hashlib
import json
from pathlib import Path

from app.routing.policy import (
    Decision,
    DocumentView,
    FieldView,
    RoutingPolicy,
    route,
)
from app.routing.selective import (
    bootstrap_routing,
    routing_metrics,
    target_check,
    verify_frozen_policy,
)


def routed_doc(decision_fields):
    """Build (RoutingResult-free) routed entries through the real router."""
    from app.routing.policy import RoutingResult

    result = RoutingResult(
        decision=Decision.HUMAN_REVIEW, reasons=["test"], fields=decision_fields
    )
    return result


def make_entry(doc_id, fields):
    from app.routing.policy import FieldDecision

    result = routed_doc({
        name: FieldDecision(name, decision, score, threshold, ["score below"])
        for name, (decision, score, threshold, _outcome) in fields.items()
    })
    rec = {
        "document_id": doc_id,
        "fields": {
            name: {"outcome": outcome} for name, (_, _, _, outcome) in fields.items()
        },
    }
    return result, rec


def test_threshold_boundary_approves_exactly_at_threshold():
    view = DocumentView(
        fields={
            "total": FieldView(
                status="extracted", score=0.6, has_value=True, evidence_found=True
            )
        }
    )
    policy = RoutingPolicy(field_thresholds={"default": 0.6}, required_fields=("total",),
                           approval_fields=("total",))
    result = route(view, policy)
    assert result.fields["total"].decision == "approve"
    assert result.decision is Decision.AUTO_APPROVE


def test_threshold_just_below_goes_to_review():
    view = DocumentView(
        fields={
            "total": FieldView(
                status="extracted", score=0.5999, has_value=True, evidence_found=True
            )
        }
    )
    policy = RoutingPolicy(field_thresholds={"default": 0.6}, required_fields=("total",),
                           approval_fields=("total",))
    result = route(view, policy)
    assert result.fields["total"].decision == "review"
    assert result.decision is Decision.HUMAN_REVIEW


def test_bootstrap_resamples_documents_not_fields():
    # Doc A: both accepted fields wrong; doc B: both accepted fields right.
    # A field-level bootstrap would mix them inside one document and narrow
    # the interval; the document-level bootstrap must span 0..1 here.
    a = make_entry("a", {
        "supplier_name": ("approve", 0.9, 0.5, "incorrect"),
        "total": ("approve", 0.9, 0.5, "incorrect"),
    })
    b = make_entry("b", {
        "supplier_name": ("approve", 0.9, 0.5, "correct"),
        "total": ("approve", 0.9, 0.5, "correct"),
    })
    ci = bootstrap_routing([a, b], resamples=500, seed=1)
    entry = ci["fields.accepted_field_precision"]
    assert entry["ci_low"] == 0.0
    assert entry["ci_high"] == 1.0


def test_bootstrap_is_deterministic():
    entries = [
        make_entry(f"d{i}", {"total": ("approve", 0.9, 0.5, "correct" if i % 2 else "incorrect")})
        for i in range(10)
    ]
    assert bootstrap_routing(entries, resamples=100, seed=3) == bootstrap_routing(
        entries, resamples=100, seed=3
    )


def test_metrics_count_accepted_and_reviewed_separately():
    entries = [
        make_entry("d1", {
            "supplier_name": ("approve", 0.9, 0.5, "correct"),
            "total": ("review", 0.2, 0.5, "incorrect"),
        }),
        make_entry("d2", {
            "supplier_name": ("review", 0.2, 0.5, "missed"),
            "total": ("approve", 0.9, 0.5, "incorrect"),
        }),
    ]
    metrics = routing_metrics(entries)
    assert metrics["fields"]["accepted"] == 2
    assert metrics["fields"]["accepted_correct"] == 1
    assert metrics["fields"]["accepted_incorrect"] == 1
    assert metrics["fields"]["accepted_field_precision"] == 0.5
    assert metrics["fields"]["reviewed"] == 2
    assert metrics["per_field"]["supplier_name"]["accepted"] == 1


def test_target_check_requires_interval_lower_bound():
    metrics = {"fields": {"accepted_field_precision": 0.96,
                          "accepted_correct": 48, "accepted_incorrect": 2}}
    ok = target_check(metrics, {"ci_low": 0.95}, target=0.95, min_accepted=30)
    assert ok["demonstrated"] is True
    weak = target_check(metrics, {"ci_low": 0.90}, target=0.95, min_accepted=30)
    assert weak["demonstrated"] is False
    assert any("CI lower bound" in r for r in weak["reasons"])
    assert target_check(metrics, {"ci_low": 0.99}, target=0.95, min_accepted=30)["demonstrated"]


def test_target_check_fails_on_low_point_estimate_or_small_sample():
    low = {"fields": {"accepted_field_precision": 0.949,
                      "accepted_correct": 949, "accepted_incorrect": 51}}
    out = target_check(low, {"ci_low": 0.99}, target=0.95, min_accepted=30)
    assert out["demonstrated"] is False
    tiny = {"fields": {"accepted_field_precision": 1.0,
                       "accepted_correct": 3, "accepted_incorrect": 0}}
    out = target_check(tiny, {"ci_low": 1.0}, target=0.95, min_accepted=30)
    assert out["demonstrated"] is False
    assert any("accepted fields" in r for r in out["reasons"])


def test_frozen_policy_accepts_matching_metadata():
    assert verify_frozen_policy(
        {"split": "calibration", "manifest_assignment_hash": "abc", "model_sha256": "m"},
        calib_split="calibration", manifest_hash="abc", model_sha256="m",
    ) == []


def test_frozen_policy_rejects_validation_selection():
    problems = verify_frozen_policy(
        {"split": "validation", "manifest_assignment_hash": "abc",
         "model_sha256": "m"},
        calib_split="calibration", manifest_hash="abc", model_sha256="m",
    )
    assert any("selected on 'validation'" in p for p in problems)


def test_frozen_policy_requires_manifest_and_model_provenance():
    problems = verify_frozen_policy(
        {"split": "calibration"},
        calib_split="calibration", manifest_hash="abc", model_sha256="m",
    )
    assert any("manifest_assignment_hash" in p for p in problems)
    assert any("model_sha256" in p for p in problems)


def test_frozen_policy_rejects_legacy_status():
    problems = verify_frozen_policy(
        {"split": "calibration", "manifest_assignment_hash": "abc", "model_sha256": "m"},
        calib_split="calibration", manifest_hash="abc", model_sha256="m",
        policy_status="legacy_reference",
    )
    assert any("legacy/reference" in p for p in problems)


def test_frozen_policy_accepts_explicit_active_status():
    assert verify_frozen_policy(
        {"split": "calibration", "manifest_assignment_hash": "abc", "model_sha256": "m"},
        calib_split="calibration", manifest_hash="abc", model_sha256="m",
        policy_status="active",
    ) == []


def test_frozen_policy_rejects_different_manifest_or_model():
    problems = verify_frozen_policy(
        {"split": "calibration", "manifest_assignment_hash": "other",
         "model_sha256": "other-model"},
        calib_split="calibration", manifest_hash="abc", model_sha256="m",
    )
    assert len(problems) == 2


def test_script_refuses_test_split(tmp_path):
    import importlib.util

    spec = importlib.util.spec_from_file_location(
        "evaluate_selective_routing", "scripts/evaluate_selective_routing.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    code = module.main([
        "--manifest", str(tmp_path / "m.json"),
        "--split", "test",
        "--calib-pred", str(tmp_path / "c.jsonl"),
        "--pred", str(tmp_path / "v.jsonl"),
        "--model", str(tmp_path / "model.json"),
        "--policy", str(tmp_path / "policy.json"),
        "--out-dir", str(tmp_path / "out"),
    ])
    assert code == 2


def test_payload_json_serializable():
    metrics = routing_metrics([])
    json.dumps(metrics)
    assert metrics["fields"]["accepted_field_precision"] is None


def test_legacy_p85_policy_is_marked_and_not_evaluable():
    root = Path(__file__).resolve().parents[2]
    policy_file = json.loads(
        (root / "configs/routing/sroie_rulebased_p85.json").read_text(encoding="utf-8")
    )
    assert policy_file["policy_status"] == "legacy_reference"
    # No hashes were invented for it, so it must fail the frozen-policy check.
    problems = verify_frozen_policy(
        policy_file["selected_on"],
        calib_split="calibration",
        manifest_hash="any",
        model_sha256="any",
        policy_status=policy_file["policy_status"],
    )
    assert any("legacy/reference" in p for p in problems)
    assert any("manifest_assignment_hash" in p for p in problems)
    assert any("model_sha256" in p for p in problems)


def test_committed_policy_has_verified_provenance():
    root = Path(__file__).resolve().parents[2]
    policy_file = json.loads(
        (root / "configs/routing/sroie_rulebased_p95.json").read_text(encoding="utf-8")
    )
    manifest = json.loads(
        (root / "experiments/splits/sroie_v1.manifest.json").read_text(encoding="utf-8")
    )
    model_bytes = (root / "reports/reliability_v1/model.json").read_bytes()
    problems = verify_frozen_policy(
        policy_file["selected_on"],
        calib_split="calibration",
        manifest_hash=manifest["assignment_hash"],
        model_sha256=hashlib.sha256(model_bytes).hexdigest(),
    )
    assert problems == []

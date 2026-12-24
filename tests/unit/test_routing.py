"""Routing tests: every branch of route(), view skew, thresholds, metrics."""

from __future__ import annotations

import json
from datetime import date
from decimal import Decimal
from pathlib import Path

import pytest

from app.calibration.estimator import ReliabilityModel
from app.calibration.features import iter_rows
from app.common.contracts import (
    DocumentType,
    ExtractedDocument,
    ExtractionMetadata,
    FieldEvidence,
    FieldValue,
    IssueCodes,
    IssueSeverity,
    ValidationIssue,
)
from app.routing.evaluate import summarize
from app.routing.policy import (
    Decision,
    DocumentView,
    FieldView,
    RoutingPolicy,
    route,
)
from app.routing.scoring import view_from_document, view_from_record
from app.routing.thresholds import select_field_thresholds, select_threshold


def fv_produced(score=None):
    return FieldView(
        status="validated", score=score, has_value=True, evidence_found=True
    )


def make_view(**fields) -> DocumentView:
    return DocumentView(fields=fields)


POLICY = RoutingPolicy(field_thresholds={"default": 0.9}, required_fields=("total",))


class TestRouteBranches:
    def test_happy_path_auto_approve(self):
        view = make_view(total=fv_produced(0.95), supplier_name=fv_produced(0.93))
        r = route(view, POLICY)
        assert r.decision is Decision.AUTO_APPROVE
        assert r.fields["total"].decision == "approve"
        assert r.reasons

    def test_threshold_boundary_is_inclusive(self):
        view = make_view(total=fv_produced(0.9))
        assert route(view, POLICY).decision is Decision.AUTO_APPROVE
        view = make_view(total=fv_produced(0.8999))
        assert route(view, POLICY).decision is Decision.HUMAN_REVIEW

    def test_low_score_goes_to_review(self):
        view = make_view(total=fv_produced(0.4))
        r = route(view, POLICY)
        assert r.decision is Decision.HUMAN_REVIEW
        assert r.fields["total"].decision == "review"
        assert "0.400" in r.fields["total"].reasons[0]

    def test_retry_band(self):
        policy = RoutingPolicy(
            field_thresholds={"default": 0.9}, retry_floor=0.7, max_retries=1
        )
        view = make_view(total=fv_produced(0.75))
        r = route(view, policy)
        assert r.decision is Decision.RETRY_WITH_STRONGER_MODEL
        assert r.fields["total"].decision == "retry"

    def test_below_retry_floor_goes_straight_to_review(self):
        policy = RoutingPolicy(
            field_thresholds={"default": 0.9}, retry_floor=0.7, max_retries=1
        )
        r = route(make_view(total=fv_produced(0.5)), policy)
        assert r.decision is Decision.HUMAN_REVIEW
        assert r.fields["total"].decision == "review"

    def test_retries_exhausted(self):
        policy = RoutingPolicy(
            field_thresholds={"default": 0.9}, retry_floor=0.7, max_retries=1
        )
        r = route(make_view(total=fv_produced(0.75)), policy, retries_done=1)
        assert r.decision is Decision.HUMAN_REVIEW
        assert r.retries_done == 1

    def test_per_field_threshold_override(self):
        policy = RoutingPolicy(
            field_thresholds={"default": 0.5, "total": 0.95}, required_fields=("total",)
        )
        # supplier passes at 0.6 (>0.5 default), total fails at 0.9 (<0.95)
        r = route(
            make_view(total=fv_produced(0.9), supplier_name=fv_produced(0.6)), policy
        )
        assert r.fields["supplier_name"].decision == "approve"
        assert r.fields["total"].decision == "review"
        assert r.decision is Decision.HUMAN_REVIEW

    def test_error_issue_blocks_approval_even_with_perfect_scores(self):
        view = make_view(total=fv_produced(0.99))
        view.error_issue_codes = ["arithmetic_mismatch"]
        r = route(view, POLICY)
        assert r.decision is Decision.HUMAN_REVIEW
        assert any("arithmetic_mismatch" in x for x in r.reasons)
        # note: the field itself passed; the DOCUMENT is gated
        assert r.fields["total"].decision == "approve"

    def test_retry_on_validation_error_when_policy_says_so(self):
        policy = RoutingPolicy(
            field_thresholds={"default": 0.9},
            required_fields=("total",),
            retry_on_validation_error=True,
            max_retries=1,
        )
        view = make_view(total=fv_produced(0.95))
        view.error_issue_codes = ["arithmetic_mismatch"]
        assert route(view, policy).decision is Decision.RETRY_WITH_STRONGER_MODEL
        assert route(view, policy, retries_done=1).decision is Decision.HUMAN_REVIEW

    def test_blocking_warning_codes(self):
        policy = RoutingPolicy(
            field_thresholds={"default": 0.9},
            required_fields=("total",),
            blocking_warning_codes=("ambiguous_amount",),
        )
        view = make_view(total=fv_produced(0.95))
        view.warning_issue_codes = ["ambiguous_amount"]
        assert route(view, policy).decision is Decision.HUMAN_REVIEW
        # non-blocking warnings don't gate
        view2 = make_view(total=fv_produced(0.95))
        view2.warning_issue_codes = ["future_date"]
        assert route(view2, policy).decision is Decision.AUTO_APPROVE

    def test_required_field_missing(self):
        view = make_view(
            total=FieldView(status="missing", has_value=False),
            supplier_name=fv_produced(0.99),
        )
        r = route(view, POLICY)
        assert r.decision is Decision.HUMAN_REVIEW
        assert r.fields["total"].decision == "missing_required"

    def test_optional_field_missing_is_fine(self):
        view = make_view(
            total=fv_produced(0.95),
            supplier_address=FieldView(status="missing", has_value=False),
        )
        assert route(view, POLICY).decision is Decision.AUTO_APPROVE

    def test_invalid_value_goes_to_review(self):
        view = make_view(
            total=fv_produced(0.95),
            document_date=FieldView(status="extracted_invalid", has_value=False),
        )
        r = route(view, POLICY)
        assert r.decision is Decision.HUMAN_REVIEW
        assert r.fields["document_date"].decision == "invalid_value"

    def test_pipeline_failure(self):
        view = DocumentView(fields={}, pipeline_failed=True, failure_reason="ocr:boom")
        r = route(view, POLICY)
        assert r.decision is Decision.FAILED
        assert "ocr:boom" in r.reasons[0]

    def test_baseline_mode_uses_status_rule(self):
        # Explicit baseline: no scores and no evidence gate; validated passes.
        policy = RoutingPolicy(
            field_thresholds={"default": 0.5},
            required_fields=("total",),
            require_evidence=False,
        )
        ok = route(make_view(total=FieldView("validated", None, True)), policy)
        assert ok.decision is Decision.AUTO_APPROVE
        not_ok = route(make_view(total=FieldView("extracted", None, True)), policy)
        assert not_ok.decision is Decision.HUMAN_REVIEW

    def test_accept_all_threshold_zero(self):
        policy = RoutingPolicy(
            field_thresholds={"default": 0.0},
            required_fields=(),
            honor_validation_gates=False,
            require_evidence=False,
        )
        view = make_view(
            total=FieldView("extracted", None, True),
            supplier_name=FieldView("extracted_invalid", None, False),
        )
        view.error_issue_codes = ["arithmetic_mismatch"]
        r = route(view, policy)
        assert r.fields["total"].decision == "approve"
        assert r.decision is Decision.HUMAN_REVIEW  # invalid field still routes to review


class TestEvidenceGateDefaults:
    def test_default_policy_requires_evidence(self):
        assert RoutingPolicy().require_evidence is True

    @pytest.mark.parametrize("evidence_found", [None, False])
    def test_unchecked_or_unsupported_evidence_goes_to_review(self, evidence_found):
        policy = RoutingPolicy(
            field_thresholds={"default": 0.9}, required_fields=("total",)
        )
        view = make_view(
            total=FieldView("validated", 0.99, True, evidence_found=evidence_found)
        )
        r = route(view, policy)
        assert r.decision is Decision.HUMAN_REVIEW
        assert r.fields["total"].decision == "review"
        assert "evidence not grounded" in r.fields["total"].reasons[0]

    def test_grounded_evidence_passes_default_policy(self):
        policy = RoutingPolicy(
            field_thresholds={"default": 0.9}, required_fields=("total",)
        )
        view = make_view(total=FieldView("validated", 0.99, True, True))
        r = route(view, policy)
        assert r.decision is Decision.AUTO_APPROVE
        assert r.fields["total"].decision == "approve"

    def test_explicit_baseline_can_disable_evidence_gate(self):
        policy = RoutingPolicy(
            field_thresholds={"default": 0.5},
            required_fields=("total",),
            require_evidence=False,
        )
        for evidence_found in (None, False):
            view = make_view(
                total=FieldView("validated", None, True, evidence_found=evidence_found)
            )
            r = route(view, policy)
            assert r.decision is Decision.AUTO_APPROVE
            assert r.fields["total"].decision == "approve"


class TestHumanReviewProvenance:
    def _doc(self, method: str = "human_review"):
        return ExtractedDocument(
            document_id="file:forged:1",
            document_type=DocumentType.RECEIPT,
            total=FieldValue[Decimal].validated(
                Decimal("39.96"),
                raw_value="39.96",
                evidence=FieldEvidence(
                    method=method,
                    source_type="vlm",
                    evidence_found=None,
                ),
            ),
            metadata=ExtractionMetadata(backend="vlm_json"),
        )

    def _policy(self) -> RoutingPolicy:
        return RoutingPolicy(
            field_thresholds={"default": 0.5}, required_fields=("total",)
        )

    def test_ordinary_extraction_forged_method_does_not_bypass(self):
        view = view_from_document(self._doc("human_review"), None)
        assert view.fields["total"].human_reviewed is False
        r = route(view, self._policy())
        assert r.decision is Decision.HUMAN_REVIEW
        assert r.fields["total"].decision == "review"

    def test_deserialized_document_forged_method_does_not_bypass(self):
        payload = self._doc("human_review:forged").model_dump_json()
        restored = ExtractedDocument.model_validate_json(payload)
        view = view_from_document(restored, None)
        assert view.fields["total"].human_reviewed is False
        r = route(view, self._policy())
        assert r.decision is Decision.HUMAN_REVIEW
        assert r.fields["total"].decision == "review"

    def test_prediction_record_forged_method_does_not_bypass(self):
        rec = {
            "document_id": "d1",
            "pipeline": {"status": "completed"},
            "fields": {
                "total": {
                    "outcome": "correct",
                    "pred_status": "validated",
                    "pred_raw": "39.96",
                    "pred_normalized": "39.96",
                    "pred_evidence": {
                        "method": "human_review",
                        "evidence_found": None,
                    },
                }
            },
        }
        view = view_from_record(rec, None)
        assert view.fields["total"].human_reviewed is False
        r = route(view, self._policy())
        assert r.decision is Decision.HUMAN_REVIEW
        assert r.fields["total"].decision == "review"


class TestPolicySerialization:
    def test_roundtrip(self):
        p = RoutingPolicy(
            field_thresholds={"default": 0.8, "total": 0.95},
            required_fields=("total", "document_date"),
            blocking_warning_codes=("ambiguous_amount",),
            retry_floor=0.6,
        )
        p2 = RoutingPolicy.from_dict(json.loads(json.dumps(p.to_dict())))
        assert p2 == p

    def test_unknown_keys_rejected(self):
        with pytest.raises(ValueError, match="unknown policy keys"):
            RoutingPolicy.from_dict({"nonsense": 1})

    def test_omitted_require_evidence_defaults_true(self):
        assert RoutingPolicy().require_evidence is True
        policy = RoutingPolicy.from_dict({})
        assert policy.require_evidence is True
        assert policy.to_dict()["require_evidence"] is True

    @pytest.mark.parametrize("value", [True, False])
    def test_explicit_boolean_require_evidence_roundtrips(self, value):
        policy = RoutingPolicy.from_dict({"require_evidence": value})
        assert policy.require_evidence is value
        data = policy.to_dict()
        assert data["require_evidence"] is value
        assert RoutingPolicy.from_dict(data).require_evidence is value

    @pytest.mark.parametrize("value", [None, 0, 1, "false", [], {}])
    def test_invalid_require_evidence_rejected(self, value):
        with pytest.raises(ValueError, match="require_evidence must be a bool"):
            RoutingPolicy(require_evidence=value)
        with pytest.raises(ValueError, match="require_evidence must be a bool"):
            RoutingPolicy.from_dict({"require_evidence": value})

    @pytest.mark.parametrize(
        "kwargs",
        [
            {"field_thresholds": {}},
            {"field_thresholds": {"default": 1.5}},
            {"retry_floor": -0.1},
            {"max_retries": -1},
        ],
    )
    def test_invalid_policies(self, kwargs):
        with pytest.raises(ValueError):
            RoutingPolicy(**kwargs).validate()


class TestViewSkew:
    """The serving view and the offline (record) view must agree — same
    features, same scores, for the same underlying document."""

    def make_doc(self) -> ExtractedDocument:
        return ExtractedDocument(
            document_id="file:t:1",
            document_type=DocumentType.RECEIPT,
            total=FieldValue[Decimal].validated(
                Decimal("39.96"),
                raw_value="39.96",
                evidence=FieldEvidence(method="rule_based:v0.1.0", ocr_confidence=0.93),
            ),
            supplier_name=FieldValue[str].validated(
                "SHOP", raw_value="SHOP",
                evidence=FieldEvidence(method="rule_based:v0.1.0", ocr_confidence=0.88),
            ),
            document_date=FieldValue[date].extracted(
                date(2026, 3, 15), raw_value="15/03/2026"
            ),
            validation_issues=[
                ValidationIssue(
                    field="document_date",
                    code=IssueCodes.AMBIGUOUS_DATE,
                    message="x",
                    severity=IssueSeverity.WARNING,
                )
            ],
            metadata=ExtractionMetadata(backend="rule_based"),
        )

    def test_scores_match_between_paths(self, tmp_path: Path):
        model = ReliabilityModel(
            feature_names=["ocr_conf", "has_conf", "status_validated", "f_total"],
            coef=[1.5, 0.5, 1.0, 0.7],
            intercept=-1.5,
        )
        doc = self.make_doc()
        serving = view_from_document(doc, model)

        # build the record the same way the evaluation runner serializes it
        record = {
            "document_id": doc.document_id,
            "pipeline": {"status": "completed"},
            "pred_issue_codes": [i.code for i in doc.validation_issues],
            "fields": {
                name: {
                    "outcome": "correct",
                    "pred_status": getattr(doc, name).status.value,
                    "pred_raw": getattr(doc, name).raw_value,
                    "pred_normalized": None,
                    "field_issue_codes": [
                        i.code for i in doc.validation_issues if i.field == name
                    ],
                    "pred_evidence": (
                        {"ocr_confidence": getattr(doc, name).evidence.ocr_confidence}
                        if getattr(doc, name).evidence
                        else None
                    ),
                }
                for name in ("total", "supplier_name", "document_date")
            },
        }
        offline = view_from_record(record, model)

        for name in ("total", "supplier_name", "document_date"):
            assert serving.fields[name].has_value == offline.fields[name].has_value
            if serving.fields[name].score is not None:
                assert serving.fields[name].score == pytest.approx(
                    offline.fields[name].score
                ), name

    def test_iter_rows_matches_serving_features(self, tmp_path: Path):
        # features fed to training come from iter_rows; features at serving
        # come from view_from_document -> build_features. Same inputs, same
        # numbers — pinned here against a serialized record.
        rec = {
            "document_id": "d1",
            "pred_issue_codes": ["ambiguous_date"],
            "fields": {
                "total": {
                    "outcome": "correct",
                    "pred_status": "validated",
                    "pred_raw": "39.96",
                    "field_issue_codes": [],
                    "pred_evidence": {"ocr_confidence": 0.93},
                }
            },
        }
        p = tmp_path / "p.jsonl"
        p.write_text(json.dumps(rec) + "\n", encoding="utf-8")
        row = next(iter(iter_rows([p])))[0]

        from app.calibration.features import build_features

        direct = build_features(
            "total",
            pred_status="validated",
            ocr_confidence=0.93,
            field_issue_codes=[],
            doc_issue_codes=["ambiguous_date"],
            raw_len=len("39.96"),
        )
        assert row == direct


class TestThresholdSelection:
    def test_lowest_threshold_meeting_target(self):
        # scores 0.6..0.95 in 0.05 steps; labels: everything >= 0.8 correct
        scores = [0.6, 0.65, 0.7, 0.75, 0.8, 0.85, 0.9, 0.95]
        labels = [0, 0, 0, 0, 1, 1, 1, 1]
        sel = select_threshold(scores, labels, target_precision=1.0, min_accepted=1)
        # grid steps 0.01: 0.76 is the lowest t excluding the 0.75-labeled row
        assert sel.threshold == 0.76 and not sel.target_unreachable
        assert sel.precision_at_threshold == 1.0

    def test_unreachable_target_flagged(self):
        scores = [0.9] * 10
        labels = [1, 0] * 5  # precision stuck at 0.5
        sel = select_threshold(scores, labels, target_precision=0.95, min_accepted=1)
        assert sel.target_unreachable
        assert sel.precision_at_threshold == 0.5

    def test_min_accepted_respected(self):
        scores = [0.99, 0.2, 0.2, 0.2, 0.2]
        labels = [1, 0, 0, 0, 0]
        sel = select_threshold(scores, labels, target_precision=1.0, min_accepted=3)
        # at t=0.99 only 1 accepted -> skipped; no other threshold reaches
        # precision 1.0 with n>=3
        assert sel.target_unreachable

    def test_per_field_and_default(self):
        rows = [("total", 0.9, 1)] * 8 + [("document_date", 0.5, 0)] * 8
        out = select_field_thresholds(rows, target_precision=0.9, min_accepted=1)
        assert "total" in out and "document_date" in out and "default" in out
        assert out["total"].threshold <= 0.9

    def test_validation(self):
        with pytest.raises(ValueError):
            select_threshold([0.5], [1, 0], 0.9)
        with pytest.raises(ValueError):
            select_threshold([0.5], [1], 1.5)


class TestSummarize:
    def rec(self, doc_id: str, outcomes: dict[str, str]) -> dict:
        return {"document_id": doc_id, "fields": {k: {"outcome": v} for k, v in outcomes.items()}}

    def result(self, decision: Decision, fields: dict[str, str]) -> object:
        from app.routing.policy import FieldDecision, RoutingResult

        return RoutingResult(
            decision=decision,
            reasons=["x"],
            fields={
                name: FieldDecision(name, dec) for name, dec in fields.items()
            },
        )

    def test_field_precision_and_doc_error_rate_are_different_things(self):
        # doc1: both accepted fields correct -> clean doc
        # doc2: one accepted correct, one accepted wrong -> dirty doc
        routed = [
            (
                self.result(
                    Decision.AUTO_APPROVE,
                    {"total": "approve", "document_date": "approve"},
                ),
                self.rec("d1", {"total": "correct", "document_date": "correct"}),
            ),
            (
                self.result(
                    Decision.AUTO_APPROVE,
                    {"total": "approve", "document_date": "approve"},
                ),
                self.rec("d2", {"total": "correct", "document_date": "incorrect"}),
            ),
            (
                self.result(Decision.HUMAN_REVIEW, {"total": "review"}),
                self.rec("d3", {"total": "incorrect"}),
            ),
        ]
        s = summarize(routed)
        # accepted fields: 4, correct 3 -> 0.75
        assert s["approved_field_precision"] == 0.75
        assert s["approved_field_precision_denominator"] == 4
        # approved docs: 2, one dirty -> 0.5
        assert s["approved_doc_error_rate"] == 0.5
        assert s["decision_counts"]["auto_approve"] == 2
        assert s["decision_counts"]["human_review"] == 1

    def test_unscoreable_outcomes_excluded_from_precision(self):
        routed = [
            (
                self.result(Decision.AUTO_APPROVE, {"total": "approve", "currency": "approve"}),
                self.rec("d1", {"total": "correct", "currency": "skipped"}),
            )
        ]
        s = summarize(routed)
        assert s["approved_field_precision"] == 1.0
        assert s["field_decisions"]["accepted_unscoreable_excluded"] == 1
        # skipped outcome is not an error for the document either
        assert s["approved_doc_error_rate"] == 0.0

    def test_empty_rejected(self):
        with pytest.raises(ValueError):
            summarize([])


class TestApprovalFields:
    def test_non_gating_failure_does_not_block(self):
        policy = RoutingPolicy(
            field_thresholds={"default": 0.9},
            required_fields=("total",),
            approval_fields=("total", "document_date"),
        )
        view = make_view(
            total=fv_produced(0.95),
            document_date=fv_produced(0.92),
            tax=fv_produced(0.2),  # produced, low score, NOT gating
        )
        r = route(view, policy)
        assert r.decision is Decision.AUTO_APPROVE
        assert r.fields["tax"].decision == "review"  # still flagged per-field
        assert any("non-gating" in x for x in r.reasons)

    def test_gating_failure_blocks(self):
        policy = RoutingPolicy(
            field_thresholds={"default": 0.9},
            required_fields=("total",),
            approval_fields=("total", "document_date"),
        )
        view = make_view(total=fv_produced(0.95), document_date=fv_produced(0.1))
        assert route(view, policy).decision is Decision.HUMAN_REVIEW

    def test_required_field_gates_even_if_not_listed(self):
        policy = RoutingPolicy(
            field_thresholds={"default": 0.9},
            required_fields=("total",),
            approval_fields=("document_date",),
        )
        view = make_view(
            total=FieldView(status="missing", has_value=False),
            document_date=fv_produced(0.95),
        )
        assert route(view, policy).decision is Decision.HUMAN_REVIEW

    def test_retry_only_for_gating_fields(self):
        policy = RoutingPolicy(
            field_thresholds={"default": 0.9},
            required_fields=("total",),
            approval_fields=("total",),
            retry_floor=0.7,
        )
        view = make_view(total=fv_produced(0.95), tax=fv_produced(0.75))
        r = route(view, policy)
        # non-gating tax in retry band must not trigger a document retry
        assert r.decision is Decision.AUTO_APPROVE
        assert r.fields["tax"].decision == "review"

    def test_serialization_roundtrip_with_approval_fields(self):
        p = RoutingPolicy(approval_fields=("total", "document_date"))
        p2 = RoutingPolicy.from_dict(json.loads(json.dumps(p.to_dict())))
        assert p2.approval_fields == ("total", "document_date")

"""Leakage guards for the CORD field-calibration contract (Sprint 8 M1)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from app.calibration import features as sroie_features
from app.calibration.schema import (
    AUTOMATION_BLOCKING_FIELD_CODES,
    CALIBRATION_SCHEMA_VERSION,
    EVIDENCE_RELATED_FIELD_CODES,
    EVIDENCE_TRISTATE_FEATURES,
    FEATURE_ALLOWLIST,
    FORBIDDEN_FEATURE_COLUMNS,
    LABEL_COLUMNS,
    SCHEMA_PATH,
    SERVING_INPUT_COLUMNS,
    LeakageError,
    automation_safe_label,
    build_features_v2,
    check_reporting_sufficiency,
    encode_evidence_tristate,
    exclusion_reason_for,
    load_schema,
    value_correct_label,
)
from app.routing.policy import (
    Decision,
    DocumentView,
    FieldView,
    RoutingPolicy,
    route,
)


def serving(**overrides):
    """A minimal valid serving-time record for the total field."""
    record = {
        "field": "total",
        "status": "validated",
        "ocr_conf": 0.9,
        "field_issue_codes": [],
        "doc_issue_codes": [],
        "doc_error_issue_count": 0,
        "raw_len": 5,
        "evidence_found": True,
        "source_type": "ocr",
        "preprocess_applied": False,
    }
    record.update(overrides)
    return record


class TestSchemaFile:
    def test_version_and_identity(self):
        schema = load_schema()
        assert schema["schema_version"] == CALIBRATION_SCHEMA_VERSION
        assert schema["dataset"] == "cord"
        assert schema["row_grain"] == ["document_id", "extraction_run_id", "field"]

    def test_bundled_path_exists(self):
        assert Path(SCHEMA_PATH).is_file()

    def test_allowlist_and_forbidden_are_disjoint(self):
        assert not set(FEATURE_ALLOWLIST) & FORBIDDEN_FEATURE_COLUMNS

    def test_forbidden_list_covers_every_non_serving_column(self):
        schema = load_schema()
        declared = {c["name"] for group in schema["columns"].values() for c in group}
        feature_inputs = set(SERVING_INPUT_COLUMNS)
        expected = declared - feature_inputs
        assert expected <= FORBIDDEN_FEATURE_COLUMNS

    def test_every_feature_has_a_definition(self):
        schema = load_schema()
        defs = schema["feature_definitions"]
        for name in FEATURE_ALLOWLIST:
            if name.startswith("f_"):
                assert "f_<field>" in defs
            else:
                assert name in defs

    @pytest.mark.parametrize(
        "token",
        ["gt_", "label", "outcome", "document_id", "run_id", "pred_raw", "source_text"],
    )
    def test_no_feature_name_looks_like_a_label_or_identifier(self, token):
        assert not [n for n in FEATURE_ALLOWLIST if token in n]

    def test_module_constants_match_file_order(self):
        assert FEATURE_ALLOWLIST == tuple(load_schema()["feature_allowlist"])
        assert LABEL_COLUMNS == ("label_value_correct", "label_automation_safe")

    def test_rejects_foreign_schema_version(self, tmp_path):
        bad = tmp_path / "schema.json"
        bad.write_text(json.dumps({"schema_version": "other/9.9"}), encoding="utf-8")
        with pytest.raises(ValueError, match="schema"):
            load_schema(str(bad))


class TestFeatureLeakage:
    @pytest.mark.parametrize(
        "column",
        [
            # ground truth
            "gt_value",
            "gt_raw",
            "gt_status",
            "gt_normalized",
            # outcome and labels
            "outcome",
            "label_value_correct",
            "label_automation_safe",
            "miss_reason",
            # identifiers
            "document_id",
            "extraction_run_id",
            "extraction_version",
            "split",
            # raw prediction and evidence text
            "pred_value",
            "pred_raw",
            "pred_normalized",
            "evidence_source_text",
            # exclusion metadata
            "estimator_eligible",
        ],
    )
    def test_forbidden_columns_raise(self, column):
        with pytest.raises(LeakageError, match="forbidden"):
            build_features_v2(serving(**{column: "x"}))

    def test_unknown_column_raises(self):
        with pytest.raises(LeakageError, match="allowlist"):
            build_features_v2(serving(gt_present=True))

    def test_backend_is_grouping_not_a_feature(self):
        with pytest.raises(LeakageError, match="forbidden"):
            build_features_v2(serving(backend="ocr"))
        assert "backend" not in FEATURE_ALLOWLIST

    def test_full_row_cannot_be_passed(self):
        with pytest.raises(LeakageError):
            build_features_v2(serving(document_id="d1", label_value_correct=1))

    def test_valid_record_returns_exact_allowlist(self):
        row = build_features_v2(serving())
        assert tuple(row) == FEATURE_ALLOWLIST
        assert len(row) == 35
        assert row["status_validated"] == 1.0
        assert row["f_total"] == 1.0 and row["f_tax"] == 0.0
        assert row["is_money"] == 1.0
        assert row["ocr_conf"] == 0.9 and row["has_conf"] == 1.0

    def test_missing_confidence_encoded(self):
        row = build_features_v2(serving(ocr_conf=None))
        assert row["ocr_conf"] == -1.0 and row["has_conf"] == 0.0

    def test_unknown_status_and_field_rejected(self):
        with pytest.raises(ValueError, match="status"):
            build_features_v2(serving(status="maybe"))
        with pytest.raises(ValueError, match="field"):
            build_features_v2(serving(field="not_a_field"))

    def test_numeric_evidence_value_rejected(self):
        with pytest.raises(ValueError, match="evidence_found"):
            build_features_v2(serving(evidence_found=0))


class TestTriStateEvidence:
    def test_true_is_grounded_only(self):
        flags = encode_evidence_tristate(True)
        assert flags == {
            "evidence_grounded": 1.0,
            "evidence_unsupported": 0.0,
            "evidence_unchecked": 0.0,
        }

    def test_false_is_unsupported_only(self):
        flags = encode_evidence_tristate(False)
        assert flags == {
            "evidence_grounded": 0.0,
            "evidence_unsupported": 1.0,
            "evidence_unchecked": 0.0,
        }

    def test_null_is_unchecked_and_never_grounded(self):
        flags = encode_evidence_tristate(None)
        assert flags["evidence_grounded"] == 0.0
        assert flags["evidence_unchecked"] == 1.0

    @pytest.mark.parametrize("value", [True, False, None])
    def test_exactly_one_flag_set(self, value):
        flags = encode_evidence_tristate(value)
        assert sum(flags.values()) == 1.0
        assert set(flags) == set(EVIDENCE_TRISTATE_FEATURES)

    def test_builder_uses_tristate_encoder(self):
        for value in (True, False, None):
            row = build_features_v2(serving(evidence_found=value))
            assert row["evidence_grounded"] == encode_evidence_tristate(value)["evidence_grounded"]


class TestSroieCompatibility:
    def test_base_features_unchanged(self):
        assert sroie_features.BASE_FEATURES == (
            "ocr_conf",
            "has_conf",
            "status_validated",
            "field_ambiguous",
            "doc_arith_error",
            "doc_issue_count",
            "raw_len",
            "is_money",
        )
        assert len(sroie_features.FEATURE_NAMES) == len(sroie_features.BASE_FEATURES) + 12

    def test_shared_features_keep_the_same_values(self):
        old = sroie_features.build_features(
            "total",
            pred_status="validated",
            ocr_confidence=0.8,
            field_issue_codes=["ambiguous_amount"],
            doc_issue_codes=["arithmetic_mismatch", "ambiguous_date"],
            raw_len=4,
        )
        new = build_features_v2(
            serving(
                ocr_conf=0.8,
                status="validated",
                field_issue_codes=["ambiguous_amount"],
                doc_issue_codes=["arithmetic_mismatch", "ambiguous_date"],
                raw_len=4,
            )
        )
        for name, value in old.items():
            assert new[name] == value

    def test_new_features_are_absent_from_the_old_builder(self):
        new_only = set(FEATURE_ALLOWLIST) - set(sroie_features.FEATURE_NAMES)
        assert "evidence_grounded" in new_only
        assert new_only.isdisjoint(sroie_features.FEATURE_NAMES)


class TestLabelRules:
    @pytest.mark.parametrize(
        "outcome,expected",
        [("correct", 1), ("incorrect", 0), ("false_positive", 0)],
    )
    def test_binary_labels(self, outcome, expected):
        assert value_correct_label(outcome) == expected
        assert exclusion_reason_for(outcome) is None

    @pytest.mark.parametrize(
        "outcome,reason",
        [
            ("missed", "no_produced_value"),
            ("correct_absent", "no_produced_value"),
            ("gt_unparseable", "gt_unparseable"),
            ("skipped", "field_not_scored"),
            (None, "invalid_outcome"),
            ("who_knows", "invalid_outcome"),
        ],
    )
    def test_excluded_slots_keep_a_reason(self, outcome, reason):
        assert value_correct_label(outcome) is None
        assert exclusion_reason_for(outcome) == reason

    def test_schema_label_rules_cover_every_outcome(self):
        rules = load_schema()["label_rules"]
        for name in ("correct", "incorrect", "false_positive", "missed", "missing",
                     "unreadable", "extracted_invalid", "unsupported_vlm",
                     "gt_unparseable", "gt_absent", "correct_absent", "skipped",
                     "needs_review"):
            assert name in rules


class TestAutomationSafeLabel:
    def test_correct_eligible_value_is_safe(self):
        assert automation_safe_label(value_correct=1, status="validated") == 1
        assert automation_safe_label(value_correct=1, status="extracted") == 1

    def test_incorrect_value_is_not_safe(self):
        assert automation_safe_label(value_correct=0, status="validated") == 0
        assert automation_safe_label(value_correct=False, status="extracted") == 0

    def test_extracted_invalid_is_never_safe(self):
        # Even when the rejected raw text matches ground truth, there is no
        # typed value to automate.
        assert automation_safe_label(value_correct=1, status="extracted_invalid") == 0
        assert automation_safe_label(value_correct=None, status="extracted_invalid") == 0

    def test_no_candidate_value_has_no_label(self):
        assert automation_safe_label(value_correct=None, status="missing") is None
        assert automation_safe_label(value_correct=None, status="unreadable") is None

    def test_needs_review_is_not_safe(self):
        assert automation_safe_label(value_correct=1, status="needs_review") == 0

    def test_unknown_status_rejected(self):
        with pytest.raises(ValueError, match="status"):
            automation_safe_label(value_correct=1, status="maybe")

    def test_document_error_blocks_automation(self):
        assert automation_safe_label(
            value_correct=1, status="validated", doc_error_issue_count=1
        ) == 0

    def test_unknown_correctness_has_no_label(self):
        assert automation_safe_label(value_correct=None, status="validated") is None

    @pytest.mark.parametrize("code", sorted(AUTOMATION_BLOCKING_FIELD_CODES))
    def test_assignment_mismatch_blocks_automation(self, code):
        assert automation_safe_label(
            value_correct=1, status="validated", field_issue_codes=[code]
        ) == 0

    @pytest.mark.parametrize("code", sorted(EVIDENCE_RELATED_FIELD_CODES))
    def test_evidence_quality_codes_do_not_change_the_target(self, code):
        assert automation_safe_label(
            value_correct=1, status="validated", field_issue_codes=[code]
        ) == 1

    def test_ambiguous_field_does_not_block_automation(self):
        assert automation_safe_label(
            value_correct=1, status="validated", field_issue_codes=["ambiguous_amount"]
        ) == 1

    def test_target_takes_no_evidence_argument(self):
        with pytest.raises(TypeError):
            automation_safe_label(value_correct=1, status="validated", evidence_found=None)


class TestEstimatorTargetVsRoutingGate:
    """The estimator label must not absorb the independent routing evidence gate."""

    @staticmethod
    def _policy(**overrides):
        return RoutingPolicy(
            field_thresholds={"default": 0.5},
            required_fields=("total",),
            **overrides,
        )

    @staticmethod
    def _document(evidence_found, *, score: float = 1.0, status: str = "validated"):
        return DocumentView(
            fields={
                "total": FieldView(
                    status=status,
                    score=score,
                    has_value=True,
                    evidence_found=evidence_found,
                )
            }
        )

    def test_unchecked_evidence_gets_positive_target_but_fails_routing(self):
        label = automation_safe_label(value_correct=1, status="validated")
        assert label == 1
        result = route(self._document(None), self._policy())
        assert result.decision is Decision.HUMAN_REVIEW
        assert result.fields["total"].decision == "review"
        assert any("evidence not grounded" in r for r in result.fields["total"].reasons)

    def test_unsupported_evidence_gets_positive_target_but_fails_routing(self):
        label = automation_safe_label(value_correct=1, status="validated")
        assert label == 1
        result = route(self._document(False), self._policy())
        assert result.decision is Decision.HUMAN_REVIEW

    def test_grounded_correct_value_passes_both(self):
        assert automation_safe_label(value_correct=1, status="validated") == 1
        result = route(self._document(True), self._policy())
        assert result.decision is Decision.AUTO_APPROVE

    @pytest.mark.parametrize("evidence", [None, False])
    def test_evidence_state_cannot_bypass_the_gate(self, evidence):
        # A maximum score and a positive estimator target still cannot approve
        # an ungrounded value.
        result = route(self._document(evidence, score=1.0), self._policy())
        assert result.decision is Decision.HUMAN_REVIEW

    def test_routing_evidence_gate_is_on_by_default(self):
        assert RoutingPolicy().require_evidence is True

    def test_incorrect_value_is_rejected_by_both(self):
        assert automation_safe_label(value_correct=0, status="validated") == 0
        result = route(self._document(None), self._policy())
        assert result.decision is Decision.HUMAN_REVIEW


class TestReportingFloors:
    def test_overall_floor_met(self):
        result = check_reporting_sufficiency(
            eligible_rows=100, documents=30, positive_labels=20, negative_labels=20
        )
        assert result["meets_floor"] is True and result["shortfalls"] == {}

    def test_overall_floor_shortfall_is_reported(self):
        result = check_reporting_sufficiency(
            eligible_rows=99, documents=30, positive_labels=20, negative_labels=19
        )
        assert result["meets_floor"] is False
        assert result["shortfalls"] == {"min_eligible_rows": 1, "min_negative_labels": 1}

    def test_subgroup_floor(self):
        result = check_reporting_sufficiency(
            eligible_rows=30, documents=20, positive_labels=10, negative_labels=10,
            scope="subgroup",
        )
        assert result["meets_floor"] is True

    def test_unknown_scope_rejected(self):
        with pytest.raises(ValueError, match="scope"):
            check_reporting_sufficiency(
                eligible_rows=1, documents=1, positive_labels=1,
                negative_labels=1, scope="field",
            )

    def test_required_counts_are_declared(self):
        counts = load_schema()["minimum_reporting"]["required_counts"]
        assert set(counts) == {
            "field_row_counts",
            "distinct_document_counts",
            "positive_label_counts",
            "negative_label_counts",
            "positive_document_counts",
            "negative_document_counts",
        }

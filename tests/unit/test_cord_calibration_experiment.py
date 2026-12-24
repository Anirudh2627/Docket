"""Tests for the Sprint 8 CORD calibration experiment pipeline.

Covers: label rules, exclusion handling, leakage guards, feature integrity,
document-level splitting, reproducibility, evidence-gated selective automation
and calibration-only threshold selection.
"""

from __future__ import annotations

import importlib.util
import json
import math
from pathlib import Path

import pytest

from app.calibration.estimator import train_logistic
from app.calibration.experiment import (
    FEATURE_ALLOWLIST,
    LeakageError,
    automation_decisions,
    bootstrap_ratio,
    build_calibration_row,
    build_feature_matrix,
    score_sroie_model,
    select_operating_threshold,
    serving_from_row,
    summarize_automation,
    validate_feature_matrix,
    validate_serving_inputs,
)
from app.calibration.features import FEATURE_NAMES as SROIE_FEATURE_NAMES
from app.calibration.features import build_features as build_sroie_features
from app.calibration.schema import (
    FEATURE_ALLOWLIST as SCHEMA_ALLOWLIST,
)
from app.calibration.schema import (
    value_correct_label,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
SOURCE_MANIFEST = REPO_ROOT / "reports/sprint5_cord/cord_split_manifest.json"
TRAIN_CAL_MANIFEST = (
    REPO_ROOT / "reports/sprint8/cord_train_calibration_split_manifest.json"
)


def _load_split_script():
    path = REPO_ROOT / "scripts/make_cord_train_calibration_split.py"
    spec = importlib.util.spec_from_file_location("make_cord_split", path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def _serving(
    field: str = "total",
    *,
    status: str = "extracted",
    ocr_conf: float | None = 0.9,
    issue_codes: tuple[str, ...] = (),
    doc_codes: tuple[str, ...] = (),
    error_count: int = 0,
    raw_len: int = 3,
    evidence_found: bool | None = True,
    source_type: str | None = "ocr",
    preprocess: bool | None = False,
) -> dict:
    return {
        "available": True,
        "schema_version": "docket-serving-metadata/1.0",
        "backend": {"name": "rule_based", "version": "0.1.0"},
        "fields": {
            field: {
                "status": status,
                "raw_len": raw_len,
                "evidence_found": evidence_found,
                "evidence_checked": evidence_found is not None,
                "ocr_confidence": ocr_conf,
                "has_ocr_confidence": ocr_conf is not None,
                "source_type": source_type,
                "issue_codes": list(issue_codes),
            }
        },
        "validation": {
            "issue_codes": list(doc_codes),
            "error_count": error_count,
        },
        "preprocess": {"applied": preprocess, "available": True},
    }


def _record(
    field: str = "total",
    *,
    outcome: str = "correct",
    pred_status: str = "extracted",
    serving: dict | None | str = "default",
    fail: bool = False,
    field_codes: tuple[str, ...] = (),
    gt_value: str | None = "100",
    pred_value: str | None = "100",
    pred_raw: str | None = "100",
    gt_raw: str | None = "100",
    gt_status: str = "validated",
    miss_reason: str | None = None,
    skip_reason: str | None = None,
) -> dict:
    if serving == "default":
        serving = _serving(
            field,
            status=pred_status,
            issue_codes=field_codes,
        )
    return {
        "document_id": "cord:doc1",
        "pipeline": {
            "status": "failed" if fail else "completed",
            "failure_stage": "ingest" if fail else None,
            "failure_reason": "boom" if fail else None,
        },
        "routing": {"fields": {field: {"decision": "review"}}},
        "fields": {
            field: {
                "outcome": outcome,
                "miss_reason": miss_reason,
                "skip_reason": skip_reason,
                "gt_status": gt_status,
                "pred_status": pred_status,
                "pred_normalized": None,
                "gt_normalized": None,
                "pred_raw": pred_raw,
                "gt_raw": gt_raw,
                "field_issue_codes": list(field_codes),
            }
        },
        "inference": {
            "serving": serving,
            "fields": {
                field: {
                    "status": pred_status,
                    "value": pred_value,
                    "raw_value": pred_raw,
                    "evidence": {
                        "source_text": "TOTAL 100",
                        "ocr_confidence": 0.9,
                    },
                }
            },
        },
        "ground_truth": {
            "fields": {
                field: {"status": gt_status, "value": gt_value, "raw_value": gt_raw}
            }
        },
    }


def _row(record: dict, field: str = "total") -> dict:
    return build_calibration_row(
        record,
        field=field,
        backend="ocr",
        split="train",
        extraction_run_id="run:test",
        version="rule_based@0.1.0",
        comparison_policy={"normalization": "casefold_whitespace", "amount_tolerance": "0"},
    )


# ---------------------------------------------------------------------------
# Document-level train/calibration split
# ---------------------------------------------------------------------------


class TestTrainCalibrationSplit:
    def test_split_manifest_is_deterministic_and_disjoint(self):
        script = _load_split_script()
        source = json.loads(SOURCE_MANIFEST.read_text(encoding="utf-8"))
        first = script.build_manifest(
            SOURCE_MANIFEST,
            seed=20261223,
            proportions=script.DEFAULT_PROPORTIONS,
        )
        second = script.build_manifest(
            SOURCE_MANIFEST,
            seed=20261223,
            proportions=script.DEFAULT_PROPORTIONS,
        )
        assert first["splits"] == second["splits"]
        assert first["assignment_hash"] == second["assignment_hash"]
        assert first["counts"] == {"train": 123, "calibration": 53}
        train = set(first["splits"]["train"])
        calibration = set(first["splits"]["calibration"])
        assert not (train & calibration)
        assert train | calibration == set(source["splits"]["train_remaining"])
        for protected in ("dev", "validation_remaining", "eval"):
            assert not (train | calibration) & set(source["splits"][protected])
        assert first["source_manifest"]["sha256"] == script.sha256_file(
            SOURCE_MANIFEST
        )

    def test_different_seed_changes_assignment(self):
        script = _load_split_script()
        first = script.build_manifest(
            SOURCE_MANIFEST, seed=1, proportions=script.DEFAULT_PROPORTIONS
        )
        second = script.build_manifest(
            SOURCE_MANIFEST, seed=2, proportions=script.DEFAULT_PROPORTIONS
        )
        assert first["splits"] != second["splits"]

    def test_versioned_manifest_matches_source(self):
        script = _load_split_script()
        manifest = json.loads(TRAIN_CAL_MANIFEST.read_text(encoding="utf-8"))
        source = json.loads(SOURCE_MANIFEST.read_text(encoding="utf-8"))
        assert manifest["counts"] == {"train": 123, "calibration": 53}
        assert manifest["seed"] == 20261223
        assert manifest["source_manifest"]["sha256"] == script.sha256_file(
            SOURCE_MANIFEST
        )
        train = set(manifest["splits"]["train"])
        calibration = set(manifest["splits"]["calibration"])
        assert not (train & calibration)
        assert train | calibration == set(source["splits"]["train_remaining"])
        assert "algorithm" not in manifest or manifest["method"]


# ---------------------------------------------------------------------------
# Labels, exclusions and distinct targets
# ---------------------------------------------------------------------------


class TestLabelRules:
    def test_correct_extracted_is_eligible_and_automation_safe(self):
        row = _row(_record(outcome="correct", pred_status="extracted"))
        assert row["label_value_correct"] == 1
        assert row["label_automation_safe"] == 1
        assert row["estimator_eligible"] is True
        assert row["exclusion_reason"] is None

    def test_incorrect_is_eligible_but_not_automation_safe(self):
        row = _row(_record(outcome="incorrect", pred_status="validated"))
        assert row["label_value_correct"] == 0
        assert row["label_automation_safe"] == 0
        assert row["estimator_eligible"] is True

    def test_false_positive_is_negative_label(self):
        row = _row(
            _record(
                outcome="false_positive",
                pred_status="extracted",
                gt_status="missing",
                gt_value=None,
            )
        )
        assert row["label_value_correct"] == 0
        assert row["label_automation_safe"] == 0
        assert row["estimator_eligible"] is True

    def test_missing_and_unreadable_have_no_label(self):
        for status in ("missing", "unreadable"):
            row = _row(
                _record(
                    outcome="missed",
                    pred_status=status,
                    serving=_serving(status=status, evidence_found=None),
                )
            )
            assert row["label_value_correct"] is None
            assert row["label_automation_safe"] is None
            assert row["estimator_eligible"] is False
            assert row["exclusion_reason"] == "no_produced_value"

    def test_extracted_invalid_never_automation_safe_even_when_raw_matches(self):
        row = _row(
            _record(
                outcome="missed",
                pred_status="extracted_invalid",
                miss_reason="invalid",
                gt_raw="100",
                pred_raw="100",
                serving=_serving(status="extracted_invalid"),
            )
        )
        assert row["status"] == "extracted_invalid"
        assert row["label_value_correct"] is None
        assert row["label_automation_safe"] == 0
        assert row["estimator_eligible"] is False
        assert row["exclusion_reason"] == "no_typed_value"
        assert row["pred_raw"] == row["gt_raw"] == "100"

    def test_needs_review_with_value_is_eligible_but_not_automation_safe(self):
        row = _row(_record(outcome="correct", pred_status="needs_review"))
        assert row["label_value_correct"] == 1
        assert row["label_automation_safe"] == 0
        assert row["estimator_eligible"] is True

    def test_document_error_blocks_automation_safety(self):
        serving = _serving(doc_codes=("arithmetic_mismatch",), error_count=1)
        row = _row(_record(outcome="correct", serving=serving))
        assert row["label_value_correct"] == 1
        assert row["label_automation_safe"] == 0
        assert row["doc_error_issue_count"] == 1

    def test_field_assignment_mismatch_blocks_automation_safety(self):
        row = _row(
            _record(
                outcome="correct",
                field_codes=("field_assignment_mismatch",),
            )
        )
        assert row["label_automation_safe"] == 0
        assert row["estimator_eligible"] is True

    def test_evidence_state_does_not_change_automation_label(self):
        labels = {}
        for state in (True, False, None):
            serving = _serving(evidence_found=state)
            row = _row(_record(outcome="correct", serving=serving))
            labels[state] = (row["label_value_correct"], row["label_automation_safe"])
        assert set(labels.values()) == {(1, 1)}

    def test_skipped_line_items_is_field_not_scored(self):
        row = _row(
            _record(
                field="line_items",
                outcome="skipped",
                skip_reason="line_item_comparison_not_implemented_milestone3",
                serving=_serving(field="line_items", status="missing", evidence_found=None),
                gt_status="validated",
                gt_value=None,
            ),
            field="line_items",
        )
        assert row["label_value_correct"] is None
        assert row["estimator_eligible"] is False
        assert row["exclusion_reason"] == "field_not_scored"

    def test_value_correct_label_mapping(self):
        assert value_correct_label("correct") == 1
        assert value_correct_label("incorrect") == 0
        assert value_correct_label("false_positive") == 0
        assert value_correct_label("missed") is None
        assert value_correct_label("skipped") is None


class TestFailuresAndLegacy:
    def test_completed_record_without_serving_fails_closed(self):
        record = _record(serving=None)
        with pytest.raises(ValueError, match="serving metadata"):
            _row(record)

    def test_failed_pipeline_rows_are_retained_and_excluded(self):
        record = _record(
            fail=True,
            outcome="missed",
            pred_status="missing",
            serving=None,
            miss_reason="pipeline_failure",
        )
        row = _row(record)
        assert row["status"] == "missing"
        assert row["estimator_eligible"] is False
        assert row["exclusion_reason"] == "no_produced_value"
        assert row["_pipeline_failed"] is True


# ---------------------------------------------------------------------------
# Leakage and feature integrity
# ---------------------------------------------------------------------------


class TestLeakageAndFeatureIntegrity:
    def test_forbidden_columns_rejected(self):
        serving = _serving()
        for column in (
            "document_id",
            "outcome",
            "label_value_correct",
            "gt_raw",
            "pred_raw",
            "evidence_source_text",
            "backend",
            "split",
        ):
            bad = {**serving, column: "x"}
            with pytest.raises(LeakageError):
                validate_serving_inputs(bad)

    def test_unknown_column_rejected(self):
        with pytest.raises(LeakageError):
            validate_serving_inputs({**_serving(), "mystery": 1})

    @pytest.mark.parametrize(
        "override",
        [
            {"evidence_found": 1},
            {"evidence_found": "true"},
            {"ocr_conf": "0.5"},
            {"ocr_conf": float("nan")},
            {"ocr_conf": 1.5},
            {"ocr_conf": -0.2},
            {"raw_len": -1},
            {"raw_len": "3"},
            {"doc_error_issue_count": 1.5},
            {"status": "unknown_status"},
            {"source_type": "magic"},
            {"preprocess_applied": "yes"},
            {"field_issue_codes": "ambiguous_amount"},
        ],
    )
    def test_wrong_types_rejected(self, override):
        serving = {**_serving(), **override}
        with pytest.raises(ValueError):
            validate_serving_inputs(serving)

    def test_missing_required_serving_input_rejected(self):
        serving = serving_from_row(_row(_record(outcome="correct")))
        del serving["evidence_found"]
        with pytest.raises(ValueError):
            validate_serving_inputs(serving)

    def test_features_ignore_evaluation_only_columns(self):
        row = _row(_record(outcome="correct"))
        matrix_a, names = build_feature_matrix([row])
        mutated = dict(row)
        mutated.update(
            {
                "outcome": "incorrect",
                "label_value_correct": 0,
                "label_automation_safe": 0,
                "gt_value": "999",
                "pred_value": "999",
                "gt_raw": "999",
                "pred_raw": "999",
                "evidence_source_text": "different text",
                "document_id": "cord:other",
            }
        )
        matrix_b, _ = build_feature_matrix([mutated])
        assert matrix_a == matrix_b
        assert list(names) == list(FEATURE_ALLOWLIST)

    def test_numeric_evidence_is_rejected_by_schema_builder(self):
        row = _row(_record(outcome="correct"))
        row["evidence_found"] = 1
        with pytest.raises(ValueError):
            build_feature_matrix([row])

    def test_matrix_validation_rejects_non_finite_and_wrong_types(self):
        base = [0.0] * len(FEATURE_ALLOWLIST)
        with pytest.raises(ValueError):
            validate_feature_matrix([[float("nan")] + base[1:]])
        with pytest.raises(ValueError):
            validate_feature_matrix([[float("inf")] + base[1:]])
        with pytest.raises(ValueError):
            validate_feature_matrix([[True] + base[1:]])
        with pytest.raises(ValueError):
            validate_feature_matrix([base[:-1]])
        with pytest.raises(ValueError):
            validate_feature_matrix([base], feature_names=list("x" * len(base)))

    def test_matrix_is_deterministic_and_has_allowlisted_size(self):
        rows = [
            _row(_record(outcome="correct")),
            _row(_record(outcome="incorrect", pred_status="validated")),
        ]
        first, names = build_feature_matrix(rows)
        second, _ = build_feature_matrix(rows)
        assert first == second
        assert len(names) == 35
        for values in first:
            assert len(values) == len(names)
            assert all(math.isfinite(v) for v in values)

    def test_shared_features_match_sroie_builder(self):
        row = _row(
            _record(
                outcome="correct",
                serving=_serving(
                    field="subtotal",
                    status="validated",
                    ocr_conf=0.77,
                    issue_codes=("ambiguous_amount",),
                    doc_codes=("arithmetic_mismatch",),
                    error_count=1,
                    raw_len=5,
                ),
            ),
            field="subtotal",
        )
        matrix, names = build_feature_matrix([row])
        feats = dict(zip(names, matrix[0], strict=True))
        sroie = build_sroie_features(
            "subtotal",
            pred_status="validated",
            ocr_confidence=0.77,
            field_issue_codes=["ambiguous_amount"],
            doc_issue_codes=["arithmetic_mismatch"],
            raw_len=5,
        )
        for name in SROIE_FEATURE_NAMES:
            assert feats[name] == sroie[name]
        assert feats["f_subtotal"] == 1.0

    def test_allowlist_constant_is_unchanged(self):
        assert tuple(FEATURE_ALLOWLIST) == tuple(SCHEMA_ALLOWLIST)
        assert len(FEATURE_ALLOWLIST) == 35
        assert "backend" not in FEATURE_ALLOWLIST


# ---------------------------------------------------------------------------
# Baselines, automation gate and threshold selection
# ---------------------------------------------------------------------------


def _automation_rows(evidence_found, count=3, score_rows=None):
    rows = []
    for i in range(count):
        rows.append(
            {
                "document_id": f"cord:doc{i}",
                "extraction_run_id": "run:test",
                "field": "total",
                "status": "extracted",
                "evidence_found": evidence_found,
                "doc_issue_codes": [],
                "doc_error_issue_count": 0,
                "estimator_eligible": True,
                "label_value_correct": 1,
                "outcome": "correct",
            }
        )
    return rows


class TestSelectiveAutomation:
    def test_high_score_cannot_approve_ungrounded_value(self):
        for evidence in (None, False):
            rows = _automation_rows(evidence)
            scores = [0.999] * len(rows)
            decisions = automation_decisions(rows, scores, 0.5)
            summary = summarize_automation(rows, decisions)
            assert summary["accepted_fields"] == 0
            assert summary["auto_approved_documents"] == 0
            for key, decision in decisions["field_decisions"].items():
                assert decision == "review"
                assert key[2] == "total"

    def test_grounded_high_score_is_accepted(self):
        rows = _automation_rows(True)
        scores = [0.95] * len(rows)
        decisions = automation_decisions(rows, scores, 0.5)
        summary = summarize_automation(rows, decisions)
        assert summary["accepted_fields"] == 3
        assert summary["accepted_field_error_rate"] == 0.0
        assert summary["auto_approved_documents"] == 3
        assert summary["document_auto_approval_rate"] == 1.0

    def test_score_below_threshold_goes_to_review(self):
        rows = _automation_rows(True)
        scores = [0.2] * len(rows)
        summary = summarize_automation(
            rows, automation_decisions(rows, scores, 0.5)
        )
        assert summary["accepted_fields"] == 0

    def test_evidence_gate_holds_for_every_source(self):
        rows = _automation_rows(None)
        scores = [1.0, 1.0, 1.0]
        decisions = automation_decisions(rows, scores, 0.0)
        assert all(d == "review" for d in decisions["field_decisions"].values())

    def test_threshold_selection_uses_given_rows_only(self):
        rows = []
        scores = []
        for i in range(25):
            doc = f"cord:doc{i // 2}"
            good = i < 20
            rows.append(
                {
                    "document_id": doc,
                    "extraction_run_id": "run:test",
                    "field": "total",
                    "status": "extracted",
                    "evidence_found": True,
                    "doc_issue_codes": [],
                    "doc_error_issue_count": 0,
                    "estimator_eligible": True,
                    "label_value_correct": 1 if good else 0,
                    "outcome": "correct" if good else "incorrect",
                }
            )
            scores.append(0.9 if good else 0.2)
        selection = select_operating_threshold(
            rows,
            scores,
            threshold_grid=[0.0, 0.5, 0.8],
            target_error_rate=0.05,
            min_accepted=10,
        )
        assert selection["target_met"] is True
        assert selection["selected"]["threshold"] == 0.5
        assert selection["selected"]["accepted_fields"] == 20
        assert selection["selected"]["accepted_field_error_rate"] == 0.0
        again = select_operating_threshold(
            rows,
            scores,
            threshold_grid=[0.0, 0.5, 0.8],
            target_error_rate=0.05,
            min_accepted=10,
        )
        assert again == selection

    def test_threshold_selection_falls_back_honestly(self):
        rows = []
        scores = []
        for i in range(20):
            rows.append(
                {
                    "document_id": f"cord:doc{i}",
                    "extraction_run_id": "run:test",
                    "field": "total",
                    "status": "extracted",
                    "evidence_found": True,
                    "doc_issue_codes": [],
                    "doc_error_issue_count": 0,
                    "estimator_eligible": True,
                    "label_value_correct": 1 if i % 2 == 0 else 0,
                    "outcome": "correct" if i % 2 == 0 else "incorrect",
                }
            )
            scores.append(0.8 if i % 2 == 0 else 0.6)
        selection = select_operating_threshold(
            rows,
            scores,
            threshold_grid=[0.0, 0.5, 0.9],
            target_error_rate=0.05,
            min_accepted=10,
        )
        assert selection["target_met"] is False
        assert selection["selected"]["threshold"] == 0.0
        assert selection["selected"]["accepted_field_error_rate"] == 0.5
        assert selection["selected"]["accepted_fields"] == 20


class TestReproducibilityAndBootstrap:
    def test_logistic_fit_is_reproducible(self):
        matrix = [
            [1.0, 0.0, 0.2],
            [0.0, 1.0, 0.8],
            [1.0, 1.0, 0.1],
            [0.0, 0.0, 0.9],
        ]
        labels = [1, 0, 1, 0]
        names = ["a", "b", "c"]
        first = train_logistic(matrix, labels, names, l2=1.0, seed=7)
        second = train_logistic(matrix, labels, names, l2=1.0, seed=7)
        assert first.coef == second.coef
        assert first.intercept == second.intercept

    def test_bootstrap_ratio_point_and_determinism(self):
        docs = ["d1", "d1", "d2", "d3", "d3"]
        numer = [1.0, 0.0, 1.0, 0.0, 1.0]
        denom = [1.0, 1.0, 1.0, 1.0, 1.0]
        first = bootstrap_ratio(
            docs, numer, denom, n_resamples=100, seed=11
        )
        second = bootstrap_ratio(
            docs, numer, denom, n_resamples=100, seed=11
        )
        assert first == second
        assert first["point"] == pytest.approx(3 / 5)
        assert first["ci_low"] <= first["point"] <= first["ci_high"]

    def test_sroie_model_applies_without_retraining(self):
        model_path = REPO_ROOT / "reports/reliability_crossfit_v1/model.json"
        from app.calibration.estimator import ReliabilityModel

        model = ReliabilityModel.load(model_path)
        row = _row(_record(outcome="correct"))
        scores = score_sroie_model([row], model)
        assert len(scores) == 1
        assert 0.0 <= scores[0] <= 1.0
        assert model.feature_names == list(SROIE_FEATURE_NAMES)

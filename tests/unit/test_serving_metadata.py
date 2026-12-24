"""Round-trip tests for serving-time metadata (Sprint 8 M2)."""

from __future__ import annotations

import json
from decimal import Decimal
from typing import Any

import pytest

from app.calibration.schema import (
    FEATURE_ALLOWLIST,
    FORBIDDEN_FEATURE_COLUMNS,
    build_features_v2,
)
from app.common.contracts import (
    DocumentType,
    ExtractedDocument,
    ExtractionMetadata,
    FieldEvidence,
    FieldStatus,
    FieldValue,
    IssueSeverity,
    ValidationIssue,
)
from app.evaluation.runner import PredictionInput, evaluate_pairs
from app.evaluation.serving_metadata import (
    SERVING_METADATA_VERSION,
    build_serving_metadata,
    serving_feature_inputs,
    serving_metadata_from_record,
)


def _all_keys(node: Any) -> set[str]:
    """Every dictionary key in a nested JSON-like structure."""
    if isinstance(node, dict):
        out = set(node)
        for value in node.values():
            out |= _all_keys(value)
        return out
    if isinstance(node, list):
        return {key for item in node for key in _all_keys(item)}
    return set()


def make_pred(**overrides: Any) -> ExtractedDocument:
    base: dict[str, Any] = {
        "document_id": "cord:receipt_9001",
        "document_type": DocumentType.RECEIPT,
        "supplier_name": FieldValue[str].needs_review(
            value="Depot",
            raw_value="Depot",
            evidence=FieldEvidence(
                method="vlm_json", source_type="vlm", evidence_found=None
            ),
        ),
        "tax": FieldValue[Decimal].invalid(
            "12,3x",
            evidence=FieldEvidence(
                method="rule_based:v0.1.0",
                source_text="TAX 12,3x",
                source_type="ocr",
                evidence_found=False,
                ocr_confidence=0.41,
            ),
        ),
        "total": FieldValue[Decimal].validated(
            Decimal("39.96"),
            raw_value="39.96",
            evidence=FieldEvidence(
                method="rule_based:v0.1.0",
                source_text="TOTAL 39.96",
                locator="p0:l3",
                source_type="ocr",
                evidence_found=True,
                ocr_confidence=0.93,
                alternatives=[{"value": "3996", "score": 0.4}],
            ),
        ),
        "metadata": ExtractionMetadata(
            backend="rule_based",
            backend_version="0.1.0",
            extra={
                "ocr_engine": "tesseract",
                "ocr_engine_version": "5.4.0",
                "ocr_line_count": 12,
                "ocr_selected_candidates": ["autocontrast"],
                "ocr_preprocess_comparison": {
                    "total": {
                        "corroborated": True,
                        "original_ocr_support": True,
                        "original_candidate_flagged": False,
                        "preprocessed_value": "39.96",
                        "original_value": "39.96",
                    }
                },
                "document_type_note": "not persisted",
            },
        ),
        "validation_issues": [
            ValidationIssue(
                field=None, code="arithmetic_mismatch", message="residual",
                severity=IssueSeverity.ERROR,
            ),
            ValidationIssue(
                field="tax", code="ambiguous_amount", message="ambiguous tax",
                severity=IssueSeverity.WARNING,
            ),
        ],
    }
    base.update(overrides)
    return ExtractedDocument(**base)


class TestServingMetadata:
    def test_version_and_backend_identity(self):
        meta = build_serving_metadata(make_pred())
        assert meta["available"] is True
        assert meta["schema_version"] == SERVING_METADATA_VERSION
        assert meta["backend"]["name"] == "rule_based"
        assert meta["backend"]["version"] == "0.1.0"
        assert meta["ocr"]["engine"] == "tesseract"
        assert meta["ocr"]["engine_version"] == "5.4.0"
        assert meta["ocr"]["line_count"] == 12

    def test_field_evidence_tristate(self):
        meta = build_serving_metadata(make_pred())
        assert meta["fields"]["total"]["evidence_found"] is True
        assert meta["fields"]["total"]["evidence_checked"] is True
        assert meta["fields"]["tax"]["evidence_found"] is False
        assert meta["fields"]["supplier_name"]["evidence_found"] is None
        assert meta["fields"]["supplier_name"]["evidence_checked"] is False
        assert meta["fields"]["document_date"]["has_evidence"] is False

    def test_evidence_availability_and_alternatives(self):
        meta = build_serving_metadata(make_pred())
        total = meta["fields"]["total"]
        assert total["has_evidence"] is True
        assert total["alternatives_count"] == 1
        assert total["source_type"] == "ocr"
        assert total["ocr_confidence"] == 0.93
        assert total["has_ocr_confidence"] is True
        assert meta["fields"]["supplier_name"]["has_ocr_confidence"] is False

    def test_validation_counts_and_field_codes(self):
        meta = build_serving_metadata(make_pred())
        assert meta["validation"]["error_count"] == 1
        assert meta["validation"]["warning_count"] == 1
        assert meta["validation"]["issue_count"] == 2
        assert meta["validation"]["error_codes"] == ["arithmetic_mismatch"]
        assert meta["fields"]["tax"]["issue_codes"] == ["ambiguous_amount"]
        assert meta["fields"]["total"]["issue_codes"] == []

    def test_preprocess_selection_and_corroboration(self):
        meta = build_serving_metadata(make_pred())
        assert meta["preprocess"]["available"] is True
        assert meta["preprocess"]["selected_candidates"] == ["autocontrast"]
        assert meta["preprocess"]["applied"] is True
        assert meta["preprocess"]["comparison"]["total"]["corroborated"] is True
        assert "preprocessed_value" not in meta["preprocess"]["comparison"]["total"]

    def test_missing_metadata_is_reported_not_invented(self):
        doc = make_pred(metadata=ExtractionMetadata(backend="vlm_json"))
        meta = build_serving_metadata(doc)
        assert meta["ocr"]["engine"] is None
        assert meta["preprocess"]["available"] is False
        assert meta["preprocess"]["applied"] is None
        assert "ocr_engine" in meta["missing_metadata_keys"]
        assert "ocr_selected_candidates" in meta["missing_metadata_keys"]

    def test_extra_allowlist_blocks_unknown_keys(self):
        meta = build_serving_metadata(make_pred())
        assert "document_type_note" not in json.dumps(meta)

    def test_original_image_candidate_is_not_applied(self):
        doc = make_pred(
            metadata=ExtractionMetadata(
                backend="rule_based", extra={"ocr_selected_candidates": ["original"]}
            )
        )
        assert build_serving_metadata(doc)["preprocess"]["applied"] is False

    def test_source_text_and_values_are_not_persisted(self):
        meta = build_serving_metadata(make_pred())
        blob = json.dumps(meta)
        assert "TOTAL 39.96" not in blob
        assert "3996" not in blob

    def test_no_label_or_ground_truth_column_names(self):
        meta = build_serving_metadata(make_pred())
        forbidden = {
            "document_id",
            "extraction_run_id",
            "label_value_correct",
            "label_automation_safe",
            "outcome",
            "gt_value",
            "gt_raw",
            "pred_raw",
            "pred_value",
            "evidence_source_text",
        }
        assert forbidden <= FORBIDDEN_FEATURE_COLUMNS
        assert _all_keys(meta) & forbidden == set()


class TestFeatureReconstruction:
    def test_inputs_match_the_schema_columns(self):
        meta = build_serving_metadata(make_pred())
        inputs = serving_feature_inputs(meta, "total")
        assert set(inputs) == {
            "field",
            "status",
            "ocr_conf",
            "field_issue_codes",
            "doc_issue_codes",
            "doc_error_issue_count",
            "raw_len",
            "evidence_found",
            "source_type",
            "preprocess_applied",
        }
        assert inputs["status"] == "validated"
        assert inputs["ocr_conf"] == 0.93
        assert inputs["raw_len"] == 5
        assert inputs["doc_issue_codes"] == ["arithmetic_mismatch", "ambiguous_amount"]
        assert inputs["doc_error_issue_count"] == 1
        assert inputs["preprocess_applied"] is True

    def test_features_build_from_persisted_metadata(self):
        meta = build_serving_metadata(make_pred())
        features = build_features_v2(serving_feature_inputs(meta, "total"))
        assert tuple(features) == FEATURE_ALLOWLIST
        assert features["status_validated"] == 1.0
        assert features["evidence_grounded"] == 1.0
        assert features["source_ocr"] == 1.0
        assert features["preprocess_applied"] == 1.0
        assert features["doc_error_issue_count"] == 1.0
        assert features["doc_arith_error"] == 1.0
        assert features["is_money"] == 1.0
        assert features["f_total"] == 1.0

    def test_unchecked_evidence_stays_unchecked(self):
        meta = build_serving_metadata(make_pred())
        features = build_features_v2(serving_feature_inputs(meta, "supplier_name"))
        assert features["evidence_unchecked"] == 1.0
        assert features["evidence_grounded"] == 0.0
        assert features["source_vlm"] == 1.0
        assert features["status_needs_review"] == 1.0

    def test_unsupported_evidence_is_unsupported(self):
        meta = build_serving_metadata(make_pred())
        features = build_features_v2(serving_feature_inputs(meta, "tax"))
        assert features["evidence_unsupported"] == 1.0
        assert features["evidence_unchecked"] == 0.0
        assert features["ocr_conf"] == pytest.approx(0.41)

    def test_json_round_trip_preserves_features(self):
        doc = make_pred()
        restored = ExtractedDocument.model_validate_json(doc.model_dump_json())
        first = build_serving_metadata(doc)
        second = build_serving_metadata(restored)
        assert second == first
        for name in ("total", "tax", "supplier_name"):
            assert build_features_v2(
                serving_feature_inputs(second, name)
            ) == build_features_v2(serving_feature_inputs(first, name))


class TestLegacyRecords:
    def test_record_without_serving_block_fails_safely(self):
        record = {"document_id": "d1", "inference": {"fields": {}}}
        serving = serving_metadata_from_record(record)
        assert serving["available"] is False
        assert "predates" in serving["reason"]
        assert serving["missing_metadata_keys"] == ["inference.serving"]

    def test_legacy_record_cannot_build_features(self):
        serving = serving_metadata_from_record({"inference": {}})
        with pytest.raises(ValueError, match="unavailable"):
            serving_feature_inputs(serving, "total")

    def test_unknown_field_is_rejected(self):
        serving = build_serving_metadata(make_pred())
        with pytest.raises(ValueError, match="field"):
            serving_feature_inputs(serving, "not_a_field")

    def test_old_inference_block_still_reads(self):
        record = {
            "document_id": "d1",
            "inference": {"backend": "rule_based", "fields": {"total": {"status": "validated"}}},
            "ground_truth": {"fields": {}},
        }
        assert serving_metadata_from_record(record)["available"] is False


class TestRunnerIntegration:
    def _gt(self, **overrides: Any) -> ExtractedDocument:
        base: dict[str, Any] = {
            "document_id": "gt:9001",
            "metadata": ExtractionMetadata(
                backend="gt", is_ground_truth=True, annotated_fields=["total"]
            ),
            "total": FieldValue[Decimal].validated(Decimal("39.96"), raw_value="39.96"),
        }
        base.update(overrides)
        return ExtractedDocument(**base)

    def test_prediction_record_carries_serving_block(self):
        pred = make_pred()
        result = evaluate_pairs([PredictionInput(ground_truth=self._gt(), prediction=pred)])
        record = result.per_document[0]
        assert record["inference"]["serving"] == build_serving_metadata(pred)
        assert record["ground_truth"]["fields"]["total"]["value"] == "39.96"

    def test_serving_block_contains_no_ground_truth_or_labels(self):
        result = evaluate_pairs(
            [PredictionInput(ground_truth=self._gt(), prediction=make_pred())]
        )
        blob = json.dumps(result.per_document[0]["inference"]["serving"])
        for token in ("gt_", "label_value_correct", "label_automation_safe", "outcome"):
            assert token not in blob

    def test_failed_document_has_no_serving_block(self):
        result = evaluate_pairs(
            [
                PredictionInput(
                    ground_truth=self._gt(),
                    prediction=None,
                    pipeline_status="failed",
                    failure_stage="ingest",
                    failure_reason="missing file",
                )
            ]
        )
        assert result.per_document[0]["inference"]["serving"] is None

    def test_field_status_is_preserved(self):
        assert make_pred().tax.status is FieldStatus.EXTRACTED_INVALID

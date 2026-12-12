"""Tests for experiment artifacts and report generation (no dataset, no OCR)."""

from __future__ import annotations

import json
from decimal import Decimal
from pathlib import Path

import pytest

from app.common.contracts import (
    DocumentType,
    ExtractedDocument,
    ExtractionMetadata,
    FieldEvidence,
    FieldValue,
)
from app.evaluation.artifacts import (
    ArtifactError,
    build_failure_analysis,
    build_metrics,
    collect_environment,
    write_experiment,
)
from app.evaluation.runner import PredictionInput, evaluate_pairs


def _doc(doc_id: str, total: str | None, *, annotated=("total",)) -> ExtractedDocument:
    total_field = (
        FieldValue.validated(
            Decimal(total),
            raw_value=total,
            evidence=FieldEvidence(method="regex", locator="p0:l1", source_text="TOTAL 5.00"),
        )
        if total is not None
        else FieldValue.missing()
    )
    return ExtractedDocument(
        document_id=doc_id,
        document_type=DocumentType.RECEIPT,
        total=total_field,
        metadata=ExtractionMetadata(
            backend="rule_based",
            backend_version="0.1.0",
            annotated_fields=list(annotated),
        ),
    )


def _minimal_artifacts() -> dict[str, object]:
    summary = {
        "documents": {
            "n_documents": 1,
            "n_pipeline_failures": 0,
            "n_docs_with_gt_unparseable": 0,
            "n_em_scoreable": 1,
            "n_exact_match": 1,
            "exact_match_rate": 1.0,
        },
        "fields": {
            "total": {
                "n_scored": 1,
                "counts": {
                    "correct": 1,
                    "correct_absent": 0,
                    "incorrect": 0,
                    "missed": 0,
                    "false_positive": 0,
                    "gt_unparseable": 0,
                    "skipped": 0,
                },
                "missed_by_reason": {},
                "accuracy": 1.0,
                "precision": 1.0,
                "precision_denominator": 1,
                "recall": 1.0,
                "recall_denominator": 1,
                "f1": 1.0,
                "coverage": 1.0,
                "coverage_denominator": 1,
            }
        },
        "latency_ms": {"n": 1, "extract": {"n": 1, "mean_ms": 1.0, "p50_ms": 1.0,
                                           "p95_ms": 1.0, "total_ms": 1.0}},
        "comparison_policy": {"normalization": "casefold_whitespace",
                              "amount_tolerance": "0"},
    }
    run_config = {
        "experiment_id": "test_exp",
        "dataset": "sroie",
        "split": "validation",
        "manifest_assignment_hash": "abc",
        "backend": {"extractor": {"name": "rule_based", "version": "0.1.0"},
                    "ocr_engine": None},
        "evaluation": {"normalization": "casefold_whitespace"},
        "seed": {"split": 42},
        "thresholds": {"available": False, "reason": "none supplied"},
        "git": {"commit": "0" * 40, "dirty": False},
    }
    prediction = {
        "document_id": "sroie:1",
        "pipeline": {"status": "completed", "timings_ms": {}},
        "inference": {
            "document_type": "receipt",
            "fields": {
                "total": {
                    "status": "validated",
                    "value": "5.00",
                    "raw_value": "5.00",
                    "evidence": {"method": "regex", "locator": "p0:l1"},
                    "confidence": None,
                    "confidence_reason": "no model",
                }
            },
            "confidence_available": False,
            "routing_available": False,
        },
        "ground_truth": {
            "document_id": "sroie:1",
            "document_type": "receipt",
            "fields": {"total": {"status": "validated", "value": "5.00", "raw_value": "5.00"}},
        },
        "fields": {"total": {"outcome": "correct", "pred_raw": "5.00", "gt_raw": "5.00"}},
    }
    return {
        "run_config": run_config,
        "predictions": [prediction],
        "summary": summary,
        "metrics": build_metrics(summary),
        "failure_analysis": build_failure_analysis([prediction], summary),
        "environment": collect_environment(git={}, ocr={}, model={}),
    }


class TestPredictionSchema:
    def test_inference_never_contains_evaluation_labels(self) -> None:
        gt = _doc("sroie:1", "5.00")
        pred = _doc("sroie:1", "5.00")
        result = evaluate_pairs([PredictionInput(ground_truth=gt, prediction=pred)])
        row = result.per_document[0]

        assert row["fields"]["total"]["outcome"] == "correct"
        inference = row["inference"]
        assert inference["fields"]["total"]["value"] == "5.00"
        assert inference["fields"]["total"]["evidence"]["method"] == "regex"
        assert "outcome" not in json.dumps(inference)
        assert "gt_" not in json.dumps(inference)
        assert row["ground_truth"]["fields"]["total"]["value"] == "5.00"

    def test_failed_document_has_no_inference_value(self) -> None:
        gt = _doc("sroie:2", "5.00")
        result = evaluate_pairs(
            [
                PredictionInput(
                    ground_truth=gt,
                    prediction=None,
                    pipeline_status="failed",
                    failure_stage="ocr",
                    failure_reason="engine_unavailable",
                )
            ]
        )
        row = result.per_document[0]
        assert row["fields"]["total"]["outcome"] == "missed"
        assert row["inference"]["fields"]["total"]["value"] is None


class TestFailureAnalysis:
    def test_categories_are_counted_from_outcomes(self) -> None:
        summary = {"documents": {"n_documents": 3, "n_pipeline_failures": 1}}
        rows = [
            {
                "document_id": "d1",
                "pipeline": {"status": "completed"},
                "fields": {
                    "total": {"outcome": "missed", "miss_reason": "not_extracted"},
                    "document_date": {"outcome": "incorrect", "pred_raw": "x", "gt_raw": "y"},
                },
            },
            {
                "document_id": "d2",
                "pipeline": {"status": "completed"},
                "fields": {
                    "total": {"outcome": "incorrect", "pred_raw": "5.00", "gt_raw": "5.00"},
                },
            },
            {
                "document_id": "d3",
                "pipeline": {"status": "failed", "failure_stage": "ocr",
                             "failure_reason": "engine_unavailable"},
                "fields": {"total": {"outcome": "missed", "miss_reason": "pipeline_failure"}},
            },
        ]
        fa = build_failure_analysis(rows, summary)
        assert fa["categories"]["pipeline_failures"] == 1
        assert fa["categories"]["field_misses"] == 2
        assert fa["categories"]["field_incorrect"] == 2
        assert fa["categories"]["normalization_mismatches"] == 1
        assert fa["pipeline_failures_by_stage"] == {"ocr": 1}
        assert fa["ocr_failures"]["pipeline_stage_ocr"] == 1
        assert fa["missing_fields"]["total"]["count"] == 2


class TestWriter:
    def test_writes_all_six_files_deterministically(self, tmp_path: Path) -> None:
        a = tmp_path / "a"
        b = tmp_path / "b"
        write_experiment(a, **_minimal_artifacts())
        write_experiment(b, **_minimal_artifacts())

        expected = {
            "run_config.json", "predictions.jsonl", "summary.json",
            "metrics.json", "failure_analysis.json", "environment.json",
        }
        assert {p.name for p in a.iterdir()} == expected
        for name in expected:
            assert (a / name).read_bytes() == (b / name).read_bytes(), name
            assert not (a / f".{name}.tmp").exists()
        assert json.loads((a / "summary.json").read_text())["schema_version"]

    def test_missing_section_fails_before_writing(self, tmp_path: Path) -> None:
        artifacts = _minimal_artifacts()
        del artifacts["run_config"]["git"]  # type: ignore[index]
        out = tmp_path / "bad"
        with pytest.raises(ArtifactError, match="missing required keys"):
            write_experiment(out, **artifacts)  # type: ignore[arg-type]
        assert not out.exists()

    def test_empty_predictions_rejected(self, tmp_path: Path) -> None:
        artifacts = _minimal_artifacts()
        artifacts["predictions"] = []
        with pytest.raises(ArtifactError, match="at least one record"):
            write_experiment(tmp_path / "empty", **artifacts)  # type: ignore[arg-type]

    def test_metrics_mark_unavailable_sections(self) -> None:
        metrics = build_metrics(_minimal_artifacts()["summary"])  # type: ignore[arg-type]
        assert metrics["reliability"]["available"] is False
        assert metrics["reliability"]["reason"]
        assert metrics["routing"]["available"] is False
        assert metrics["denominators"]["fields"]["total"]["n_scored"] == 1

    def test_environment_has_required_sections(self) -> None:
        env = collect_environment(
            git={"commit": "abc"}, ocr={"engine": "tesseract", "version": "5.3.0"},
            model={"id": None, "revision": None}, device="cpu",
        )
        for key in ("python", "os", "dependencies", "ocr", "model", "hardware",
                    "device", "git"):
            assert key in env
        assert env["device"] == "cpu"


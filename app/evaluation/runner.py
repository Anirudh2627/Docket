"""Evaluation runner: turns (ground truth, prediction) pairs into
machine-readable results — one JSONL record per document plus an aggregate
summary dict. Raw predictions, normalized predictions, ground truth, and
summaries are kept in distinct sections of each record.

Latency comes from *measured* pipeline timings. Cost per document is only
reported when actual pricing or measured resource consumption exists — for
local CPU inference we report timings and state that no per-document API
price applies (never a fabricated number).
"""

from __future__ import annotations

import statistics
from dataclasses import dataclass, field
from datetime import date, datetime
from decimal import Decimal
from typing import Any

from app.common.contracts import ExtractedDocument
from app.evaluation.metrics import (
    DocumentComparison,
    aggregate,
    compare_document,
)
from app.evaluation.normalizers import ComparisonPolicy
from app.evaluation.serving_metadata import build_serving_metadata

__all__ = [
    "EvaluationResult",
    "PredictionInput",
    "evaluate_pairs",
    "latency_stats",
]


@dataclass
class PredictionInput:
    """One evaluation unit: GT plus the pipeline's output for it.

    ``prediction`` is None exactly when the pipeline FAILED for the document;
    ``pipeline_meta`` then carries stage/reason so failures remain visible in
    every aggregate.
    """

    ground_truth: ExtractedDocument
    prediction: ExtractedDocument | None
    pipeline_status: str = "completed"
    failure_stage: str | None = None
    failure_reason: str | None = None
    pipeline_document_id: str | None = None
    timings_ms: dict[str, float] = field(default_factory=dict)


@dataclass
class EvaluationResult:
    comparisons: list[DocumentComparison]
    per_document: list[dict[str, Any]]
    summary: dict[str, Any]


def latency_stats(
    timings: list[dict[str, float]],
) -> dict[str, Any]:
    """mean/p50/p95 per stage over documents that have timings (measured)."""
    if not timings:
        return {"n": 0}
    stages = sorted({k for t in timings for k in t})
    out: dict[str, Any] = {"n": len(timings)}
    for stage in stages:
        values = sorted(t[stage] for t in timings if stage in t)
        if not values:
            continue
        out[stage] = {
            "n": len(values),
            "mean_ms": round(statistics.fmean(values), 2),
            "p50_ms": round(statistics.median(values), 2),
            "p95_ms": round(values[max(0, int(round(0.95 * (len(values) - 1))))], 2),
            "total_ms": round(sum(values), 2),
        }
    return out


def _serialize_value(value: Any) -> Any:
    """JSON-safe typed value (Decimal/date stay exact strings)."""
    if value is None:
        return None
    if isinstance(value, Decimal):
        return str(value)
    if isinstance(value, (date, datetime)):
        return value.isoformat()
    if isinstance(value, list):
        return [
            item.model_dump(mode="json") if hasattr(item, "model_dump") else item
            for item in value
        ]
    return value


def _evidence_dict(evidence: Any) -> dict[str, Any] | None:
    if evidence is None:
        return None
    return evidence.model_dump(mode="json")


def evaluate_pairs(
    pairs: list[PredictionInput],
    *,
    policy: ComparisonPolicy | None = None,
    run_meta: dict[str, Any] | None = None,
) -> EvaluationResult:
    """Evaluate all pairs; deterministic ordering is the caller's input order."""
    policy = policy or ComparisonPolicy()
    if not pairs:
        raise ValueError("evaluate_pairs requires at least one pair")

    comparisons: list[DocumentComparison] = []
    per_document: list[dict[str, Any]] = []
    timings: list[dict[str, float]] = []
    for pair in pairs:
        failed = pair.prediction is None or pair.pipeline_status != "completed"
        comp = compare_document(
            pair.ground_truth, pair.prediction, policy=policy, pipeline_failed=failed
        )
        comparisons.append(comp)
        if pair.timings_ms:
            timings.append(pair.timings_ms)

        # per-field issue codes and evidence stats from the prediction doc;
        # the reliability estimator (M5) consumes these as features
        issues_by_field: dict[str, list[str]] = {}
        doc_issue_codes: list[str] = []
        doc_issues: list[dict[str, str]] = []
        if pair.prediction is not None:
            for iss in pair.prediction.validation_issues:
                doc_issue_codes.append(iss.code)
                doc_issues.append(
                    {"code": iss.code, "severity": iss.severity.value, "field": iss.field}
                )
                if iss.field:
                    issues_by_field.setdefault(iss.field, []).append(iss.code)

        field_records = {}
        inference_fields: dict[str, Any] = {}
        ground_truth_fields: dict[str, Any] = {}
        for name, fc in comp.fields.items():
            rec = fc.to_dict()
            rec["field_issue_codes"] = issues_by_field.get(name, [])
            ev = getattr(pair.prediction, name).evidence if pair.prediction else None
            rec["pred_evidence"] = (
                {
                    "ocr_confidence": ev.ocr_confidence,
                    "has_source_text": ev.source_text is not None,
                    "evidence_found": ev.evidence_found,
                    "source_type": ev.source_type,
                    "locator": ev.locator,
                }
                if ev is not None
                else None
            )
            field_records[name] = rec

            pred_fv = getattr(pair.prediction, name) if pair.prediction else None
            gt_fv = getattr(pair.ground_truth, name)
            inference_fields[name] = {
                "status": pred_fv.status.value if pred_fv is not None else None,
                "value": _serialize_value(pred_fv.value) if pred_fv is not None else None,
                "raw_value": pred_fv.raw_value if pred_fv is not None else None,
                "evidence": _evidence_dict(pred_fv.evidence) if pred_fv is not None else None,
                # Correctness scores are produced by a reliability model that
                # this extraction run may not have loaded. Never invented.
                "confidence": None,
                "confidence_reason": "no reliability model supplied to the extraction run",
                "routing_decision": None,
                "routing_reason": "no routing policy supplied to the extraction run",
            }
            ground_truth_fields[name] = {
                "status": gt_fv.status.value,
                "value": _serialize_value(gt_fv.value),
                "raw_value": gt_fv.raw_value,
            }

        pred_meta = pair.prediction.metadata if pair.prediction is not None else None
        per_document.append(
            {
                "document_id": comp.document_id,
                "pipeline": {
                    "status": pair.pipeline_status,
                    "failure_stage": pair.failure_stage,
                    "failure_reason": pair.failure_reason,
                    "pipeline_document_id": pair.pipeline_document_id,
                    "timings_ms": {k: round(v, 2) for k, v in pair.timings_ms.items()},
                },
                "exact_match": comp.exact_match,
                "has_gt_unparseable": comp.has_gt_unparseable,
                "pred_issue_codes": doc_issue_codes,
                "pred_issues": doc_issues,
                # Inference: only data derived from the prediction, never the
                # ground-truth comparison. A consumer cannot tune on labels that
                # are absent from this section.
                "inference": {
                    "document_type": (
                        pair.prediction.document_type.value
                        if pair.prediction is not None
                        else None
                    ),
                    "backend": pred_meta.backend if pred_meta is not None else None,
                    "backend_version": (
                        pred_meta.backend_version if pred_meta is not None else None
                    ),
                    "duration_ms": (
                        pred_meta.duration_ms if pred_meta is not None else None
                    ),
                    # Serving-time metadata for the calibration schema: backend
                    # identity, evidence tri-state, preprocessing selection and
                    # validation counts. Prediction-derived only; never labels.
                    "serving": (
                        build_serving_metadata(pair.prediction)
                        if pair.prediction is not None
                        else None
                    ),
                    "fields": inference_fields,
                    "confidence_available": False,
                    "routing_available": False,
                },
                # Ground truth is kept separate from inference for audit and
                # scoring; it must never be fed to a model.
                "ground_truth": {
                    "document_id": pair.ground_truth.document_id,
                    "document_type": pair.ground_truth.document_type.value,
                    "fields": ground_truth_fields,
                },
                # Distinct sections: per-field outcomes with raw predictions,
                # normalized predictions, and ground truth kept separate.
                "fields": field_records,
            }
        )

    agg = aggregate(comparisons)
    agg["documents"]["n_input"] = len(pairs)
    summary: dict[str, Any] = {
        "run": run_meta or {},
        "comparison_policy": {
            "normalization": policy.normalization,
            "amount_tolerance": str(policy.amount_tolerance),
        },
        "documents": agg["documents"],
        "fields": agg["fields"],
        "latency_ms": latency_stats(timings),
        "cost_per_document": {
            "usd": None,
            "note": (
                "Local CPU inference (tesseract): no per-document API pricing applies. "
                "Resource consumption is reported as measured latency above. Populated "
                "only when actual pricing exists (e.g. metered API backends in later "
                "milestones)."
            ),
        },
    }
    return EvaluationResult(
        comparisons=comparisons, per_document=per_document, summary=summary
    )

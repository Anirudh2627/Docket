"""Build routing views from live documents or stored prediction records.

Both paths go through calibration.features.build_features, so offline
threshold work and serving can't drift apart (there's a test that fails if
they do).
"""

from __future__ import annotations

from collections.abc import Collection
from typing import Any

from app.calibration.estimator import ReliabilityModel
from app.calibration.features import build_features
from app.common.contracts import FIELD_NAMES, ExtractedDocument, IssueSeverity
from app.routing.policy import DocumentView, FieldView

VALUE_STATUSES = ("extracted", "validated")


def _score(model: ReliabilityModel | None, feats: dict[str, float]) -> float | None:
    return model.score(feats) if model is not None else None


def view_from_document(
    doc: ExtractedDocument,
    model: ReliabilityModel | None = None,
    *,
    human_reviewed_fields: Collection[str] = (),
    pipeline_failed: bool = False,
    failure_reason: str | None = None,
) -> DocumentView:
    """Serving path: features straight off a validated ExtractedDocument.

    ``human_reviewed_fields`` must come from an authoritative review record
    (for example the service review table), never from free-text evidence
    metadata inside the document.
    """
    reviewed_fields = frozenset(human_reviewed_fields)
    doc_codes = [i.code for i in doc.validation_issues]
    error_codes = [
        i.code for i in doc.validation_issues if i.severity is IssueSeverity.ERROR
    ]
    warn_codes = [
        i.code for i in doc.validation_issues if i.severity is IssueSeverity.WARNING
    ]
    fields: dict[str, FieldView] = {}
    for name in FIELD_NAMES:
        fv = getattr(doc, name)
        status = fv.status.value
        has_value = status in VALUE_STATUSES and fv.value is not None
        if status == "needs_review" and fv.value is not None:
            # Uncertain candidate value: routing treats it as reviewable.
            has_value = True
        score = None
        if has_value:
            field_codes = [i.code for i in doc.validation_issues if i.field == name]
            feats = build_features(
                name,
                pred_status=status,
                ocr_confidence=fv.evidence.ocr_confidence if fv.evidence else None,
                field_issue_codes=field_codes,
                doc_issue_codes=doc_codes,
                raw_len=len(fv.raw_value or ""),
            )
            score = _score(model, feats)
        evidence = fv.evidence
        evidence_found = evidence.evidence_found if evidence else None
        fields[name] = FieldView(
            status=status,
            score=score,
            has_value=has_value,
            evidence_found=evidence_found,
            human_reviewed=name in reviewed_fields,
        )
    return DocumentView(
        fields=fields,
        error_issue_codes=error_codes,
        warning_issue_codes=warn_codes,
        pipeline_failed=pipeline_failed,
        failure_reason=failure_reason,
    )


def view_from_record(
    rec: dict[str, Any], model: ReliabilityModel | None = None
) -> DocumentView:
    """Offline path: rebuild the view from a predictions.jsonl record.

    'has_value' is inferred from pred_status (the rule_based and vlm_json
    backends only produce values with extracted/validated statuses; a
    needs_review value would show up in pred_normalized).
    """
    doc_codes = rec.get("pred_issue_codes") or []
    fields: dict[str, FieldView] = {}
    for name, f in rec["fields"].items():
        status = f.get("pred_status") or "missing"
        has_value = status in VALUE_STATUSES or (
            status == "needs_review" and f.get("pred_normalized") is not None
        )
        score = None
        pred_evidence = f.get("pred_evidence") or {}
        if has_value:
            feats = build_features(
                name,
                pred_status=status,
                ocr_confidence=pred_evidence.get("ocr_confidence"),
                field_issue_codes=f.get("field_issue_codes") or [],
                doc_issue_codes=doc_codes,
                raw_len=len(f.get("pred_raw") or ""),
            )
            score = _score(model, feats)
        evidence_found = pred_evidence.get("evidence_found")
        fields[name] = FieldView(
            status=status,
            score=score,
            has_value=has_value,
            evidence_found=evidence_found,
            # Prediction records are untrusted for review state; only the
            # server-side review workflow can establish human review.
            human_reviewed=False,
        )

    failed = (rec.get("pipeline") or {}).get("status") != "completed"

    # newer records carry explicit severities; older ones only codes — for
    # those we fall back to the codes the M2 backends emit as errors. Fields
    # with invalid values route to review regardless, so the fallback only
    # affects the document-level gate.
    pred_issues = rec.get("pred_issues")
    if pred_issues:
        error_codes = [i["code"] for i in pred_issues if i["severity"] == "error"]
        warn_codes = [i["code"] for i in pred_issues if i["severity"] == "warning"]
    else:
        error_codes = [c for c in doc_codes if c in _LEGACY_ERROR_CODES]
        warn_codes = [c for c in doc_codes if c not in _LEGACY_ERROR_CODES]

    return DocumentView(
        fields=fields,
        error_issue_codes=error_codes,
        warning_issue_codes=warn_codes,
        pipeline_failed=failed,
        failure_reason=(rec.get("pipeline") or {}).get("failure_reason"),
    )


_LEGACY_ERROR_CODES = frozenset({"arithmetic_mismatch", "unparseable_amount"})

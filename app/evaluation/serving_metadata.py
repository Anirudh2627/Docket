"""Serving-time metadata projection for persisted extraction results.

The calibration schema in :mod:`app.calibration.schema` needs serving-time
information that the evaluation artifacts did not keep in one stable place:
backend identity, evidence tri-state, evidence availability, alternatives
count, review reason, OCR confidence and its missingness, preprocessing
selection, and validation issue counts.

This module builds one small, versioned dictionary from an
:class:`app.common.contracts.ExtractedDocument`. It reads the document only,
so it can never see ground truth, outcomes or labels. It copies metadata
values only from an explicit key allowlist; anything else is not persisted.

Nothing here changes extraction, routing or calibration targets.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from app.common.contracts import FIELD_NAMES, ExtractedDocument, IssueSeverity

__all__ = [
    "SERVING_EXTRA_KEYS",
    "SERVING_METADATA_VERSION",
    "build_serving_metadata",
    "serving_feature_inputs",
    "serving_metadata_from_record",
]

SERVING_METADATA_VERSION = "docket-serving-metadata/1.0"

#: ``metadata.extra`` keys that carry serving-time provenance. Copied as-is;
#: any key not listed here is deliberately not persisted.
SERVING_EXTRA_KEYS: tuple[str, ...] = (
    "ocr_engine",
    "ocr_engine_version",
    "ocr_line_count",
    "ocr_original_line_count",
    "ocr_backend",
    "ocr_backend_version",
    "vlm_backend",
    "vlm_backend_version",
    "model",
    "prompt_version",
    "prompt_sha256",
    "ocr_selected_candidates",
    "fusion_counts",
    "ocr_preprocess_comparison",
)

#: Comparison keys copied from ``ocr_preprocess_comparison``. Values are
#: prediction strings; only the boolean corroboration signals are persisted.
_COMPARISON_KEYS = (
    "corroborated",
    "original_ocr_support",
    "original_candidate_flagged",
)


def _issue_codes(issues: list[Any]) -> tuple[list[str], list[str], dict[str, list[str]]]:
    """Distinct issue codes, split by severity, plus per-field codes."""
    errors: list[str] = []
    warnings: list[str] = []
    by_field: dict[str, list[str]] = {}
    for issue in issues:
        if issue.severity is IssueSeverity.ERROR:
            errors.append(issue.code)
        else:
            warnings.append(issue.code)
        if issue.field:
            by_field.setdefault(issue.field, []).append(issue.code)
    return _unique(errors), _unique(warnings), by_field


def _unique(values: list[str]) -> list[str]:
    seen: dict[str, None] = {}
    for value in values:
        seen.setdefault(value, None)
    return list(seen)


def _comparison_summary(comparison: Any) -> dict[str, bool] | None:
    if not isinstance(comparison, Mapping):
        return None
    out = {key: comparison.get(key) for key in _COMPARISON_KEYS if key in comparison}
    return {k: bool(v) for k, v in out.items()} or None


def build_serving_metadata(document: ExtractedDocument) -> dict[str, Any]:
    """Project serving-time metadata from one extracted document.

    The output is JSON-safe and deterministic for a given document. Evidence
    source text, prediction values and ground truth are never copied.
    """
    extra = document.metadata.extra
    missing = [key for key in SERVING_EXTRA_KEYS if key not in extra]

    error_codes, warning_codes, field_codes = _issue_codes(document.validation_issues)
    all_codes = _unique(error_codes + warning_codes)

    fields: dict[str, Any] = {}
    for name in FIELD_NAMES:
        fv = getattr(document, name)
        evidence = fv.evidence
        fields[name] = {
            "status": fv.status.value,
            "raw_len": len(fv.raw_value or ""),
            "has_evidence": evidence is not None,
            "evidence_found": evidence.evidence_found if evidence is not None else None,
            "evidence_checked": (
                evidence is not None and evidence.evidence_found is not None
            ),
            "source_type": evidence.source_type if evidence is not None else None,
            "ocr_confidence": evidence.ocr_confidence if evidence is not None else None,
            "has_ocr_confidence": (
                evidence is not None and evidence.ocr_confidence is not None
            ),
            "alternatives_count": len(evidence.alternatives) if evidence is not None else 0,
            "review_reason": evidence.review_reason if evidence is not None else None,
            "issue_codes": list(field_codes.get(name, [])),
        }

    selected = extra.get("ocr_selected_candidates")
    preprocess = {
        "available": selected is not None,
        "selected_candidates": list(selected) if selected is not None else None,
        "applied": None,
        "comparison": None,
    }
    if selected is not None:
        preprocess["applied"] = any(
            candidate not in (None, "original") for candidate in selected
        )
    comparison = extra.get("ocr_preprocess_comparison")
    if isinstance(comparison, Mapping):
        preprocess["comparison"] = {
            name: _comparison_summary(value) for name, value in comparison.items()
        }

    return {
        "available": True,
        "schema_version": SERVING_METADATA_VERSION,
        "backend": {
            "name": document.metadata.backend,
            "version": document.metadata.backend_version,
            "ocr_name": extra.get("ocr_backend"),
            "ocr_version": extra.get("ocr_backend_version"),
            "vlm_name": extra.get("vlm_backend"),
            "vlm_version": extra.get("vlm_backend_version"),
            "model_id": extra.get("model"),
            "prompt_version": extra.get("prompt_version"),
        },
        "ocr": {
            "engine": extra.get("ocr_engine"),
            "engine_version": extra.get("ocr_engine_version"),
            "line_count": extra.get("ocr_line_count"),
            "original_line_count": extra.get("ocr_original_line_count"),
        },
        "preprocess": preprocess,
        "validation": {
            "issue_codes": all_codes,
            "error_codes": error_codes,
            "warning_codes": warning_codes,
            "error_count": len(error_codes),
            "warning_count": len(warning_codes),
            "issue_count": len(all_codes),
            "field_issue_codes": field_codes,
        },
        "fields": fields,
        "missing_metadata_keys": missing,
    }


def serving_metadata_from_record(record: Mapping[str, Any]) -> dict[str, Any]:
    """Read the serving block from a persisted prediction record.

    Legacy records have no serving block. They fail safely with an explicit
    ``available: false`` result instead of raising or inventing values.
    """
    inference = record.get("inference") if isinstance(record, Mapping) else None
    serving = inference.get("serving") if isinstance(inference, Mapping) else None
    if not isinstance(serving, Mapping):
        return {
            "available": False,
            "reason": (
                "no serving metadata in this record; it predates "
                f"{SERVING_METADATA_VERSION}"
            ),
            "missing_metadata_keys": ["inference.serving"],
        }
    return dict(serving)


def serving_feature_inputs(serving: Mapping[str, Any], field: str) -> dict[str, Any]:
    """Map persisted serving metadata to the calibration schema inputs.

    Returns exactly the serving-time input columns of
    :func:`app.calibration.schema.build_features_v2`. No labels, identifiers
    or raw values are returned.

    Raises ``ValueError`` when the serving block is unavailable or incomplete,
    so a caller cannot silently treat missing metadata as a real value.
    """
    if not serving.get("available"):
        raise ValueError("serving metadata is unavailable; cannot build features")
    if field not in FIELD_NAMES:
        raise ValueError(f"unknown field name: {field!r}")
    fields = serving.get("fields") or {}
    entry = fields.get(field)
    if not isinstance(entry, Mapping):
        raise ValueError(f"no serving metadata for field {field!r}")
    validation = serving.get("validation") or {}
    preprocess = serving.get("preprocess") or {}
    return {
        "field": field,
        "status": entry["status"],
        "ocr_conf": entry["ocr_confidence"],
        "field_issue_codes": list(entry["issue_codes"]),
        "doc_issue_codes": list(validation["issue_codes"]),
        "doc_error_issue_count": validation["error_count"],
        "raw_len": entry["raw_len"],
        "evidence_found": entry["evidence_found"],
        "source_type": entry["source_type"],
        "preprocess_applied": preprocess.get("applied"),
    }

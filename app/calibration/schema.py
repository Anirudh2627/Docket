"""Versioned contract for the future CORD field-level calibration dataset.

This module holds *no* dataset builder and *no* model. It defines:

- the column roles of the calibration row (serving-time features, provenance,
  labels, evaluation-only columns, exclusion metadata);
- the machine-readable feature allowlist and forbidden-column list, loaded
  from ``configs/calibration/cord_field_calibration_v1.json``;
- the label rules for ``label_value_correct`` and ``label_automation_safe``;
- one strict feature builder that fails closed on any column outside the
  allowlist.

Two separate targets exist on purpose. ``label_value_correct`` asks whether the
produced value matches ground truth. ``label_automation_safe`` asks whether
that correct value also passes extraction and validation eligibility.

The estimator is never responsible for evidence grounding. Evidence state and
evidence quality are features only. Routing still requires grounded evidence
as an independent, mandatory gate: a model score can never override it.

Nothing here changes the SROIE feature builder in
:mod:`app.calibration.features`. The shared feature names keep the same
meaning on purpose, so the two builders cannot drift silently.
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from functools import lru_cache
from pathlib import Path
from typing import Any

from app.common.contracts import FIELD_NAMES

__all__ = [
    "AUTOMATION_BLOCKING_FIELD_CODES",
    "CALIBRATION_SCHEMA_VERSION",
    "EVIDENCE_TRISTATE_FEATURES",
    "EVIDENCE_RELATED_FIELD_CODES",
    "EXCLUSION_REASONS",
    "FEATURE_ALLOWLIST",
    "FORBIDDEN_FEATURE_COLUMNS",
    "LABEL_COLUMNS",
    "LeakageError",
    "MINIMUM_REPORTING",
    "SERVING_INPUT_COLUMNS",
    "STATUS_VALUES",
    "automation_safe_label",
    "build_features_v2",
    "check_reporting_sufficiency",
    "encode_evidence_tristate",
    "exclusion_reason_for",
    "load_schema",
    "value_correct_label",
]

CALIBRATION_SCHEMA_VERSION = "docket-field-calibration/1.0"

SCHEMA_PATH = (
    Path(__file__).resolve().parents[2]
    / "configs"
    / "calibration"
    / "cord_field_calibration_v1.json"
)

#: Field issue codes that block automation eligibility even when the value is
#: textually correct. A misassigned value may belong to another field, so it is
#: not eligible. These are eligibility conditions, not evidence conditions.
AUTOMATION_BLOCKING_FIELD_CODES = frozenset({"field_assignment_mismatch"})

#: Evidence-quality issue codes. They stay model features and are never part of
#: the estimator label; evidence grounding is enforced by routing instead.
EVIDENCE_RELATED_FIELD_CODES = frozenset(
    {
        "ocr_vlm_conflict",
        "vlm_only_unverified",
        "ocr_preprocess_unconfirmed",
    }
)

#: Statuses with no automation decision: there is no candidate value at all.
_NO_CANDIDATE_STATUSES = frozenset({"missing", "unreadable"})

#: Statuses that carry a candidate but can never be automation safe.
_INELIGIBLE_STATUSES = frozenset({"extracted_invalid", "needs_review"})

STATUS_VALUES = frozenset(
    {"missing", "unreadable", "extracted", "extracted_invalid", "validated", "needs_review"}
)

EVIDENCE_TRISTATE_FEATURES = (
    "evidence_grounded",
    "evidence_unsupported",
    "evidence_unchecked",
)

EXCLUSION_REASONS = frozenset(
    {
        "no_produced_value",
        "no_typed_value",
        "gt_unparseable",
        "field_not_scored",
        "invalid_outcome",
    }
)

_MONEY_FIELDS = frozenset(
    ("subtotal", "tax", "service_charge", "discount_total", "other_adjustments", "total")
)

_AMBIGUITY_CODES = frozenset({"ambiguous_amount", "ambiguous_date", "ambiguous_currency"})

_SOURCE_FEATURES = {
    "ocr": "source_ocr",
    "deterministic": "source_deterministic",
    "vlm": "source_vlm",
    "ocr_assisted_vlm": "source_ocr_assisted_vlm",
}

_CODE_FEATURES = {
    "ocr_vlm_conflict": "ocr_vlm_conflict",
    "field_assignment_mismatch": "field_assignment_mismatch",
    "vlm_only_unverified": "vlm_only_unverified",
    "ocr_preprocess_unconfirmed": "ocr_preprocess_unconfirmed",
}

#: Outcomes that carry an established binary correctness label.
_BINARY_OUTCOMES = {"correct": 1, "incorrect": 0, "false_positive": 0}

#: Outcome-level exclusion when nothing usable was produced.
_NO_VALUE_EXCLUSION = "no_produced_value"


class LeakageError(ValueError):
    """Raised when a forbidden or unknown column reaches feature construction."""


@lru_cache(maxsize=1)
def load_schema(path: str | None = None) -> dict[str, Any]:
    """Load the machine-readable schema. Cached for the bundled file."""
    schema_path = Path(path) if path is not None else SCHEMA_PATH
    data: dict[str, Any] = json.loads(schema_path.read_text(encoding="utf-8"))
    if data.get("schema_version") != CALIBRATION_SCHEMA_VERSION:
        raise ValueError(
            f"not a {CALIBRATION_SCHEMA_VERSION} schema: {schema_path}"
        )
    return data


def _schema() -> dict[str, Any]:
    return load_schema()


def _columns(group: str) -> list[dict[str, Any]]:
    return list(_schema()["columns"][group])


FEATURE_ALLOWLIST: tuple[str, ...] = tuple(_schema()["feature_allowlist"])
FORBIDDEN_FEATURE_COLUMNS: frozenset[str] = frozenset(
    _schema()["forbidden_feature_columns"]
)
LABEL_COLUMNS: tuple[str, ...] = tuple(c["name"] for c in _columns("label"))
SERVING_INPUT_COLUMNS: frozenset[str] = frozenset(
    c["name"] for c in _columns("serving_features")
) | frozenset(
    c["name"] for c in _columns("provenance") if c.get("feature_role") == "feature_input"
)
MINIMUM_REPORTING: dict[str, Any] = dict(_schema()["minimum_reporting"])

_ONEHOT_FEATURES = tuple(f"f_{name}" for name in FIELD_NAMES)


def _check_contract() -> None:
    overlap = set(FEATURE_ALLOWLIST) & FORBIDDEN_FEATURE_COLUMNS
    if overlap:
        raise ValueError(f"feature allowlist and forbidden list overlap: {sorted(overlap)}")
    missing_defs = sorted(
        set(FEATURE_ALLOWLIST) - set(_schema()["feature_definitions"]) - set(_ONEHOT_FEATURES)
    )
    if missing_defs:
        raise ValueError(f"features without a definition: {missing_defs}")


_check_contract()


def encode_evidence_tristate(evidence_found: bool | None) -> dict[str, float]:
    """Encode evidence grounding as three flags. Null is *unchecked*, not grounded."""
    if evidence_found is True:
        return {
            "evidence_grounded": 1.0,
            "evidence_unsupported": 0.0,
            "evidence_unchecked": 0.0,
        }
    if evidence_found is False:
        return {
            "evidence_grounded": 0.0,
            "evidence_unsupported": 1.0,
            "evidence_unchecked": 0.0,
        }
    if evidence_found is None:
        return {
            "evidence_grounded": 0.0,
            "evidence_unsupported": 0.0,
            "evidence_unchecked": 1.0,
        }
    raise ValueError(
        "evidence_found must be True, False or None, "
        f"got {type(evidence_found).__name__}"
    )


def build_features_v2(serving: Mapping[str, Any]) -> dict[str, float]:
    """Build the CORD calibration features from serving-time columns only.

    The input must be the serving-time part of a row: nothing else. Any
    forbidden column (labels, ground truth, identifiers, raw text) or any
    unknown column raises :class:`LeakageError`. Nothing is silently dropped.
    """
    forbidden = sorted(set(serving) & FORBIDDEN_FEATURE_COLUMNS)
    if forbidden:
        raise LeakageError(f"forbidden column(s) in serving features: {forbidden}")
    unknown = sorted(set(serving) - SERVING_INPUT_COLUMNS)
    if unknown:
        raise LeakageError(f"column(s) outside the serving allowlist: {unknown}")

    field_name = serving.get("field")
    if field_name not in FIELD_NAMES:
        raise ValueError(f"unknown field name: {field_name!r}")

    status = serving.get("status")
    if status not in STATUS_VALUES:
        raise ValueError(f"unknown field status: {status!r}")

    ocr_conf = serving.get("ocr_conf")
    field_codes = set(serving.get("field_issue_codes") or ())
    doc_codes = set(serving.get("doc_issue_codes") or ())
    source_type = serving.get("source_type")

    row: dict[str, float] = {
        "ocr_conf": float(ocr_conf) if ocr_conf is not None else -1.0,
        "has_conf": 1.0 if ocr_conf is not None else 0.0,
        "status_validated": 1.0 if status == "validated" else 0.0,
        "status_extracted": 1.0 if status == "extracted" else 0.0,
        "status_needs_review": 1.0 if status == "needs_review" else 0.0,
        "field_ambiguous": 1.0 if field_codes & _AMBIGUITY_CODES else 0.0,
        "doc_arith_error": 1.0 if "arithmetic_mismatch" in doc_codes else 0.0,
        "doc_issue_count": float(len(doc_codes)),
        "doc_error_issue_count": float(serving.get("doc_error_issue_count") or 0),
        "raw_len": float(serving.get("raw_len") or 0),
        "is_money": 1.0 if field_name in _MONEY_FIELDS else 0.0,
    }
    row.update(encode_evidence_tristate(serving.get("evidence_found")))
    for source, feature in _SOURCE_FEATURES.items():
        row[feature] = 1.0 if source_type == source else 0.0
    row["preprocess_applied"] = 1.0 if serving.get("preprocess_applied") else 0.0
    for code, feature in _CODE_FEATURES.items():
        row[feature] = 1.0 if code in field_codes else 0.0
    for name in FIELD_NAMES:
        row[f"f_{name}"] = 1.0 if name == field_name else 0.0

    return {name: row[name] for name in FEATURE_ALLOWLIST}


def value_correct_label(outcome: str | None) -> int | None:
    """Map an evaluation outcome to ``label_value_correct``.

    Returns 1 for correct, 0 for incorrect and false_positive, and None when
    no produced value carries a binary correctness label. ``false_positive``
    needs a fair matcher; line_items is excluded upstream, not here.
    """
    return _BINARY_OUTCOMES.get(outcome or "")


def exclusion_reason_for(outcome: str | None) -> str | None:
    """Why a row carries no binary correctness label, or None when it does."""
    if outcome in _BINARY_OUTCOMES:
        return None
    rules = _schema()["label_rules"]
    rule = rules.get(outcome or "")
    if rule is None:
        return "invalid_outcome"
    return rule.get("exclusion_reason", "invalid_outcome")


def automation_safe_label(
    *,
    value_correct: int | bool | None,
    status: str,
    doc_error_issue_count: int = 0,
    field_issue_codes: Sequence[str] = (),
) -> int | None:
    """Compute ``label_automation_safe`` from correctness and eligibility.

    1 only when the value is correct, has a typed produced status, the document
    has no error-severity issue, and the field is not misassigned.

    0 when a candidate exists but cannot be automated: incorrect values,
    ``extracted_invalid`` (even if the rejected raw text matches ground truth),
    ``needs_review``, and documents with error-severity issues.

    None when there is no candidate value (``missing``, ``unreadable``) or no
    correctness label.

    Evidence state is deliberately absent. Grounding is an independent,
    mandatory routing gate; this label must not enforce it.
    """
    if status in _NO_CANDIDATE_STATUSES:
        return None
    if status in _INELIGIBLE_STATUSES:
        return 0
    if status not in {"extracted", "validated"}:
        raise ValueError(f"unknown field status: {status!r}")
    if value_correct is None:
        return None
    if not value_correct:
        return 0
    if doc_error_issue_count > 0:
        return 0
    if set(field_issue_codes) & AUTOMATION_BLOCKING_FIELD_CODES:
        return 0
    return 1


def check_reporting_sufficiency(
    *,
    eligible_rows: int,
    documents: int,
    positive_labels: int,
    negative_labels: int,
    scope: str = "overall",
) -> dict[str, Any]:
    """Compare counts against the reporting floor.

    These floors allow a report to exist. They are not a claim of statistical
    power or calibration.
    """
    if scope not in ("overall", "subgroup"):
        raise ValueError(f"unknown scope: {scope!r}")
    floor = MINIMUM_REPORTING[scope]
    observed = {
        "eligible_rows": eligible_rows,
        "documents": documents,
        "positive_labels": positive_labels,
        "negative_labels": negative_labels,
    }
    shortfalls = {
        f"min_{key}": floor[f"min_{key}"] - value
        for key, value in observed.items()
        if value < floor[f"min_{key}"]
    }
    return {
        "scope": scope,
        "observed": observed,
        "floor": {f"min_{k}": floor[f"min_{k}"] for k in observed},
        "meets_floor": not shortfalls,
        "shortfalls": shortfalls,
        "note": "A reporting floor only. It does not establish statistical power or calibration.",
    }

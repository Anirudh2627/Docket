"""Sprint 8 CORD calibration experiment: data, features, models and metrics.

This module turns persisted CORD evaluation runs into calibration rows that
follow ``configs/calibration/cord_field_calibration_v1.json``, validates the
serving-time inputs strictly, builds the 35-feature matrix, scores the
baselines, and simulates selective automation through the existing routing
gate (``require_evidence=True`` can never be bypassed).

Rules enforced here:

- only serving-time columns enter the feature builder; any label, ground
  truth, identifier, outcome or raw text column is rejected;
- feature values must be finite; serving inputs must have the contracted
  types; nothing is silently dropped or coerced;
- labels follow the contract: ``label_value_correct`` and
  ``label_automation_safe`` stay separate, and ``extracted_invalid`` keeps
  ``no_typed_value`` with automation-safe 0;
- evidence grounding stays an independent routing gate. A high estimator
  score cannot approve an ungrounded value.
"""

from __future__ import annotations

import hashlib
import json
import math
import random
from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from typing import Any

from app.calibration.evaluation import (
    DEFAULT_BOOTSTRAP_RESAMPLES,
    DEFAULT_BOOTSTRAP_SEED,
    average_precision,
    bootstrap_difference,
    bootstrap_metric_ci,
)
from app.calibration.features import build_features as build_sroie_features
from app.calibration.metrics import brier, coverage_risk, ece, reliability_bins
from app.calibration.schema import (
    FEATURE_ALLOWLIST,
    FORBIDDEN_FEATURE_COLUMNS,
    SERVING_INPUT_COLUMNS,
    STATUS_VALUES,
    LeakageError,
    automation_safe_label,
    build_features_v2,
    exclusion_reason_for,
    value_correct_label,
)
from app.common.contracts import FIELD_NAMES
from app.evaluation.statistics import auroc
from app.routing.policy import DocumentView, FieldView, RoutingPolicy, route

__all__ = [
    "BASELINE_NAMES",
    "DEFAULT_THRESHOLD_GRID",
    "OPERATING_BLOCKING_WARNINGS",
    "SOURCE_TYPES",
    "automation_decisions",
    "basic_metrics",
    "bootstrap_ratio",
    "build_calibration_row",
    "build_feature_matrix",
    "evaluate_score_source",
    "extraction_version",
    "paired_difference",
    "run_fingerprint",
    "score_ocr_confidence",
    "score_sroie_model",
    "score_status_validated",
    "select_operating_threshold",
    "serving_from_row",
    "summarize_automation",
    "validate_feature_matrix",
    "validate_serving_inputs",
]

SOURCE_TYPES = frozenset({"ocr", "deterministic", "vlm", "ocr_assisted_vlm"})
BASELINE_NAMES = ("ocr_confidence", "status_validated", "sroie_model")
EVIDENCE_STATES = ("evidence_grounded", "evidence_unsupported", "evidence_unchecked")

REQUIRED_SERVING_INPUTS: tuple[str, ...] = (
    "field",
    "ocr_conf",
    "status",
    "field_issue_codes",
    "doc_issue_codes",
    "doc_error_issue_count",
    "raw_len",
    "evidence_found",
    "source_type",
)
OPTIONAL_SERVING_INPUTS: tuple[str, ...] = ("preprocess_applied",)

#: Document-level validation codes that can carry ERROR severity. The serving
#: block exposes the error count; this set only lets the routing simulation
#: rebuild an error list from the contract's distinct code list.
_ERROR_CODE_CANDIDATES = frozenset(
    {
        "arithmetic_mismatch",
        "zero_total",
        "schema_validation",
        "malformed_annotation",
        "missing_source_file",
    }
)

#: Same operating warning gate used by ``scripts/evaluate_cord.py``.
OPERATING_BLOCKING_WARNINGS: tuple[str, ...] = (
    "ocr_vlm_conflict",
    "ocr_preprocess_unconfirmed",
    "vlm_only_unverified",
    "evidence_not_found",
    "ambiguous_amount",
    "ambiguous_date",
    "arithmetic_unverified",
)

DEFAULT_THRESHOLD_GRID: tuple[float, ...] = tuple(round(i * 0.01, 2) for i in range(0, 101))
_BAD_OUTCOMES = frozenset({"incorrect", "missed", "false_positive"})
_ACCEPTED_VALUE_STATUSES = frozenset({"extracted", "validated"})

_BASELINE_LABELS = {
    "ocr_confidence": "raw OCR confidence (0.5 when absent)",
    "status_validated": "validation/status rule (1 when validated, else 0)",
    "sroie_model": "SROIE reliability model, applied without retraining",
}


def _sha256_json(obj: Any) -> str:
    blob = json.dumps(obj, sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


def run_fingerprint(run_config: Mapping[str, Any]) -> str:
    """Stable 12-hex fingerprint of one extraction run configuration."""
    keys = (
        "backend",
        "split",
        "extractor",
        "model",
        "vlm_prompt",
        "ocr_engine",
        "ocr_candidate_selection",
        "money_policy",
        "split_manifest_sha256",
        "package_versions",
    )
    payload = {key: run_config.get(key) for key in keys}
    return _sha256_json(payload)[:12]


def extraction_version(run_config: Mapping[str, Any]) -> str:
    extractor = run_config.get("extractor") or {}
    version = f"{extractor.get('name', 'unknown')}@{extractor.get('version', '?')}"
    model = run_config.get("model") or {}
    model_id = model.get("model_id")
    if model_id:
        revision = str(model.get("model_revision_resolved") or "")[:12]
        version += f"+{model_id}@{revision}"
    return version


def _as_text(value: Any) -> str | None:
    if value is None:
        return None
    if isinstance(value, str):
        return value
    if isinstance(value, (list, dict)):
        return json.dumps(value, ensure_ascii=False, sort_keys=True)
    return str(value)


# ---------------------------------------------------------------------------
# Strict serving-input validation and feature matrix
# ---------------------------------------------------------------------------


def validate_serving_inputs(serving: Mapping[str, Any]) -> None:
    """Fail closed on forbidden, unknown, missing or wrongly typed inputs."""
    keys = set(serving)
    forbidden = sorted(keys & FORBIDDEN_FEATURE_COLUMNS)
    if forbidden:
        raise LeakageError(f"forbidden column(s) in serving inputs: {forbidden}")
    unknown = sorted(keys - SERVING_INPUT_COLUMNS)
    if unknown:
        raise LeakageError(f"column(s) outside the serving allowlist: {unknown}")
    missing = [name for name in REQUIRED_SERVING_INPUTS if name not in serving]
    if missing:
        raise ValueError(f"missing required serving input(s): {missing}")

    field = serving["field"]
    if field not in FIELD_NAMES:
        raise ValueError(f"unknown field name: {field!r}")
    status = serving["status"]
    if status not in STATUS_VALUES:
        raise ValueError(f"unknown field status: {status!r}")

    ocr_conf = serving["ocr_conf"]
    if ocr_conf is not None:
        if isinstance(ocr_conf, bool) or not isinstance(ocr_conf, (int, float)):
            raise ValueError(f"ocr_conf must be a number or null, got {ocr_conf!r}")
        if not math.isfinite(float(ocr_conf)) or not (0.0 <= float(ocr_conf) <= 1.0):
            raise ValueError(f"ocr_conf out of [0,1] or non-finite: {ocr_conf!r}")

    for key in ("field_issue_codes", "doc_issue_codes"):
        codes = serving[key]
        if not isinstance(codes, (list, tuple)) or not all(
            isinstance(code, str) for code in codes
        ):
            raise ValueError(f"{key} must be a list of strings, got {codes!r}")

    for key in ("doc_error_issue_count", "raw_len"):
        value = serving[key]
        if isinstance(value, bool) or not isinstance(value, int) or value < 0:
            raise ValueError(f"{key} must be a non-negative integer, got {value!r}")

    evidence_found = serving["evidence_found"]
    if evidence_found is not None and not isinstance(evidence_found, bool):
        raise ValueError(
            f"evidence_found must be true, false or null, got {evidence_found!r}"
        )

    source_type = serving["source_type"]
    if source_type is not None and source_type not in SOURCE_TYPES:
        raise ValueError(f"unknown source_type: {source_type!r}")

    if "preprocess_applied" in serving:
        preprocess = serving["preprocess_applied"]
        if preprocess is not None and not isinstance(preprocess, bool):
            raise ValueError(
                f"preprocess_applied must be a bool or null, got {preprocess!r}"
            )


def serving_from_row(row: Mapping[str, Any]) -> dict[str, Any]:
    """Extract exactly the serving-time input columns from a dataset row."""
    keys = REQUIRED_SERVING_INPUTS + tuple(
        name for name in OPTIONAL_SERVING_INPUTS if name in row
    )
    return {name: row.get(name) for name in keys}


def validate_feature_matrix(
    matrix: Sequence[Sequence[float]],
    feature_names: Sequence[str] = FEATURE_ALLOWLIST,
) -> None:
    """Reject an incorrectly shaped, non-finite or mislabeled feature matrix."""
    if tuple(feature_names) != tuple(FEATURE_ALLOWLIST):
        raise ValueError("feature names do not match the contract allowlist")
    overlap = set(feature_names) & FORBIDDEN_FEATURE_COLUMNS
    if overlap:
        raise LeakageError(f"forbidden feature column(s): {sorted(overlap)}")
    for row_index, row in enumerate(matrix):
        if len(row) != len(feature_names):
            raise ValueError(
                f"row {row_index} has {len(row)} values, expected {len(feature_names)}"
            )
        for name, value in zip(feature_names, row, strict=True):
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise ValueError(f"row {row_index} feature {name!r} is not numeric")
            if not math.isfinite(float(value)):
                raise ValueError(f"row {row_index} feature {name!r} is not finite")


def build_feature_matrix(
    rows: Sequence[Mapping[str, Any]],
) -> tuple[list[list[float]], tuple[str, ...]]:
    """Build the 35-feature matrix from dataset rows (serving columns only)."""
    feature_names = tuple(FEATURE_ALLOWLIST)
    matrix: list[list[float]] = []
    for index, row in enumerate(rows):
        serving = serving_from_row(row)
        validate_serving_inputs(serving)
        features = build_features_v2(serving)
        if tuple(features) != feature_names:
            raise ValueError(f"row {index}: feature builder changed the allowlist")
        values = [float(features[name]) for name in feature_names]
        for name, value in zip(feature_names, values, strict=True):
            if not math.isfinite(value):
                raise ValueError(f"row {index}: non-finite feature {name!r}")
        matrix.append(values)
    validate_feature_matrix(matrix, feature_names)
    return matrix, feature_names


# ---------------------------------------------------------------------------
# Dataset rows
# ---------------------------------------------------------------------------


def _serving_inputs_for_field(
    record: Mapping[str, Any], field: str
) -> tuple[dict[str, Any], bool]:
    """Serving inputs for one field; returns (inputs, pipeline_failed).

    A completed record without a serving block is a legacy artifact and fails
    loudly. A failed pipeline has no prediction document, so every field is
    treated as status=missing with unchecked evidence (there is nothing to
    accept and nothing was checked).
    """
    pipeline = record.get("pipeline") or {}
    failed = pipeline.get("status") != "completed"
    inference = record.get("inference") or {}
    serving = inference.get("serving")
    if serving is None:
        if not failed:
            raise ValueError(
                f"{record.get('document_id')}: completed record has no serving "
                "metadata; it predates docket-serving-metadata/1.0 and must be "
                "re-extracted"
            )
        return (
            {
                "field": field,
                "ocr_conf": None,
                "status": "missing",
                "field_issue_codes": [],
                "doc_issue_codes": [],
                "doc_error_issue_count": 0,
                "raw_len": 0,
                "evidence_found": None,
                "source_type": None,
                "preprocess_applied": False,
            },
            True,
        )
    if not serving.get("available"):
        if not failed:
            raise ValueError(
                f"{record.get('document_id')}: serving metadata unavailable"
            )
        return _serving_inputs_for_field(
            {**record, "inference": {**inference, "serving": None}}, field
        )
    fields = serving.get("fields") or {}
    entry = fields.get(field)
    if not isinstance(entry, Mapping):
        raise ValueError(f"serving metadata has no entry for field {field!r}")
    validation = serving.get("validation") or {}
    preprocess = serving.get("preprocess") or {}
    inputs = {
        "field": field,
        "ocr_conf": entry.get("ocr_confidence"),
        "status": entry.get("status"),
        "field_issue_codes": list(entry.get("issue_codes") or []),
        "doc_issue_codes": list(validation.get("issue_codes") or []),
        "doc_error_issue_count": int(validation.get("error_count") or 0),
        "raw_len": int(entry.get("raw_len") or 0),
        "evidence_found": entry.get("evidence_found"),
        "source_type": entry.get("source_type"),
        "preprocess_applied": preprocess.get("applied"),
    }
    return inputs, failed


def build_calibration_row(
    record: Mapping[str, Any],
    *,
    field: str,
    backend: str,
    split: str,
    extraction_run_id: str,
    version: str,
    comparison_policy: Mapping[str, Any],
) -> dict[str, Any]:
    """Build one contract row for ``(document, run, field)``."""
    if field not in FIELD_NAMES:
        raise ValueError(f"unknown field name: {field!r}")
    inputs, failed = _serving_inputs_for_field(record, field)
    validate_serving_inputs(inputs)
    status = str(inputs["status"])
    field_codes = list(inputs["field_issue_codes"])

    field_eval = (record.get("fields") or {}).get(field) or {}
    outcome = field_eval.get("outcome")
    inference_field = ((record.get("inference") or {}).get("fields") or {}).get(
        field
    ) or {}
    gt_field = ((record.get("ground_truth") or {}).get("fields") or {}).get(
        field
    ) or {}
    evidence = inference_field.get("evidence") or {}

    value_correct = value_correct_label(outcome)
    if value_correct is not None and status not in (
        "extracted",
        "validated",
        "needs_review",
    ):
        raise ValueError(
            f"{record.get('document_id')}/{field}: binary outcome {outcome!r} "
            f"with non-produced status {status!r}"
        )
    if status == "extracted_invalid":
        value_correct = None
        exclusion = "no_typed_value"
    elif value_correct is None:
        exclusion = exclusion_reason_for(outcome)
    else:
        exclusion = None

    eligible = value_correct is not None
    automation_safe = automation_safe_label(
        value_correct=value_correct,
        status=status,
        doc_error_issue_count=int(inputs["doc_error_issue_count"]),
        field_issue_codes=field_codes,
    )
    routing = ((record.get("routing") or {}).get("fields") or {}).get(field) or {}

    return {
        "document_id": record.get("document_id"),
        "extraction_run_id": extraction_run_id,
        "extraction_version": version,
        "backend": backend,
        "split": split,
        "field": field,
        # serving-time features (the only columns allowed as model input)
        "ocr_conf": inputs["ocr_conf"],
        "status": status,
        "field_issue_codes": field_codes,
        "doc_issue_codes": list(inputs["doc_issue_codes"]),
        "doc_error_issue_count": int(inputs["doc_error_issue_count"]),
        "raw_len": int(inputs["raw_len"]),
        "evidence_found": inputs["evidence_found"],
        "source_type": inputs["source_type"],
        "preprocess_applied": inputs["preprocess_applied"],
        # labels
        "label_value_correct": value_correct,
        "label_automation_safe": automation_safe,
        # evaluation-only (never features)
        "outcome": outcome,
        "miss_reason": field_eval.get("miss_reason"),
        "skip_reason": field_eval.get("skip_reason"),
        "gt_status": field_eval.get("gt_status") or gt_field.get("status"),
        "gt_value": _as_text(gt_field.get("value")),
        "gt_raw": _as_text(gt_field.get("raw_value")),
        "gt_normalized": _as_text(field_eval.get("gt_normalized")),
        "pred_value": _as_text(inference_field.get("value")),
        "pred_raw": _as_text(inference_field.get("raw_value")),
        "pred_normalized": _as_text(field_eval.get("pred_normalized")),
        "evidence_source_text": _as_text(evidence.get("source_text")),
        "comparison_policy": dict(comparison_policy),
        "routing_decision": routing.get("decision"),
        # exclusion metadata
        "estimator_eligible": eligible,
        "exclusion_reason": exclusion,
        "has_value_correct_label": value_correct is not None,
        "has_automation_safe_label": automation_safe is not None,
        "_pipeline_failed": bool(failed),
    }


def summarize_rows(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Counts for a dataset slice: rows, documents, outcomes and exclusions."""
    eligible = [row for row in rows if row["estimator_eligible"]]
    outcomes = Counter(str(row.get("outcome")) for row in rows)
    eligible_outcomes = Counter(str(row.get("outcome")) for row in eligible)
    statuses = Counter(str(row.get("status")) for row in rows)
    eligible_statuses = Counter(str(row.get("status")) for row in eligible)
    exclusions = Counter(
        str(row.get("exclusion_reason"))
        for row in rows
        if not row["estimator_eligible"]
    )
    evidence = Counter()
    evidence_eligible = Counter()
    for row in rows:
        state = _evidence_state(row)
        evidence[state] += 1
        if row["estimator_eligible"]:
            evidence_eligible[state] += 1
    backends = Counter(str(row.get("backend")) for row in eligible)
    return {
        "rows": len(rows),
        "eligible_rows": len(eligible),
        "documents": len({row["document_id"] for row in rows}),
        "eligible_documents": len({row["document_id"] for row in eligible}),
        "document_runs": len({(row["document_id"], row["extraction_run_id"]) for row in rows}),
        "eligible_document_runs": len(
            {(row["document_id"], row["extraction_run_id"]) for row in eligible}
        ),
        "label_value_correct_counts": {
            "positive": sum(1 for r in eligible if r["label_value_correct"] == 1),
            "negative": sum(1 for r in eligible if r["label_value_correct"] == 0),
            "null": sum(1 for r in rows if r["label_value_correct"] is None),
        },
        "label_automation_safe_counts": {
            "positive": sum(1 for r in rows if r["label_automation_safe"] == 1),
            "negative": sum(1 for r in rows if r["label_automation_safe"] == 0),
            "null": sum(1 for r in rows if r["label_automation_safe"] is None),
        },
        "outcomes": dict(sorted(outcomes.items())),
        "eligible_outcomes": dict(sorted(eligible_outcomes.items())),
        "statuses": dict(sorted(statuses.items())),
        "eligible_statuses": dict(sorted(eligible_statuses.items())),
        "extracted_invalid_count": sum(
            1 for r in rows if r["status"] == "extracted_invalid"
        ),
        "exclusion_reasons": dict(sorted(exclusions.items())),
        "evidence_states": dict(sorted(evidence.items())),
        "eligible_evidence_states": dict(sorted(evidence_eligible.items())),
        "eligible_rows_by_backend": dict(sorted(backends.items())),
        "pipeline_failures": len(
            {
                (r["document_id"], r["extraction_run_id"])
                for r in rows
                if r.get("_pipeline_failed")
            }
        ),
    }


def _evidence_state(row: Mapping[str, Any]) -> str:
    evidence = row.get("evidence_found")
    if evidence is True:
        return "evidence_grounded"
    if evidence is False:
        return "evidence_unsupported"
    return "evidence_unchecked"


# ---------------------------------------------------------------------------
# Baselines and estimator scoring
# ---------------------------------------------------------------------------


def score_ocr_confidence(rows: Sequence[Mapping[str, Any]]) -> list[float]:
    """Raw OCR confidence baseline; 0.5 when the engine gave no confidence."""
    return [
        float(row["ocr_conf"]) if row.get("ocr_conf") is not None else 0.5
        for row in rows
    ]


def score_status_validated(rows: Sequence[Mapping[str, Any]]) -> list[float]:
    """Existing validation/status baseline: 1 when validated, else 0."""
    return [1.0 if row.get("status") == "validated" else 0.0 for row in rows]


def score_sroie_model(
    rows: Sequence[Mapping[str, Any]], model: Any
) -> list[float]:
    """Apply the frozen SROIE model (no retraining) to the shared features."""
    expected = list(model.feature_names)
    scores: list[float] = []
    for row in rows:
        serving = serving_from_row(row)
        validate_serving_inputs(serving)
        feats = build_sroie_features(
            str(serving["field"]),
            pred_status=str(serving["status"]),
            ocr_confidence=serving["ocr_conf"],
            field_issue_codes=list(serving["field_issue_codes"]),
            doc_issue_codes=list(serving["doc_issue_codes"]),
            raw_len=int(serving["raw_len"]),
        )
        scores.append(float(model.score({name: feats[name] for name in expected})))
    return scores


# ---------------------------------------------------------------------------
# Metric bundles
# ---------------------------------------------------------------------------


def _ci(values: list[float], level: float = 0.95) -> dict[str, Any]:
    values = sorted(values)
    if not values:
        return {
            "point": None,
            "ci_low": None,
            "ci_high": None,
            "n_usable_resamples": 0,
        }
    alpha = (1 - level) / 2

    def pct(q: float) -> float:
        pos = (len(values) - 1) * q
        lo, hi = math.floor(pos), math.ceil(pos)
        if lo == hi:
            return values[lo]
        return values[lo] * (1 - (pos - lo)) + values[hi] * (pos - lo)

    return {
        "ci_low": round(pct(alpha), 6),
        "ci_high": round(pct(1 - alpha), 6),
        "n_usable_resamples": len(values),
    }


def bootstrap_ratio(
    doc_ids: Sequence[str],
    numerator: Sequence[float],
    denominator: Sequence[float],
    *,
    n_resamples: int = DEFAULT_BOOTSTRAP_RESAMPLES,
    seed: int = DEFAULT_BOOTSTRAP_SEED,
    level: float = 0.95,
) -> dict[str, Any]:
    """Document-level percentile bootstrap of ``sum(num) / sum(den)``."""
    if not (len(doc_ids) == len(numerator) == len(denominator)):
        raise ValueError("doc_ids, numerator and denominator must have equal length")
    groups: dict[str, list[int]] = {}
    for index, doc in enumerate(doc_ids):
        groups.setdefault(doc, []).append(index)
    docs = sorted(groups)
    point = None
    total_den = sum(denominator)
    if total_den > 0:
        point = round(sum(numerator) / total_den, 6)
    if not docs:
        return {
            "point": point,
            "ci_low": None,
            "ci_high": None,
            "n_usable_resamples": 0,
        }
    rng = random.Random(seed)
    replicates: list[float] = []
    for _ in range(n_resamples):
        sample = [docs[rng.randrange(len(docs))] for _ in range(len(docs))]
        num = 0.0
        den = 0.0
        for doc in sample:
            for index in groups[doc]:
                num += numerator[index]
                den += denominator[index]
        if den > 0:
            replicates.append(num / den)
    out: dict[str, Any] = {"point": point}
    out.update(_ci(replicates, level))
    return out


def _point_metrics(scores: Sequence[float], labels: Sequence[int]) -> dict[str, Any]:
    if not scores:
        return {"n": 0, "reason": "no rows"}
    bins = reliability_bins(list(scores), list(labels), bins=10)
    curve = coverage_risk(list(scores), list(labels))
    grid = []
    for coverage in (0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0):
        k = max(1, int(round(coverage * len(scores))))
        point = curve[k - 1]
        grid.append(
            {
                "requested_coverage": coverage,
                "achieved_coverage": round(k / len(scores), 6),
                "n_accepted": k,
                "accuracy": round(1 - point["risk"], 6),
                "risk": round(point["risk"], 6),
            }
        )
    auroc_value = auroc(list(scores), list(labels))
    ap_value = average_precision(list(scores), list(labels))
    return {
        "n": len(scores),
        "positive_rate": round(sum(labels) / len(labels), 6),
        "brier": round(brier(list(scores), list(labels)), 6),
        "ece10": round(ece(list(scores), list(labels), bins=10), 6),
        "populated_bins": sum(1 for entry in bins if entry["n"] > 0),
        "auroc": None if auroc_value is None else round(auroc_value, 6),
        "average_precision": None if ap_value is None else round(ap_value, 6),
        "reliability_bins": bins,
        "risk_coverage": grid,
    }


def basic_metrics(scores: Sequence[float], labels: Sequence[int]) -> dict[str, Any]:
    """Point metrics only (no bootstrap), used for subgroup tables."""
    return _point_metrics(list(scores), list(labels))


def evaluate_score_source(
    doc_ids: Sequence[str],
    scores: Sequence[float],
    labels: Sequence[int],
    *,
    n_resamples: int = DEFAULT_BOOTSTRAP_RESAMPLES,
    seed: int = DEFAULT_BOOTSTRAP_SEED,
) -> dict[str, Any]:
    """Point metrics plus document-level bootstrap intervals."""
    point = _point_metrics(scores, labels)
    if not scores:
        return {"point": point, "bootstrap": {}}
    metrics = {
        "brier": brier,
        "ece10": lambda s, y: ece(s, y, bins=10),
        "auroc": auroc,
        "average_precision": average_precision,
    }
    bootstrap = {}
    for name, fn in metrics.items():
        bootstrap[name] = bootstrap_metric_ci(
            doc_ids,
            list(scores),
            list(labels),
            fn,
            point=point.get(name),
            n_resamples=n_resamples,
            seed=seed,
        )
    return {"point": point, "bootstrap": bootstrap}


def paired_difference(
    doc_ids: Sequence[str],
    scores_a: Sequence[float],
    scores_b: Sequence[float],
    labels: Sequence[int],
    *,
    point_a: Mapping[str, Any],
    point_b: Mapping[str, Any],
    n_resamples: int = DEFAULT_BOOTSTRAP_RESAMPLES,
    seed: int = DEFAULT_BOOTSTRAP_SEED,
) -> dict[str, Any]:
    """Paired document bootstrap of estimator minus baseline."""
    metrics = {
        "brier": ("brier", brier),
        "ece10": ("ece10", lambda s, y: ece(s, y, bins=10)),
        "auroc": ("auroc", auroc),
        "average_precision": ("average_precision", average_precision),
    }
    out: dict[str, Any] = {}
    for name, (key, fn) in metrics.items():
        out[name] = bootstrap_difference(
            list(doc_ids),
            list(scores_a),
            list(scores_b),
            list(labels),
            fn,
            point_a=point_a.get(key),
            point_b=point_b.get(key),
            n_resamples=n_resamples,
            seed=seed,
        )
    return out


# ---------------------------------------------------------------------------
# Selective automation through the independent evidence routing gate
# ---------------------------------------------------------------------------


def _operating_policy(threshold: float) -> RoutingPolicy:
    return RoutingPolicy(
        field_thresholds={"default": float(threshold)},
        required_fields=("total",),
        blocking_warning_codes=OPERATING_BLOCKING_WARNINGS,
        require_evidence=True,
        honor_validation_gates=True,
        max_retries=0,
        retry_floor=None,
    )


def _doc_error_lists(
    doc_issue_codes: Sequence[str], doc_error_issue_count: int
) -> tuple[list[str], list[str]]:
    if doc_error_issue_count <= 0:
        return [], list(doc_issue_codes)
    errors = [code for code in doc_issue_codes if code in _ERROR_CODE_CANDIDATES]
    if not errors:
        errors = ["__document_error__"]
    warnings = [code for code in doc_issue_codes if code not in errors]
    return errors, warnings


def automation_decisions(
    rows: Sequence[Mapping[str, Any]],
    scores: Sequence[float],
    threshold: float,
) -> dict[str, Any]:
    """Run the routing policy for every (document, run) and return decisions.

    ``rows`` must cover every field of every document-run in the slice, and
    ``scores`` must align with ``rows``. The policy has ``require_evidence``
    set to True: a score can never approve an ungrounded value.
    """
    if len(rows) != len(scores):
        raise ValueError("rows/scores length mismatch")
    policy = _operating_policy(threshold)
    if not policy.require_evidence:
        raise AssertionError("operating policy must require grounded evidence")
    grouped: dict[tuple[str, str], list[int]] = defaultdict(list)
    for index, row in enumerate(rows):
        grouped[(str(row["document_id"]), str(row["extraction_run_id"]))].append(index)

    field_decisions: dict[tuple[str, str, str], str] = {}
    document_decisions: dict[tuple[str, str], str] = {}
    for key in sorted(grouped):
        indices = grouped[key]
        first = rows[indices[0]]
        doc_codes = list(first.get("doc_issue_codes") or [])
        error_codes, warning_codes = _doc_error_lists(
            doc_codes, int(first.get("doc_error_issue_count") or 0)
        )
        fields: dict[str, FieldView] = {}
        for index in indices:
            row = rows[index]
            status = str(row["status"])
            has_value = status in _ACCEPTED_VALUE_STATUSES
            fields[str(row["field"])] = FieldView(
                status=status,
                score=float(scores[index]) if has_value else None,
                has_value=has_value,
                evidence_found=row.get("evidence_found"),
                human_reviewed=False,
            )
        routed = route(
            DocumentView(
                fields=fields,
                error_issue_codes=error_codes,
                warning_issue_codes=warning_codes,
                pipeline_failed=False,
            ),
            policy,
        )
        document_decisions[key] = routed.decision.value
        for name, decision in routed.fields.items():
            field_decisions[(key[0], key[1], name)] = decision.decision
    return {
        "threshold": float(threshold),
        "field_decisions": field_decisions,
        "document_decisions": document_decisions,
    }


def summarize_automation(
    rows: Sequence[Mapping[str, Any]],
    decisions: Mapping[str, Any],
) -> dict[str, Any]:
    """Field acceptance and document auto-approval metrics for one threshold."""
    field_decisions = decisions["field_decisions"]
    document_decisions = decisions["document_decisions"]
    eligible = [row for row in rows if row["estimator_eligible"]]
    accepted_eligible: list[Mapping[str, Any]] = []
    accepted_unscoreable = 0
    for row in rows:
        key = (
            str(row["document_id"]),
            str(row["extraction_run_id"]),
            str(row["field"]),
        )
        if field_decisions.get(key) != "approve":
            continue
        if row["estimator_eligible"]:
            accepted_eligible.append(row)
        else:
            accepted_unscoreable += 1
    correct = [r for r in accepted_eligible if r["label_value_correct"] == 1]
    incorrect = [r for r in accepted_eligible if r["label_value_correct"] == 0]
    wrong_outcomes = Counter(str(r.get("outcome")) for r in incorrect)
    total_correct = sum(1 for r in eligible if r["label_value_correct"] == 1)

    grouped_rows: dict[tuple[str, str], list[Mapping[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped_rows[(str(row["document_id"]), str(row["extraction_run_id"]))].append(row)
    auto_keys = sorted(
        key for key, decision in document_decisions.items() if decision == "auto_approve"
    )
    auto_with_error = []
    for key in auto_keys:
        outcomes = {str(r.get("outcome")) for r in grouped_rows[key]}
        if outcomes & _BAD_OUTCOMES:
            auto_with_error.append(key)
    decisions_count = Counter(document_decisions.values())

    n_accepted = len(accepted_eligible)
    return {
        "threshold": float(decisions["threshold"]),
        "accepted_fields": n_accepted,
        "accepted_unscoreable_fields": accepted_unscoreable,
        "accepted_correct_fields": len(correct),
        "accepted_incorrect_fields": len(incorrect),
        "accepted_error_fields": len(incorrect),
        "accepted_error_outcomes": dict(sorted(wrong_outcomes.items())),
        "accepted_field_precision": round(len(correct) / n_accepted, 6) if n_accepted else None,
        "accepted_field_error_rate": round(len(incorrect) / n_accepted, 6) if n_accepted else None,
        "field_coverage_of_eligible": (
            round(n_accepted / len(eligible), 6) if eligible else None
        ),
        "eligible_fields": len(eligible),
        "field_recall_of_correct": (
            round(len(correct) / total_correct, 6) if total_correct else None
        ),
        "correct_eligible_fields": total_correct,
        "accepted_evidence_states": dict(
            sorted(Counter(_evidence_state(r) for r in accepted_eligible).items())
        ),
        "documents": len(document_decisions),
        "document_decisions": {
            name: decisions_count.get(name, 0)
            for name in ("auto_approve", "human_review", "retry_with_stronger_model", "failed")
        },
        "document_auto_approval_rate": (
            round(len(auto_keys) / len(document_decisions), 6)
            if document_decisions
            else None
        ),
        "auto_approved_documents": len(auto_keys),
        "auto_approved_documents_with_error": len(auto_with_error),
        "auto_approved_document_error_rate": (
            round(len(auto_with_error) / len(auto_keys), 6) if auto_keys else None
        ),
    }


def select_operating_threshold(
    rows: Sequence[Mapping[str, Any]],
    scores: Sequence[float],
    *,
    threshold_grid: Sequence[float] = DEFAULT_THRESHOLD_GRID,
    target_error_rate: float = 0.05,
    min_accepted: int = 20,
    min_coverage: float = 0.0,
) -> dict[str, Any]:
    """Pick an operating threshold using ONLY the provided (calibration) rows.

    Rule, fixed before validation/eval are touched:

    1. Evaluate every candidate threshold with the same evidence-gated policy.
    2. Keep candidates with at least ``min_accepted`` accepted fields and
       error rate <= ``target_error_rate``.
    3. Choose the candidate with the most accepted fields (lowest threshold;
       ties break to the lower threshold).
    4. If none meets the target, choose among candidates with at least
       ``min_accepted`` accepted fields the lowest error rate, then the most
       accepted fields.
    5. If even that is empty, choose the candidate with the most accepted
       fields (ties: lower error rate, lower threshold).
    """
    candidates: list[tuple[float, dict[str, Any]]] = []
    for threshold in threshold_grid:
        decisions = automation_decisions(rows, scores, threshold)
        summary = summarize_automation(rows, decisions)
        candidates.append((float(threshold), summary))

    def valid_candidate(entry: tuple[float, dict[str, Any]]) -> bool:
        threshold, summary = entry
        if summary["accepted_fields"] < min_accepted:
            return False
        if min_coverage > 0 and (summary["field_coverage_of_eligible"] or 0) < min_coverage:
            return False
        return True

    eligible_candidates = [entry for entry in candidates if valid_candidate(entry)]
    target = [
        entry
        for entry in eligible_candidates
        if entry[1]["accepted_field_error_rate"] is not None
        and entry[1]["accepted_field_error_rate"] <= target_error_rate
    ]
    if target:
        chosen = max(
            target,
            key=lambda entry: (
                entry[1]["accepted_fields"],
                -entry[0],
            ),
        )
        reason = "meets target error rate; maximum accepted fields"
        target_met = True
    elif eligible_candidates:
        chosen = min(
            eligible_candidates,
            key=lambda entry: (
                entry[1]["accepted_field_error_rate"]
                if entry[1]["accepted_field_error_rate"] is not None
                else 1.0,
                -entry[1]["accepted_fields"],
                entry[0],
            ),
        )
        reason = "no threshold met the target; lowest error rate with enough accepted"
        target_met = False
    else:
        chosen = max(
            candidates,
            key=lambda entry: (
                entry[1]["accepted_fields"],
                -(entry[1]["accepted_field_error_rate"] or 0.0),
                -entry[0],
            ),
        )
        reason = "no threshold reached min_accepted; maximum accepted fields"
        target_met = False
    return {
        "selected": chosen[1],
        "target_error_rate": target_error_rate,
        "min_accepted": min_accepted,
        "target_met": target_met,
        "reason": reason,
        "n_candidates": len(candidates),
    }

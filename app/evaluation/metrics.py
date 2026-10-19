"""Evaluation metrics with explicit outcome taxonomy and denominators.

Core rules:

- A field is scored only when the dataset annotates it
  (``metadata.annotated_fields``). **A field absent from ground truth is not
  evidence of incorrectness.**
- Outcomes are mutually exclusive: CORRECT / INCORRECT / MISSED (with
  reason) / FALSE_POSITIVE / CORRECT_ABSENT / GT_UNPARSEABLE / SKIPPED.
- Precision/recall use the detection formulation:
  TP=CORRECT, FP=INCORRECT+FALSE_POSITIVE, FN=MISSED, TN=CORRECT_ABSENT.
  Every reported rate ships with its denominator.
- GT_UNPARSEABLE fields (dataset annotation could not be parsed) are
  excluded from correctness rates and counted separately — dataset quality
  is reported, never silently absorbed.
- A pipeline failure scores as: every GT-present field MISSED
  (reason=pipeline_failure), every GT-absent field CORRECT_ABSENT. Failures
  are visible in every aggregate; they are never dropped.
- Document-level exact match is computed over scoreable fields (GT valid or
  annotated-absent); documents whose only problem is an unparseable GT field
  are not penalized for dataset quality, and are flagged.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any

from app.common.contracts import (
    FIELD_NAMES,
    ExtractedDocument,
    FieldStatus,
    FieldValue,
)
from app.evaluation.normalizers import (
    LINE_ITEMS_SKIP_REASON,
    ComparisonPolicy,
    normalize_for_comparison,
    values_match,
)

__all__ = [
    "DocumentComparison",
    "FieldComparison",
    "FieldOutcome",
    "MissReason",
    "aggregate",
    "compare_document",
    "compare_field",
]


class FieldOutcome(StrEnum):
    CORRECT = "correct"
    INCORRECT = "incorrect"
    MISSED = "missed"
    FALSE_POSITIVE = "false_positive"
    CORRECT_ABSENT = "correct_absent"
    GT_UNPARSEABLE = "gt_unparseable"
    SKIPPED = "skipped"


class MissReason(StrEnum):
    NOT_EXTRACTED = "not_extracted"       # pred MISSING
    UNREADABLE = "unreadable"             # pred UNREADABLE
    INVALID = "invalid"                   # pred EXTRACTED_INVALID
    NEEDS_REVIEW_NO_VALUE = "needs_review_no_value"
    PIPELINE_FAILURE = "pipeline_failure"  # whole document failed upstream


_VALUE_STATUSES = (FieldStatus.EXTRACTED, FieldStatus.VALIDATED, FieldStatus.NEEDS_REVIEW)


@dataclass
class FieldComparison:
    field: str
    outcome: FieldOutcome
    miss_reason: MissReason | None = None
    skip_reason: str | None = None
    pred_status: str | None = None
    gt_status: str | None = None
    pred_normalized: str | None = None
    gt_normalized: str | None = None
    pred_raw: str | None = None
    gt_raw: str | None = None

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {"outcome": self.outcome.value}
        for attr in (
            "miss_reason", "skip_reason", "pred_status", "gt_status",
            "pred_normalized", "gt_normalized", "pred_raw", "gt_raw",
        ):
            value = getattr(self, attr)
            if isinstance(value, StrEnum):
                value = value.value
            out[attr] = value
        return out


@dataclass
class DocumentComparison:
    document_id: str
    fields: dict[str, FieldComparison] = field(default_factory=dict)
    exact_match: bool | None = None       # None when no scoreable fields
    has_gt_unparseable: bool = False
    pipeline_failed: bool = False

    @property
    def scoreable_field_count(self) -> int:
        return sum(
            1
            for fc in self.fields.values()
            if fc.outcome
            not in (FieldOutcome.SKIPPED, FieldOutcome.GT_UNPARSEABLE)
        )


def compare_field(
    name: str,
    pred: FieldValue[Any] | None,
    gt: FieldValue[Any],
    *,
    annotated_fields: list[str] | tuple[str, ...] | None,
    policy: ComparisonPolicy | None = None,
    pipeline_failed: bool = False,
) -> FieldComparison:
    """Compare one field prediction against ground truth."""
    policy = policy or ComparisonPolicy()
    pred_status = pred.status.value if pred is not None else None
    gt_status = gt.status.value

    def base(outcome: FieldOutcome, **kw: Any) -> FieldComparison:
        pred_norm = (
            normalize_for_comparison(name, pred.value, policy)
            if pred is not None and pred.value is not None and name != "line_items"
            else None
        )
        gt_norm = (
            normalize_for_comparison(name, gt.value, policy)
            if gt.value is not None and name != "line_items"
            else None
        )
        return FieldComparison(
            field=name,
            outcome=outcome,
            pred_status=pred_status,
            gt_status=gt_status,
            pred_normalized=pred_norm,
            gt_normalized=gt_norm,
            pred_raw=pred.raw_value if pred is not None else None,
            gt_raw=gt.raw_value,
            **kw,
        )

    # Not annotated by the dataset -> never scored.
    if annotated_fields is not None and name not in annotated_fields:
        return base(FieldOutcome.SKIPPED, skip_reason="not_annotated_in_dataset")

    # Ground truth itself unusable -> reported, never silently absorbed.
    if gt.status in (FieldStatus.EXTRACTED_INVALID, FieldStatus.UNREADABLE):
        return base(FieldOutcome.GT_UNPARSEABLE)

    # Line items: explicit SKIP (fair comparison not implemented in M3).
    if name == "line_items":
        return base(FieldOutcome.SKIPPED, skip_reason=LINE_ITEMS_SKIP_REASON)

    gt_has_value = gt.status in _VALUE_STATUSES and gt.value is not None
    pred_has_value = (
        pred is not None and pred.status in _VALUE_STATUSES and pred.value is not None
    )

    if pipeline_failed and pred is None:
        if gt_has_value:
            return base(FieldOutcome.MISSED, miss_reason=MissReason.PIPELINE_FAILURE)
        return base(FieldOutcome.CORRECT_ABSENT)

    if gt_has_value:
        if not pred_has_value:
            reason = MissReason.NOT_EXTRACTED
            if pred is not None:
                if pred.status is FieldStatus.UNREADABLE:
                    reason = MissReason.UNREADABLE
                elif pred.status is FieldStatus.EXTRACTED_INVALID:
                    reason = MissReason.INVALID
                elif pred.status is FieldStatus.NEEDS_REVIEW:
                    reason = MissReason.NEEDS_REVIEW_NO_VALUE
            return base(FieldOutcome.MISSED, miss_reason=reason)
        try:
            match = values_match(name, pred.value, gt.value, policy)
        except NotImplementedError as e:
            return base(FieldOutcome.SKIPPED, skip_reason=str(e))
        return base(FieldOutcome.CORRECT if match else FieldOutcome.INCORRECT)

    # GT annotated-absent (MISSING with the field inside annotated_fields).
    if pred_has_value:
        return base(FieldOutcome.FALSE_POSITIVE)
    return base(FieldOutcome.CORRECT_ABSENT)


def compare_document(
    gt: ExtractedDocument,
    pred: ExtractedDocument | None,
    *,
    policy: ComparisonPolicy | None = None,
    pipeline_failed: bool = False,
) -> DocumentComparison:
    """Compare all schema fields for one document."""
    policy = policy or ComparisonPolicy()
    annotated = gt.metadata.annotated_fields
    result = DocumentComparison(
        document_id=gt.document_id, pipeline_failed=pipeline_failed or pred is None
    )
    bad_outcomes = (FieldOutcome.INCORRECT, FieldOutcome.MISSED, FieldOutcome.FALSE_POSITIVE)
    for name in FIELD_NAMES:
        gt_fv: FieldValue[Any] = getattr(gt, name)
        pred_fv: FieldValue[Any] | None = getattr(pred, name) if pred is not None else None
        fc = compare_field(
            name,
            pred_fv,
            gt_fv,
            annotated_fields=annotated,
            policy=policy,
            pipeline_failed=result.pipeline_failed,
        )
        result.fields[name] = fc
        if fc.outcome is FieldOutcome.GT_UNPARSEABLE:
            result.has_gt_unparseable = True
    scoreable = [fc for fc in result.fields.values() if fc.outcome not in
                 (FieldOutcome.SKIPPED, FieldOutcome.GT_UNPARSEABLE)]
    result.exact_match = (
        all(fc.outcome not in bad_outcomes for fc in scoreable) if scoreable else None
    )
    return result


def _safe_rate(num: int, den: int) -> float | None:
    return (num / den) if den else None


def aggregate(
    comparisons: list[DocumentComparison],
) -> dict[str, Any]:
    """Aggregate per-document comparisons into field- and document-level
    metrics. Every rate is reported together with its denominator."""
    per_field: dict[str, dict[str, Any]] = {}
    for name in FIELD_NAMES:
        outcomes = Counter(fc.outcome for fc in (c.fields[name] for c in comparisons))
        miss_reasons = Counter(
            c.fields[name].miss_reason
            for c in comparisons
            if c.fields[name].outcome is FieldOutcome.MISSED
        )
        tp = outcomes[FieldOutcome.CORRECT]
        tn = outcomes[FieldOutcome.CORRECT_ABSENT]
        fp = outcomes[FieldOutcome.FALSE_POSITIVE]
        wrong = outcomes[FieldOutcome.INCORRECT]
        missed = outcomes[FieldOutcome.MISSED]
        n_scored = tp + tn + fp + wrong + missed
        precision_den = tp + wrong + fp
        recall_den = tp + wrong + missed
        coverage_den = tp + wrong + missed  # GT-present fields
        precision = _safe_rate(tp, precision_den)
        recall = _safe_rate(tp, recall_den)
        f1 = (
            2 * precision * recall / (precision + recall)
            if precision is not None and recall is not None and (precision + recall) > 0
            else None
        )
        per_field[name] = {
            "n_scored": n_scored,
            "counts": {
                "correct": tp,
                "correct_absent": tn,
                "incorrect": wrong,
                "missed": missed,
                "false_positive": fp,
                "gt_unparseable": outcomes[FieldOutcome.GT_UNPARSEABLE],
                "skipped": outcomes[FieldOutcome.SKIPPED],
            },
            "missed_by_reason": {
                (k.value if isinstance(k, MissReason) else str(k)): v
                for k, v in miss_reasons.items()
            },
            "accuracy": _safe_rate(tp + tn, n_scored),
            "precision": precision,
            "precision_denominator": precision_den,
            "recall": recall,
            "recall_denominator": recall_den,
            "f1": f1,
            "coverage": _safe_rate(tp + wrong, coverage_den),
            "coverage_denominator": coverage_den,
        }

    em_docs = [c for c in comparisons if c.exact_match is not None]
    doc_metrics = {
        "n_documents": len(comparisons),
        "n_pipeline_failures": sum(1 for c in comparisons if c.pipeline_failed),
        "n_docs_with_gt_unparseable": sum(1 for c in comparisons if c.has_gt_unparseable),
        "n_em_scoreable": len(em_docs),
        "n_exact_match": sum(1 for c in em_docs if c.exact_match),
        "exact_match_rate": _safe_rate(sum(1 for c in em_docs if c.exact_match), len(em_docs)),
    }
    return {"fields": per_field, "documents": doc_metrics}

"""Evidence-quality and selective-automation metrics.

These metrics answer different questions from extraction accuracy, so they
keep separate denominators:

- **Evidence**: among produced values, how many were checked against the
  source, how many were grounded, and how many were unsupported? Image-only
  VLM output has ``evidence_found=None`` (not checked), which is reported as
  *unchecked*, never as verified.
- **Selective automation**: among field values the routing policy approved,
  how many were correct? Coverage is reported both over produced values and
  over ground-truth-present fields. Document-level auto-approval is separate
  from field-level approval.
- **Risk-coverage**: fields are ordered by serving-time risk tier (validation
  status, evidence grounding, field issues). The curve is a deterministic
  ordering, not a calibrated probability; it is labelled as such.

All functions are pure and take plain records, so they can be unit-tested
without a model or a dataset.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

__all__ = [
    "DocEval",
    "FieldEval",
    "risk_coverage_curve",
    "summarize_evidence",
    "summarize_selective",
]

_BAD_OUTCOMES = frozenset({"incorrect", "missed", "false_positive"})
_VALUE_STATUSES = frozenset({"extracted", "validated", "needs_review"})


@dataclass
class FieldEval:
    field: str
    outcome: str
    pred_status: str | None
    pred_has_value: bool
    evidence_found: bool | None
    source_type: str | None
    issue_codes: tuple[str, ...] = ()
    gt_present: bool = False
    accepted: bool = False
    routing_decision: str | None = None


@dataclass
class DocEval:
    document_id: str
    pipeline_status: str
    exact_match: bool | None
    fields: dict[str, FieldEval] = field(default_factory=dict)
    routing_decision: str | None = None
    routing_reasons: list[str] = field(default_factory=list)
    schema_valid: bool = False


def _rate(num: int, den: int) -> float | None:
    return (num / den) if den else None


def _produced(docs: list[DocEval]) -> list[FieldEval]:
    return [
        f
        for d in docs
        for f in d.fields.values()
        if f.pred_has_value and f.outcome != "skipped"
    ]


def summarize_evidence(docs: list[DocEval]) -> dict[str, Any]:
    produced = _produced(docs)
    checked = [f for f in produced if f.evidence_found is not None]
    grounded = [f for f in checked if f.evidence_found is True]
    unsupported = [f for f in checked if f.evidence_found is False]
    unchecked = [f for f in produced if f.evidence_found is None]
    assignment_errors = [
        f for f in produced if "field_assignment_mismatch" in f.issue_codes
    ]
    conflicts = [f for f in produced if "ocr_vlm_conflict" in f.issue_codes]
    unresolved = [
        f
        for f in produced
        if f.pred_status == "needs_review" or f.evidence_found is not True
    ]
    return {
        "produced_fields": len(produced),
        "evidence_checked_fields": len(checked),
        "evidence_grounded_fields": len(grounded),
        "evidence_unsupported_fields": len(unsupported),
        "evidence_unchecked_fields": len(unchecked),
        "supported_candidate_count": len(grounded),
        "unsupported_candidate_count": len(unsupported),
        "unresolved_candidate_count": len(unresolved),
        "unresolved_candidate_denominator": len(produced),
        "evidence_match_rate": _rate(len(grounded), len(checked)),
        "evidence_match_denominator": len(checked),
        "unsupported_prediction_rate": _rate(len(unsupported), len(produced)),
        "unsupported_prediction_denominator": len(produced),
        "unchecked_evidence_rate": _rate(len(unchecked), len(produced)),
        "field_assignment_error_fields": len(assignment_errors),
        "incorrect_field_assignment_rate": _rate(
            len(assignment_errors), len(produced)
        ),
        "field_assignment_denominator": len(produced),
        "ocr_vlm_conflict_fields": len(conflicts),
        "ocr_vlm_disagreement_count": len(conflicts),
        "ocr_vlm_disagreement_rate": _rate(len(conflicts), len(produced)),
        "ocr_vlm_disagreement_denominator": len(produced),
        "note": (
            "evidence_match_rate uses only fields whose evidence was checked; "
            "image-only VLM values are unchecked (None), not verified. "
            "Unresolved candidates are produced fields that are needs_review "
            "or not grounded in source evidence."
        ),
    }


def summarize_selective(docs: list[DocEval]) -> dict[str, Any]:
    produced = _produced(docs)
    all_fields = [
        f
        for d in docs
        for f in d.fields.values()
        if f.outcome != "skipped"
    ]
    accepted_all = [f for f in produced if f.accepted]
    # GT-unparseable fields have no correctness label; keep them out of the
    # precision denominator and report them separately.
    accepted = [
        f
        for f in accepted_all
        if f.outcome in ("correct", "incorrect", "false_positive", "correct_absent")
    ]
    accepted_unscoreable = [f for f in accepted_all if f not in accepted]
    correct = [f for f in accepted if f.outcome == "correct"]
    incorrect = [f for f in accepted if f.outcome == "incorrect"]
    false_positive = [f for f in accepted if f.outcome == "false_positive"]
    errors = incorrect + false_positive
    # GT-present denominator covers every scoreable GT-present field,
    # including missed fields, so coverage cannot look high when a system
    # produces nothing.
    gt_present = [f for f in all_fields if f.gt_present]
    accepted_grounded = [f for f in accepted if f.evidence_found is True]
    accepted_unsupported = [f for f in accepted if f.evidence_found is False]
    accepted_unchecked = [f for f in accepted if f.evidence_found is None]

    decisions = {"auto_approve": 0, "human_review": 0, "retry_with_stronger_model": 0, "failed": 0}
    for d in docs:
        decisions[d.routing_decision or "failed"] = (
            decisions.get(d.routing_decision or "failed", 0) + 1
        )
    auto_docs = [d for d in docs if d.routing_decision == "auto_approve"]
    auto_with_error = [
        d
        for d in auto_docs
        if any(f.outcome in _BAD_OUTCOMES for f in d.fields.values())
    ]
    auto_exact = [d for d in auto_docs if d.exact_match is True]
    return {
        "accepted_fields": len(accepted),
        "accepted_unscoreable_fields": len(accepted_unscoreable),
        "accepted_correct_fields": len(correct),
        "accepted_incorrect_fields": len(incorrect),
        "accepted_false_positive_fields": len(false_positive),
        "accepted_error_fields": len(errors),
        "accepted_field_precision": _rate(len(correct), len(accepted)),
        "accepted_field_precision_denominator": len(accepted),
        "accepted_field_error_rate": _rate(len(errors), len(accepted)),
        "accepted_field_error_denominator": len(accepted),
        "accepted_grounded_fields": len(accepted_grounded),
        "accepted_unsupported_fields": len(accepted_unsupported),
        "accepted_unchecked_fields": len(accepted_unchecked),
        "unsupported_accepted_field_rate": _rate(
            len(accepted_unsupported), len(accepted)
        ),
        "unsupported_accepted_denominator": len(accepted),
        "field_automation_coverage_of_produced": _rate(len(accepted), len(produced)),
        "field_automation_coverage_of_gt_present": _rate(
            len(accepted), len(gt_present)
        ),
        "field_coverage_denominator_produced": len(produced),
        "field_coverage_denominator_gt_present": len(gt_present),
        "documents": len(docs),
        "document_decisions": decisions,
        "document_auto_approval_rate": _rate(len(auto_docs), len(docs)),
        "human_review_rate": _rate(
            decisions.get("human_review", 0), len(docs)
        ),
        "auto_approved_documents": len(auto_docs),
        "auto_approved_exact_documents": len(auto_exact),
        "auto_approved_documents_with_error": len(auto_with_error),
        "auto_approved_document_error_rate": _rate(
            len(auto_with_error), len(auto_docs)
        ),
        "auto_approved_document_exact_rate": _rate(len(auto_exact), len(auto_docs)),
        "note": (
            "Field approval is counted from per-field routing decisions even "
            "when the document goes to review for another field; document "
            "auto-approval is reported separately."
        ),
    }


def _risk_tier(f: FieldEval) -> int:
    """Serving-time risk tier, low = safer. Never uses ground truth."""
    if f.pred_status == "needs_review":
        return 4
    if f.evidence_found is False:
        return 3
    if f.evidence_found is None:
        return 3
    if f.issue_codes:
        return 2
    if f.pred_status == "validated":
        return 0
    if f.pred_status == "extracted":
        return 1
    return 5


def _evidence_order_token(evidence_found: bool | None) -> str:
    if evidence_found is True:
        return "true"
    if evidence_found is False:
        return "false"
    return "none"


def _serving_order_key(item: tuple[str, FieldEval]) -> tuple[Any, ...]:
    """Canonical serving-time key; never reads ground-truth fields."""
    document_id, f = item
    return (
        _risk_tier(f),
        f.field,
        document_id,
        f.pred_status or "",
        _evidence_order_token(f.evidence_found),
        f.source_type or "",
        tuple(sorted(f.issue_codes)),
        f.accepted,
        f.routing_decision or "",
    )


def _ordered_produced(docs: list[DocEval]) -> list[tuple[str, FieldEval]]:
    """Produced fields in deterministic serving-time order.

    Selection and ordering use only serving-time information and stable
    identifiers, never ground-truth fields such as outcome or gt_present.
    Two records with the same serving-time key are indistinguishable for
    ordering, so their relative order is semantically irrelevant.
    """
    produced = [
        (d.document_id, f)
        for d in docs
        for f in d.fields.values()
        if f.pred_has_value
    ]
    return sorted(produced, key=_serving_order_key)


def risk_coverage_curve(docs: list[DocEval]) -> dict[str, Any]:
    """Cumulative risk as fields are accepted from safest to riskiest tier.

    Coverage is over produced fields. Risk is the error rate among accepted
    fields (incorrect or false-positive outcomes). The ordering is a
    documented heuristic over serving-time signals, not a calibrated score.
    """
    ordered = _ordered_produced(docs)
    produced_fields = len(ordered)
    points: list[dict[str, Any]] = []
    accepted = errors = 0
    for _document_id, f in ordered:
        accepted += 1
        if f.outcome in ("incorrect", "false_positive"):
            errors += 1
        points.append(
            {
                "tier": _risk_tier(f),
                "accepted_fields": accepted,
                "coverage": _rate(accepted, produced_fields),
                "risk": _rate(errors, accepted),
            }
        )
    # Collapse to one point per tier boundary for a readable curve.
    collapsed: list[dict[str, Any]] = []
    for p in points:
        if not collapsed or collapsed[-1]["tier"] != p["tier"]:
            collapsed.append(p)
        else:
            collapsed[-1] = p
    return {
        "points": collapsed,
        "produced_fields": produced_fields,
        "ordering": (
            "validated+grounded+no issues < extracted+grounded+no issues < "
            "grounded+field issues < unchecked/unsupported evidence < needs_review"
        ),
        "note": "Heuristic serving-time ordering; not a calibrated probability.",
    }

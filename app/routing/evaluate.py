"""Measure routing decisions against evaluation outcomes.

Two error views are reported side by side and never conflated:
- approved-field precision: among field values the router accepted, how many
  matched ground truth (denominator = accepted scoreable fields)
- approved-document error rate: among auto-approved documents, how many
  contain at least one wrong/missed/false-positive scoreable field
  (denominator = auto-approved documents)
"""

from __future__ import annotations

from typing import Any

from app.routing.policy import Decision, RoutingResult

BAD_OUTCOMES = {"incorrect", "missed", "false_positive"}
UNSCORED_OUTCOMES = {"skipped", "gt_unparseable"}


def summarize(
    routed: list[tuple[RoutingResult, dict[str, Any]]],
) -> dict[str, Any]:
    """routed: (RoutingResult, predictions-record) pairs for one policy."""
    n_docs = len(routed)
    if not n_docs:
        raise ValueError("nothing routed")

    decision_counts = {d.value: 0 for d in Decision}
    approved_docs = 0
    approved_docs_with_errors = 0
    approved_docs_unscoreable = 0

    fields_accepted = 0
    fields_accepted_correct = 0
    fields_accepted_incorrect = 0
    fields_accepted_unscoreable = 0
    fields_review = 0
    fields_retry = 0

    review_reason_kinds: dict[str, int] = {}

    for result, rec in routed:
        decision_counts[result.decision.value] += 1
        outcomes = {
            name: f["outcome"] for name, f in rec["fields"].items()
        }

        accepted_here = [
            name for name, fd in result.fields.items() if fd.decision == "approve"
        ]
        fields_accepted += len(accepted_here)
        for name in accepted_here:
            outcome = outcomes.get(name)
            if outcome in UNSCORED_OUTCOMES or outcome is None:
                fields_accepted_unscoreable += 1
            elif outcome == "correct":
                fields_accepted_correct += 1
            else:
                fields_accepted_incorrect += 1

        for fd in result.fields.values():
            if fd.decision == "review":
                fields_review += 1
            elif fd.decision == "retry":
                fields_retry += 1
            elif fd.decision in ("missing_required", "invalid_value"):
                fields_review += 1

        if result.decision is Decision.AUTO_APPROVE:
            approved_docs += 1
            scoreable = [o for o in outcomes.values() if o not in UNSCORED_OUTCOMES]
            if not scoreable:
                approved_docs_unscoreable += 1
            elif any(o in BAD_OUTCOMES for o in scoreable):
                approved_docs_with_errors += 1

        for reason in result.reasons:
            key = reason.split(":")[0]
            review_reason_kinds[key] = review_reason_kinds.get(key, 0) + 1

    def rate(num: int, den: int) -> float | None:
        return num / den if den else None

    return {
        "n_documents": n_docs,
        "decision_counts": decision_counts,
        "decision_rates": {k: rate(v, n_docs) for k, v in decision_counts.items()},
        "field_decisions": {
            "accepted": fields_accepted,
            "accepted_correct": fields_accepted_correct,
            "accepted_incorrect": fields_accepted_incorrect,
            "accepted_unscoreable_excluded": fields_accepted_unscoreable,
            "sent_to_review": fields_review,
            "sent_to_retry": fields_retry,
        },
        "approved_field_precision": rate(
            fields_accepted_correct, fields_accepted_correct + fields_accepted_incorrect
        ),
        "approved_field_precision_denominator": (
            fields_accepted_correct + fields_accepted_incorrect
        ),
        "approved_documents": approved_docs,
        "approved_doc_error_rate": rate(approved_docs_with_errors, approved_docs),
        "approved_docs_with_errors": approved_docs_with_errors,
        "approved_docs_unscoreable": approved_docs_unscoreable,
        "reason_kinds": review_reason_kinds,
    }

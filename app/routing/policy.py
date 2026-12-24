"""Routing: decide what happens with each extracted document.

Four outcomes, per the spec: AUTO_APPROVE, RETRY_WITH_STRONGER_MODEL,
HUMAN_REVIEW, FAILED. Decisions use only serving-time information (field
statuses, validation issues, reliability scores) — never ground truth.
Every decision carries machine-readable reasons.

Hard rules baked in:
- Error-severity validation issues always block auto-approval. A document
  that fails a mandatory check goes to review (or retry, if the policy says
  so), never straight through.
- A score exactly at the threshold approves (>= semantics), documented so
  boundary tests mean something.
- No score for a produced value means no approval under the scored policy;
  baselines (scores=None) fall back to the status rule instead.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any

PRODUCED_STATUSES = frozenset({"extracted", "validated", "needs_review"})
VALUE_STATUSES = frozenset({"extracted", "validated"})


class Decision(StrEnum):
    AUTO_APPROVE = "auto_approve"
    RETRY_WITH_STRONGER_MODEL = "retry_with_stronger_model"
    HUMAN_REVIEW = "human_review"
    FAILED = "failed"


@dataclass
class RoutingPolicy:
    # min score to accept a produced value; "default" is the fallback key
    field_thresholds: dict[str, float] = field(
        default_factory=lambda: {"default": 0.9}
    )
    # fields that must carry a value for the document to be approvable
    required_fields: tuple[str, ...] = ("total",)
    # warning codes that also block approval (business choice, e.g.
    # ["ambiguous_amount"]); error-severity issues always block
    blocking_warning_codes: tuple[str, ...] = ()
    # fields whose failures block document approval; None = every produced
    # field gates (strictest). Businesses rarely gate on everything — the
    # dataset's field map or a risk review decides this, NOT outcome labels.
    approval_fields: tuple[str, ...] | None = None
    max_retries: int = 1
    # scores in [retry_floor, threshold) retry with a stronger model instead
    # of going straight to review; None disables retries
    retry_floor: float | None = None
    retry_on_validation_error: bool = False
    # baselines can turn the gates off; real policies never should
    honor_validation_gates: bool = True
    # When True, a produced value is auto-accepted only when its evidence was
    # grounded in the source document (evidence_found is True), unless a human
    # explicitly reviewed it. Values with no evidence check (None) or failed
    # evidence (False) go to review. Explicit baselines can set this to False.
    require_evidence: bool = True

    def __post_init__(self) -> None:
        self.validate()

    def threshold_for(self, field_name: str) -> float:
        return self.field_thresholds.get(
            field_name, self.field_thresholds.get("default", 0.9)
        )

    def validate(self) -> None:
        if not isinstance(self.require_evidence, bool):
            raise ValueError(
                "require_evidence must be a bool, "
                f"got {type(self.require_evidence).__name__}"
            )
        if not self.field_thresholds:
            raise ValueError("field_thresholds must contain at least 'default'")
        for key, t in self.field_thresholds.items():
            if not (0.0 <= t <= 1.0):
                raise ValueError(f"threshold for {key!r} out of [0,1]: {t}")
        if self.retry_floor is not None and not (0.0 <= self.retry_floor <= 1.0):
            raise ValueError("retry_floor out of [0,1]")
        if self.max_retries < 0:
            raise ValueError("max_retries must be >= 0")

    def to_dict(self) -> dict[str, Any]:
        return {
            "field_thresholds": dict(self.field_thresholds),
            "required_fields": list(self.required_fields),
            "approval_fields": list(self.approval_fields) if self.approval_fields else None,
            "blocking_warning_codes": list(self.blocking_warning_codes),
            "max_retries": self.max_retries,
            "retry_floor": self.retry_floor,
            "retry_on_validation_error": self.retry_on_validation_error,
            "honor_validation_gates": self.honor_validation_gates,
            "require_evidence": self.require_evidence,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> RoutingPolicy:
        known = {f for f in cls.__dataclass_fields__}
        unknown = sorted(set(data) - known)
        if unknown:
            raise ValueError(f"unknown policy keys: {unknown}")
        kwargs = dict(data)
        if "required_fields" in kwargs:
            kwargs["required_fields"] = tuple(kwargs["required_fields"])
        if kwargs.get("approval_fields") is not None:
            kwargs["approval_fields"] = tuple(kwargs["approval_fields"])
        if "blocking_warning_codes" in kwargs:
            kwargs["blocking_warning_codes"] = tuple(kwargs["blocking_warning_codes"])
        policy = cls(**kwargs)
        policy.validate()
        return policy


@dataclass
class FieldView:
    """Everything routing needs to know about one field."""

    status: str
    score: float | None = None
    has_value: bool = False
    #: Grounding status from FieldEvidence: True = evidence found in source,
    #: False = evidence claimed but not found, None = not checked.
    evidence_found: bool | None = None
    #: True when an authoritative server-side review record accepted or
    #: corrected this field. Never derived from document evidence text.
    human_reviewed: bool = False


@dataclass
class DocumentView:
    fields: dict[str, FieldView]
    error_issue_codes: list[str] = field(default_factory=list)
    warning_issue_codes: list[str] = field(default_factory=list)
    pipeline_failed: bool = False
    failure_reason: str | None = None


@dataclass
class FieldDecision:
    field: str
    decision: str  # approve | review | retry | missing_required | invalid_value | not_produced
    score: float | None = None
    threshold: float | None = None
    reasons: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "decision": self.decision,
            "score": self.score,
            "threshold": self.threshold,
            "reasons": self.reasons,
        }


@dataclass
class RoutingResult:
    decision: Decision
    reasons: list[str]
    fields: dict[str, FieldDecision]
    retries_done: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "decision": self.decision.value,
            "reasons": self.reasons,
            "retries_done": self.retries_done,
            "fields": {name: fd.to_dict() for name, fd in self.fields.items()},
        }


def _field_passes(view: FieldView, threshold: float) -> bool:
    if threshold <= 0.0:
        return True  # accept-all baseline
    if view.score is not None:
        return view.score >= threshold
    # baseline mode (no scores): accept only business-validated values
    return view.status == "validated"


def route(
    view: DocumentView,
    policy: RoutingPolicy,
    *,
    retries_done: int = 0,
) -> RoutingResult:
    policy.validate()
    reasons: list[str] = []
    field_decisions: dict[str, FieldDecision] = {}

    if view.pipeline_failed:
        return RoutingResult(
            decision=Decision.FAILED,
            reasons=[f"pipeline_failed: {view.failure_reason or 'unknown'}"],
            fields={},
            retries_done=retries_done,
        )

    # mandatory validation gate
    gated = False
    if policy.honor_validation_gates:
        if view.error_issue_codes:
            gated = True
            reasons.append(f"validation_errors: {sorted(set(view.error_issue_codes))}")
        blocking_warns = sorted(
            set(view.warning_issue_codes) & set(policy.blocking_warning_codes)
        )
        if blocking_warns:
            gated = True
            reasons.append(f"blocking_warnings: {blocking_warns}")

    gating = set(policy.approval_fields) if policy.approval_fields else set(view.fields)
    gating |= set(policy.required_fields)

    wants_retry = False       # gating field in retry band
    wants_review = False      # gating field needs a human
    side_review = False       # non-gating field flagged; rides along, doesn't block

    for name, fv in view.fields.items():
        threshold = policy.threshold_for(name)
        if name in policy.required_fields and not fv.has_value:
            fd = FieldDecision(name, "missing_required", None, threshold,
                               [f"required field has no value (status={fv.status})"])
            field_decisions[name] = fd
            wants_review = True
            continue
        is_gating = name in gating
        if fv.status == "needs_review":
            field_decisions[name] = FieldDecision(
                name, "review", fv.score, threshold,
                ["uncertain value (status=needs_review); human review required"],
            )
            if is_gating:
                wants_review = True
            else:
                side_review = True
            continue
        if not fv.has_value:
            if fv.status == "extracted_invalid":
                field_decisions[name] = FieldDecision(
                    name, "invalid_value", fv.score, threshold,
                    ["value failed parsing/validation; needs human eyes"],
                )
                if is_gating:
                    wants_review = True
                else:
                    side_review = True
            else:
                field_decisions[name] = FieldDecision(
                    name, "not_produced", None, None, [f"status={fv.status}"]
                )
            continue

        evidence_ok = fv.evidence_found is True or fv.human_reviewed
        if policy.require_evidence and not evidence_ok:
            field_decisions[name] = FieldDecision(
                name, "review", fv.score, threshold,
                [f"evidence not grounded in source (evidence_found={fv.evidence_found})"],
            )
            if is_gating:
                wants_review = True
            else:
                side_review = True
            continue

        if _field_passes(fv, threshold):
            field_decisions[name] = FieldDecision(
                name, "approve", fv.score, threshold, ["score >= threshold"]
            )
            continue

        # below threshold: retry band or straight to review
        in_retry_band = (
            policy.retry_floor is not None
            and fv.score is not None
            and fv.score >= policy.retry_floor
        )
        if in_retry_band and retries_done < policy.max_retries and is_gating:
            field_decisions[name] = FieldDecision(
                name, "retry", fv.score, threshold,
                [f"score {fv.score:.3f} in retry band [{policy.retry_floor}, {threshold})"],
            )
            wants_retry = True
        else:
            why = (
                f"score {fv.score:.3f} < threshold {threshold:.2f}"
                if fv.score is not None
                else f"status={fv.status} not accepted by baseline rule"
            )
            field_decisions[name] = FieldDecision(
                name, "review", fv.score, threshold, [why]
            )
            if is_gating:
                wants_review = True
            else:
                side_review = True

    if gated and policy.retry_on_validation_error and retries_done < policy.max_retries:
        wants_retry = True

    if wants_retry:
        decision = Decision.RETRY_WITH_STRONGER_MODEL
        reasons.append("fields below threshold within retry band")
    elif gated or wants_review:
        decision = Decision.HUMAN_REVIEW
        if wants_review and not gated:
            reasons.append("one or more fields need review")
    else:
        decision = Decision.AUTO_APPROVE
        if side_review:
            reasons.append("non-gating fields flagged for review; gating fields accepted")
        elif not reasons:
            reasons.append("all required fields present; all produced values accepted")

    return RoutingResult(
        decision=decision,
        reasons=reasons,
        fields=field_decisions,
        retries_done=retries_done,
    )

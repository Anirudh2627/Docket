"""Selective-automation evaluation for the reliability router.

Routing decides which extracted values may be accepted WITHOUT human review.
It never changes what the extractor produced, so every metric here measures
acceptance behaviour, not extraction accuracy.

Denominators (stated explicitly because they are easy to conflate):
- considered field = produced value, invalid value, or missing required field
- accepted field   = routed "approve" and scoreable against ground truth
- reviewed field   = routed "review" / "retry", or invalid / missing required
- rejected field   = invalid value or missing required field: cannot be
  auto-accepted even in principle, regardless of score
- field automation coverage = accepted scoreable / all scoreable fields
- accepted-field precision = accepted correct / accepted scoreable
- document auto coverage = auto-approved documents / documents
- review rate = human-review documents / documents
- rejection rate = failed documents / documents (document level) or the
  invalid/missing share of considered fields (field level; the key says which)

All intervals resample whole documents with a fixed seed: fields of one
document are dependent and must never be split across resamples.
"""

from __future__ import annotations

import random
from typing import Any

from app.routing.policy import Decision, RoutingPolicy, RoutingResult, route
from app.routing.scoring import view_from_record

FIELDS: tuple[str, ...] = (
    "supplier_name",
    "supplier_address",
    "document_date",
    "total",
)
UNSCORED = {"skipped", "gt_unparseable", None}
BAD = {"incorrect", "missed", "false_positive"}
APPROVE = "approve"
REVIEWISH = {"review", "retry", "invalid_value", "missing_required"}


def route_scored(
    records: list[dict[str, Any]],
    policy: RoutingPolicy,
    model: Any,
) -> list[tuple[RoutingResult, dict[str, Any]]]:
    return [(route(view_from_record(rec, model), policy), rec) for rec in records]


def _rate(num: int, den: int) -> float | None:
    return num / den if den else None


def routing_metrics(routed: list[tuple[RoutingResult, dict[str, Any]]]) -> dict[str, Any]:
    n_docs = len(routed)
    decisions = {d.value: 0 for d in Decision}

    considered = accepted = accepted_correct = accepted_incorrect = 0
    accepted_unscoreable = 0
    reviewed = 0
    rejected = 0
    scoreable_fields = 0

    per_field: dict[str, dict[str, int]] = {
        f: {
            "considered": 0,
            "accepted": 0,
            "accepted_correct": 0,
            "accepted_incorrect": 0,
            "reviewed": 0,
            "rejected": 0,
            "scoreable": 0,
        }
        for f in FIELDS
    }
    reason_counts: dict[str, int] = {}

    for result, rec in routed:
        decisions[result.decision.value] += 1
        for name, fd in result.fields.items():
            if name not in per_field:
                continue
            stats = per_field[name]
            outcome = (rec.get("fields") or {}).get(name, {}).get("outcome")
            if outcome not in UNSCORED:
                stats["scoreable"] += 1
                scoreable_fields += 1
            # what does the router classify this field as?
            if fd.decision == APPROVE:
                considered += 1
                accepted += 1
                stats["considered"] += 1
                stats["accepted"] += 1
                if outcome in UNSCORED:
                    accepted_unscoreable += 1
                elif outcome == "correct":
                    accepted_correct += 1
                    stats["accepted_correct"] += 1
                else:
                    accepted_incorrect += 1
                    stats["accepted_incorrect"] += 1
            elif fd.decision in ("review", "retry"):
                considered += 1
                reviewed += 1
                stats["considered"] += 1
                stats["reviewed"] += 1
            elif fd.decision in ("invalid_value", "missing_required"):
                considered += 1
                reviewed += 1
                rejected += 1
                stats["considered"] += 1
                stats["reviewed"] += 1
                stats["rejected"] += 1
            # "not_produced" optional fields are not considered at all
            for reason in fd.reasons:
                key = _reason_kind(fd.decision, reason)
                reason_counts[key] = reason_counts.get(key, 0) + 1

    return {
        "n_documents": n_docs,
        "documents": {
            "decision_counts": decisions,
            "auto_approve": _rate(decisions["auto_approve"], n_docs),
            "human_review": _rate(decisions["human_review"], n_docs),
            "retry": _rate(decisions["retry_with_stronger_model"], n_docs),
            "rejected": _rate(decisions["failed"], n_docs),
        },
        "fields": {
            "considered": considered,
            "accepted": accepted,
            "accepted_correct": accepted_correct,
            "accepted_incorrect": accepted_incorrect,
            "accepted_unscoreable_excluded": accepted_unscoreable,
            "reviewed": reviewed,
            "rejected": rejected,
            "scoreable": scoreable_fields,
            "accepted_field_precision": _rate(
                accepted_correct, accepted_correct + accepted_incorrect
            ),
            "acceptance_rate": _rate(accepted, considered),
            "review_rate": _rate(reviewed, considered),
            "rejection_rate": _rate(rejected, considered),
            "automation_coverage": _rate(accepted, scoreable_fields),
        },
        "per_field": {
            name: {
                **stats,
                "accepted_field_precision": _rate(
                    stats["accepted_correct"],
                    stats["accepted_correct"] + stats["accepted_incorrect"],
                ),
                "acceptance_rate": _rate(stats["accepted"], stats["considered"]),
                "automation_coverage": _rate(stats["accepted"], stats["scoreable"]),
                "rejection_rate": _rate(stats["rejected"], stats["considered"]),
            }
            for name, stats in per_field.items()
            if stats["considered"] or stats["scoreable"]
        },
        "reason_counts": dict(sorted(reason_counts.items())),
    }


def _reason_kind(decision: str, reason: str) -> str:
    if decision == APPROVE:
        return "score_at_or_above_threshold"
    if decision == "retry":
        return "score_in_retry_band"
    if decision == "missing_required":
        return "required_field_missing"
    if decision == "invalid_value":
        return "invalid_value"
    if decision == "not_produced":
        return "optional_field_not_produced"
    if reason.startswith("score"):
        return "score_below_threshold"
    return "status_not_accepted"


def _flatten(metrics: dict[str, Any]) -> dict[str, float | None]:
    out: dict[str, float | None] = {}
    for key, value in metrics["documents"].items():
        if isinstance(value, float) or value is None:
            out[f"documents.{key}"] = value
    for key, value in metrics["fields"].items():
        if isinstance(value, (int, float)) or value is None:
            out[f"fields.{key}"] = None if value is None else float(value)
    for name, stats in metrics["per_field"].items():
        for key in (
            "accepted_field_precision",
            "acceptance_rate",
            "automation_coverage",
            "rejection_rate",
        ):
            out[f"per_field.{name}.{key}"] = stats[key]
    return out


def bootstrap_routing(
    routed: list[tuple[RoutingResult, dict[str, Any]]],
    *,
    resamples: int = 2000,
    seed: int = 20261212,
) -> dict[str, dict[str, float]]:
    n = len(routed)
    rng = random.Random(seed)
    samples: dict[str, list[float]] = {}
    for _ in range(resamples):
        idx = [rng.randrange(n) for _ in range(n)]
        flat = _flatten(routing_metrics([routed[i] for i in idx]))
        for key, value in flat.items():
            if value is not None:
                samples.setdefault(key, []).append(value)
    out: dict[str, dict[str, float]] = {}
    for key, values in samples.items():
        values.sort()
        out[key] = {
            "ci_low": values[int(0.025 * (len(values) - 1))],
            "ci_high": values[int(0.975 * (len(values) - 1))],
            "n_usable_resamples": len(values),
        }
    return out


def risk_coverage_curve(
    records: list[dict[str, Any]],
    model: Any,
    base_policy: RoutingPolicy,
    *,
    grid: tuple[float, ...] = tuple(round(0.05 * i, 2) for i in range(1, 20)),
) -> list[dict[str, Any]]:
    rows = []
    for t in grid:
        policy = RoutingPolicy(
            field_thresholds={"default": t},
            required_fields=base_policy.required_fields,
            approval_fields=base_policy.approval_fields,
            require_evidence=base_policy.require_evidence,
        )
        metrics = routing_metrics(route_scored(records, policy, model))
        rows.append(
            {
                "threshold": t,
                "field_automation_coverage": metrics["fields"]["automation_coverage"],
                "accepted_field_precision": metrics["fields"]["accepted_field_precision"],
                "accepted_fields": metrics["fields"]["accepted"],
                "doc_auto_coverage": metrics["documents"]["auto_approve"],
                "review_rate": metrics["documents"]["human_review"],
            }
        )
    return rows


def target_check(
    metrics: dict[str, Any],
    ci: dict[str, float] | None,
    *,
    target: float = 0.95,
    min_accepted: int = 30,
) -> dict[str, Any]:
    point = metrics["fields"]["accepted_field_precision"]
    n = metrics["fields"]["accepted_correct"] + metrics["fields"]["accepted_incorrect"]
    lo = None if ci is None else ci["ci_low"]
    reasons = []
    if point is None or n == 0:
        reasons.append("no accepted scoreable fields, so precision is undefined")
    else:
        if point < target:
            reasons.append(f"point precision {point:.3f} is below {target:.2f}")
        if lo is not None and lo < target:
            reasons.append(f"95% CI lower bound {lo:.3f} is below {target:.2f}")
        if n < min_accepted:
            reasons.append(f"only {n} accepted fields (< {min_accepted})")
    demonstrated = not reasons
    return {
        "target": target,
        "point_precision": point,
        "ci_low": lo,
        "n_accepted_scoreable": n,
        "min_accepted_required": min_accepted,
        "demonstrated": demonstrated,
        "reasons": reasons,
    }


def compare_policies(
    records: list[dict[str, Any]],
    policies: dict[str, tuple[RoutingPolicy, Any]],
    *,
    resamples: int = 2000,
    seed: int = 20261212,
) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for name, (policy, model) in policies.items():
        routed = route_scored(records, policy, model) if model is not None else \
            route_records(records, policy)
        metrics = routing_metrics(routed)
        out[name] = {
            "metrics": metrics,
            "bootstrap": bootstrap_routing(routed, resamples=resamples, seed=seed),
        }
    return out


def route_records(
    records: list[dict[str, Any]], policy: RoutingPolicy
) -> list[tuple[RoutingResult, dict[str, Any]]]:
    return route_scored(records, policy, None)


def ci_for(ci: dict[str, Any], key: str) -> dict[str, float] | None:
    """Bootstrap CI for a flattened metric path, or None if undefined."""
    return ci.get(key)


SUPPORTED_POLICY_STATUS = "active"


def verify_frozen_policy(
    selected_on: dict[str, Any],
    *,
    calib_split: str,
    manifest_hash: str | None,
    model_sha256: str,
    policy_status: str | None = None,
) -> list[str]:
    """Return the reasons a policy cannot be evaluated as a frozen threshold.

    An empty list means the policy is an active policy selected on the expected
    calibration split, from the same manifest assignment, with the same model
    file. ``policy_status`` is the file's top-level status when it declares
    one (``"active"`` or ``"legacy_reference"``); a missing status means the
    file predates the marker and is treated as active, which is why provenance
    hashes stay mandatory.
    """
    errors: list[str] = []
    if policy_status is not None and policy_status != SUPPORTED_POLICY_STATUS:
        errors.append(
            f"policy status is {policy_status!r}, not {SUPPORTED_POLICY_STATUS!r}: "
            "legacy/reference policies cannot be evaluated as frozen choices"
        )
    if selected_on.get("split") != calib_split:
        errors.append(
            f"policy was selected on {selected_on.get('split')!r}, not {calib_split!r}"
        )
    recorded_manifest = selected_on.get("manifest_assignment_hash")
    if not recorded_manifest:
        errors.append("policy does not record manifest_assignment_hash")
    elif recorded_manifest != manifest_hash:
        errors.append("policy was selected on a different manifest assignment")
    recorded_model = selected_on.get("model_sha256")
    if not recorded_model:
        errors.append("policy does not record model_sha256")
    elif recorded_model != model_sha256:
        errors.append("policy was selected with a different model file")
    return errors

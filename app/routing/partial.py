"""Field-level partial automation metrics.

Automation happens per field. A document does NOT need every field accepted
for some fields to be auto-accepted; only document approval needs the
mandatory fields.

Denominators, stated once and used everywhere:
- expected field: ground truth exists for it (outcome correct/incorrect/missed)
- produced field: the pipeline produced a value (router decision is not
  "not_produced")
- accepted: router decision "approve"
- reviewed: decision "review"/"retry"
- rejected: decision "invalid_value" (needs reprocessing or manual entry)
- missing: decision "missing_required", or expected but never produced

coverage_produced = accepted / produced
coverage_expected = accepted / expected
missing_field_rate = missing / expected
field_review_rate = reviewed / produced
field_rejection_rate = rejected / produced
document completion = all mandatory fields produced, over all documents
mandatory satisfaction = all mandatory fields accepted, over all documents

Intervals resample documents only.
"""

from __future__ import annotations

import random
from typing import Any

from app.routing.policy import Decision, RoutingPolicy, RoutingResult, route
from app.routing.scoring import view_from_record

GT_PRESENT = {"correct", "incorrect", "missed"}
GT_ABSENT = {"correct_absent", "false_positive"}
UNSCORED = {"skipped", "gt_unparseable", None}


def route_scored(
    records: list[dict[str, Any]], policy: RoutingPolicy, model: Any
) -> list[tuple[RoutingResult, dict[str, Any]]]:
    return [(route(view_from_record(rec, model), policy), rec) for rec in records]


def verify_frozen_policy(
    selected_on: dict[str, Any],
    *,
    model_sha256: str,
    manifest_hash: str | None,
    business_config_sha256: str,
) -> list[str]:
    """Reasons a policy is not the frozen, leakage-free choice. Empty = ok."""
    problems: list[str] = []
    if selected_on.get("split") != "calibration":
        problems.append("policy was not selected on the calibration split")
    if selected_on.get("method") != "cross_fitted":
        problems.append("policy was not selected from cross-fitted scores")
    if selected_on.get("model_sha256") != model_sha256:
        problems.append("policy was selected with a different model file")
    if selected_on.get("manifest_assignment_hash") != manifest_hash:
        problems.append("policy was selected on a different manifest assignment")
    if selected_on.get("business_config_sha256") != business_config_sha256:
        problems.append("policy was selected with a different business config")
    return problems


def automation_metrics(
    routed: list[tuple[RoutingResult, dict[str, Any]]],
    *,
    expected_fields: tuple[str, ...],
    mandatory_fields: tuple[str, ...],
) -> dict[str, Any]:
    n_docs = len(routed)
    decisions = {d.value: 0 for d in Decision}
    completed_docs = 0
    satisfied_docs = 0

    def blank() -> dict[str, int]:
        return {
            "expected": 0,
            "produced": 0,
            "accepted": 0,
            "accepted_correct": 0,
            "accepted_incorrect": 0,
            "reviewed": 0,
            "rejected": 0,
            "missing": 0,
        }

    total = blank()
    per_field = {name: blank() for name in expected_fields}

    for result, rec in routed:
        decisions[result.decision.value] += 1
        mandatory_produced = True
        mandatory_accepted = True
        for name in expected_fields:
            fd = result.fields.get(name)
            if fd is None:
                continue
            outcome = (rec.get("fields") or {}).get(name, {}).get("outcome")
            expected = outcome in GT_PRESENT
            produced = fd.decision not in ("not_produced", "missing_required")
            accepted = fd.decision == "approve"
            reviewed = fd.decision in ("review", "retry")
            rejected = fd.decision == "invalid_value"
            missing = fd.decision == "missing_required" or (
                outcome == "missed" and not produced
            )

            is_mandatory = name in mandatory_fields
            if is_mandatory:
                mandatory_produced = mandatory_produced and produced
                mandatory_accepted = mandatory_accepted and accepted

            for target in (total, per_field[name]):
                target["expected"] += int(expected)
                target["produced"] += int(produced)
                target["accepted"] += int(accepted)
                target["reviewed"] += int(reviewed)
                target["rejected"] += int(rejected)
                target["missing"] += int(missing)
                if accepted:
                    if outcome == "correct":
                        target["accepted_correct"] += 1
                    elif outcome in GT_PRESENT or outcome in GT_ABSENT:
                        target["accepted_incorrect"] += 1
        completed_docs += int(mandatory_produced)
        satisfied_docs += int(mandatory_accepted)

    def rate(num: int, den: int) -> float | None:
        return num / den if den else None

    def summary(counts: dict[str, int]) -> dict[str, Any]:
        accepted_scored = counts["accepted_correct"] + counts["accepted_incorrect"]
        return {
            **counts,
            "accepted_precision": rate(counts["accepted_correct"], accepted_scored),
            "accepted_scored": accepted_scored,
            "coverage_produced": rate(counts["accepted"], counts["produced"]),
            "coverage_expected": rate(counts["accepted"], counts["expected"]),
            "review_rate": rate(counts["reviewed"], counts["produced"]),
            "rejection_rate": rate(counts["rejected"], counts["produced"]),
            "missing_field_rate": rate(counts["missing"], counts["expected"]),
        }

    return {
        "n_documents": n_docs,
        "documents": {
            "decision_counts": decisions,
            "auto_approve": rate(decisions["auto_approve"], n_docs),
            "human_review": rate(decisions["human_review"], n_docs),
            "retry": rate(decisions["retry_with_stronger_model"], n_docs),
            "failed": rate(decisions["failed"], n_docs),
            "completion_rate": rate(completed_docs, n_docs),
            "mandatory_satisfaction": rate(satisfied_docs, n_docs),
            "completed_documents": completed_docs,
            "satisfied_documents": satisfied_docs,
        },
        "fields": summary(total),
        "per_field": {
            name: summary(counts) for name, counts in per_field.items()
        },
    }


def _flatten(metrics: dict[str, Any]) -> dict[str, float]:
    out: dict[str, float] = {}
    for key, value in metrics["documents"].items():
        if isinstance(value, float):
            out[f"documents.{key}"] = value
    for key, value in metrics["fields"].items():
        if isinstance(value, float):
            out[f"fields.{key}"] = value
    for name, stats in metrics["per_field"].items():
        for key in (
            "accepted_precision",
            "coverage_produced",
            "coverage_expected",
            "review_rate",
            "rejection_rate",
            "missing_field_rate",
        ):
            if stats.get(key) is not None:
                out[f"per_field.{name}.{key}"] = stats[key]
    return out


def bootstrap_automation(
    routed: list[tuple[RoutingResult, dict[str, Any]]],
    *,
    expected_fields: tuple[str, ...],
    mandatory_fields: tuple[str, ...],
    resamples: int = 2000,
    seed: int = 20261212,
) -> dict[str, dict[str, float]]:
    n = len(routed)
    rng = random.Random(seed)
    samples: dict[str, list[float]] = {}
    for _ in range(resamples):
        idx = [rng.randrange(n) for _ in range(n)]
        flat = _flatten(
            automation_metrics(
                [routed[i] for i in idx],
                expected_fields=expected_fields,
                mandatory_fields=mandatory_fields,
            )
        )
        for key, value in flat.items():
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


def risk_coverage(
    records: list[dict[str, Any]],
    model: Any,
    policy: RoutingPolicy,
    *,
    expected_fields: tuple[str, ...],
    mandatory_fields: tuple[str, ...],
    grid: tuple[float, ...] = tuple(round(0.05 * i, 2) for i in range(1, 20)),
) -> list[dict[str, Any]]:
    rows = []
    for t in grid:
        sweep = RoutingPolicy(
            field_thresholds={"default": t},
            required_fields=policy.required_fields,
            approval_fields=policy.approval_fields,
            max_retries=policy.max_retries,
            require_evidence=policy.require_evidence,
        )
        metrics = automation_metrics(
            route_scored(records, sweep, model),
            expected_fields=expected_fields,
            mandatory_fields=mandatory_fields,
        )
        rows.append(
            {
                "threshold": t,
                "accepted_precision": metrics["fields"]["accepted_precision"],
                "coverage_produced": metrics["fields"]["coverage_produced"],
                "coverage_expected": metrics["fields"]["coverage_expected"],
                "accepted_fields": metrics["fields"]["accepted"],
                "doc_auto_approve": metrics["documents"]["auto_approve"],
                "mandatory_satisfaction": metrics["documents"]["mandatory_satisfaction"],
            }
        )
    return rows


def target_check(
    metrics: dict[str, Any], ci: dict[str, float] | None, *,
    target: float = 0.95, min_accepted: int = 30,
) -> dict[str, Any]:
    fields = metrics["fields"]
    point = fields["accepted_precision"]
    n = fields["accepted_scored"]
    lo = None if ci is None else ci["ci_low"]
    reasons: list[str] = []
    if point is None or n == 0:
        reasons.append("no accepted scoreable fields; precision undefined")
    else:
        if point < target:
            reasons.append(f"point precision {point:.3f} is below {target:.2f}")
        if lo is not None and lo < target:
            reasons.append(f"95% CI lower bound {lo:.3f} is below {target:.2f}")
        if n < min_accepted:
            reasons.append(f"only {n} accepted scoreable fields (< {min_accepted})")
    return {
        "target": target,
        "point_precision": point,
        "ci_low": lo,
        "n_accepted_scored": n,
        "min_accepted_required": min_accepted,
        "demonstrated": not reasons,
        "reasons": reasons,
    }

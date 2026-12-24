"""Evaluate reliability-aware selective automation on held-out data.

The estimator and the thresholds are frozen inputs this script only READS:
it refuses a policy that was not selected on the calibration split, and it
refuses a policy whose recorded model hash differs from the loaded model.
Validation labels are used for evaluation only; nothing here selects or
adjusts a threshold.

Usage:
    python scripts/evaluate_selective_routing.py \
        --manifest experiments/splits/sroie_v1.manifest.json \
        --split validation \
        --calib-split calibration \
        --calib-pred experiments/runs/sroie_cal_rule_based_tess540/predictions.jsonl \
        --pred experiments/runs/sroie_val_rule_based_tess540/predictions.jsonl \
        --model reports/reliability_calibration_v1/model.json \
        --policy configs/routing/sroie_rulebased_calonly_p95.json \
        --out-dir reports/selective_routing_v1
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from app.calibration.estimator import ReliabilityModel  # noqa: E402
from app.calibration.features import load_split_ids  # noqa: E402
from app.evaluation.artifacts import git_info  # noqa: E402
from app.routing.policy import RoutingPolicy  # noqa: E402
from app.routing.selective import (  # noqa: E402
    FIELDS,
    ci_for,
    compare_policies,
    risk_coverage_curve,
    route_scored,
    target_check,
    verify_frozen_policy,
)


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_records(path: Path, ids: set[str]) -> list[dict[str, Any]]:
    records = []
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                rec = json.loads(line)
                if rec["document_id"] in ids:
                    records.append(rec)
    records.sort(key=lambda r: r["document_id"])
    return records


def baseline_policies(gating: tuple[str, ...], required: tuple[str, ...]) -> dict[str, Any]:
    return {
        "accept_validated (current gate)": RoutingPolicy(
            field_thresholds={"default": 0.5},
            required_fields=required,
            approval_fields=gating,
            honor_validation_gates=True,
            require_evidence=False,
        ),
        "accept_all": RoutingPolicy(
            field_thresholds={"default": 0.0},
            required_fields=(),
            approval_fields=None,
            honor_validation_gates=False,
            require_evidence=False,
        ),
    }


def fmt(value: float | None) -> str:
    return "n/a" if value is None else f"{value:.3f}"


def ci_text(entry: dict[str, float] | None) -> str:
    if not entry:
        return "n/a"
    return f"[{entry['ci_low']:.3f}, {entry['ci_high']:.3f}]"


def render_markdown(payload: dict[str, Any]) -> str:
    run = payload["run"]
    sel = payload["policies"]["selected"]
    lines = [
        "# Selective routing with the calibration-trained reliability model",
        "",
        f"- split: `{run['split']}` ({run['n_documents']} documents); test split sealed",
        f"- policy: `{run['policy']}` selected on `{run['policy_selected_on']}`",
        f"- model: `{run['model']}` (sha256 `{run['model_sha256'][:16]}…`)",
        f"- policy sha256: `{run['policy_sha256'][:16]}…`",
        f"- manifest assignment hash: `{run['manifest_assignment_hash']}`",
        f"- code commit: `{run['git']['commit']}` (dirty: {run['git']['dirty']})",
        f"- bootstrap: {run['resamples']} document-level resamples, seed {run['seed']}",
        "",
        "Routing controls which produced values are accepted. It does not change",
        "the extractor, so these numbers are acceptance behaviour, not accuracy.",
        "",
        "## Selected policy (frozen before evaluation)",
        "",
        "| field | threshold | calibration precision | cal accepted | target reachable |",
        "|---|---|---|---|---|",
    ]
    for name, row in payload["thresholds"].items():
        lines.append(
            f"| {name} | {row['threshold']:.2f} | {fmt(row['precision_at_threshold'])} "
            f"| {row['n_accepted']} | {'no' if row['target_unreachable'] else 'yes'} |"
        )
    m = sel["metrics"]
    b = sel["bootstrap"]
    lines += [
        "",
        "## Aggregate result (validation)",
        "",
        "| metric | value | 95% CI | count |",
        "|---|---|---|---|",
        f"| accepted-field precision | {fmt(m['fields']['accepted_field_precision'])} "
        f"| {ci_text(ci_for(b, 'fields.accepted_field_precision'))} "
        f"| {m['fields']['accepted_correct'] + m['fields']['accepted_incorrect']} "
        "accepted scoreable |",
        f"| field automation coverage | {fmt(m['fields']['automation_coverage'])} "
        f"| {ci_text(ci_for(b, 'fields.automation_coverage'))} "
        f"| {m['fields']['accepted']} / {m['fields']['scoreable']} scoreable fields |",
        f"| field review rate | {fmt(m['fields']['review_rate'])} "
        f"| {ci_text(ci_for(b, 'fields.review_rate'))} "
        f"| {m['fields']['reviewed']} / {m['fields']['considered']} considered fields |",
        f"| field rejection rate | {fmt(m['fields']['rejection_rate'])} "
        f"| {ci_text(ci_for(b, 'fields.rejection_rate'))} "
        f"| {m['fields']['rejected']} / {m['fields']['considered']} considered fields |",
        f"| document auto-approval coverage | {fmt(m['documents']['auto_approve'])} "
        f"| {ci_text(ci_for(b, 'documents.auto_approve'))} "
        f"| {m['documents']['decision_counts']['auto_approve']} / {m['n_documents']} documents |",
        f"| document review rate | {fmt(m['documents']['human_review'])} "
        f"| {ci_text(ci_for(b, 'documents.human_review'))} "
        f"| {m['documents']['decision_counts']['human_review']} documents |",
        f"| document rejection (failed) rate | {fmt(m['documents']['rejected'])} "
        f"| {ci_text(ci_for(b, 'documents.rejected'))} "
        f"| {m['documents']['decision_counts']['failed']} documents |",
        "",
        "## Per-field result (validation)",
        "",
        "| field | accepted precision | 95% CI | accepted | scoreable "
        "| coverage | review | rejected |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for name in FIELDS:
        stats = m["per_field"].get(name)
        if not stats:
            continue
        key = f"per_field.{name}.accepted_field_precision"
        lines.append(
            f"| {name} | {fmt(stats['accepted_field_precision'])} | {ci_text(ci_for(b, key))} "
            f"| {stats['accepted']} | {stats['scoreable']} "
            f"| {fmt(stats['automation_coverage'])} | {stats['reviewed']} | {stats['rejected']} |"
        )
    lines += [
        "",
        "## 95% accepted-field precision target",
        "",
        f"Demonstrated: **{'yes' if payload['target_check']['demonstrated'] else 'no'}**.",
        "",
    ]
    if payload["target_check"]["reasons"]:
        lines += [f"- {r}" for r in payload["target_check"]["reasons"]]
        lines.append("")
    lines += [
        "The target counts as demonstrated only when the point estimate AND the",
        "95% interval lower bound reach 0.95 with at least "
        f"{payload['target_check']['min_accepted_required']} accepted scoreable fields.",
        "",
        "## Comparison with the current routing policy",
        "",
        "| policy | doc auto | doc review | accepted-field precision "
        "| field coverage | accepted n |",
        "|---|---|---|---|---|---|",
    ]
    for name, entry in payload["policies"].items():
        em = entry["metrics"]
        lines.append(
            f"| {name} | {fmt(em['documents']['auto_approve'])} "
            f"| {fmt(em['documents']['human_review'])} "
            f"| {fmt(em['fields']['accepted_field_precision'])} "
            f"| {fmt(em['fields']['automation_coverage'])} "
            f"| {em['fields']['accepted_correct'] + em['fields']['accepted_incorrect']} |"
        )
    lines += [
        "",
        "## Why fields were routed where they were (validation)",
        "",
        "| reason | count |",
        "|---|---|",
    ]
    for reason, count in m["reason_counts"].items():
        lines.append(f"| {reason} | {count} |")
    lines += [
        "",
        "## Risk-coverage curve (validation, uniform threshold)",
        "",
        "| threshold | field coverage | accepted precision | accepted fields "
        "| doc auto | doc review |",
        "|---|---|---|---|---|---|",
    ]
    for row in payload["risk_coverage"]:
        lines.append(
            f"| {row['threshold']:.2f} | {fmt(row['field_automation_coverage'])} "
            f"| {fmt(row['accepted_field_precision'])} | {row['accepted_fields']} "
            f"| {fmt(row['doc_auto_coverage'])} | {fmt(row['review_rate'])} |"
        )
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--manifest", type=Path, required=True)
    ap.add_argument("--split", default="validation")
    ap.add_argument("--calib-split", default="calibration")
    ap.add_argument("--calib-pred", type=Path, required=True)
    ap.add_argument("--pred", type=Path, action="append", required=True)
    ap.add_argument("--model", type=Path, required=True)
    ap.add_argument("--policy", type=Path, required=True)
    ap.add_argument("--previous-policy", type=Path, default=None,
                    help="legacy committed policy (e.g. sroie_rulebased_p85.json), "
                         "reported as a reference only; never provenance-checked "
                         "and never used as the frozen policy")
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--resamples", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=20261212)
    ap.add_argument("--target", type=float, default=0.95)
    ap.add_argument("--min-accepted", type=int, default=30)
    ap.add_argument("--no-plots", action="store_true")
    ap.add_argument("--allow-test-split", action="store_true")
    args = ap.parse_args(argv)

    if args.split == "test" and not args.allow_test_split:
        print("ERROR: 'test' is sealed; selective routing is evaluated on "
              "validation.", file=sys.stderr)
        return 2

    policy_file = json.loads(args.policy.read_text(encoding="utf-8"))
    selected_on = policy_file.get("selected_on") or {}
    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    model = ReliabilityModel.load(args.model)
    model_sha = sha256(args.model)
    problems = verify_frozen_policy(
        selected_on,
        calib_split=args.calib_split,
        manifest_hash=manifest.get("assignment_hash"),
        model_sha256=model_sha,
        policy_status=policy_file.get("policy_status"),
    )
    if problems:
        for problem in problems:
            print(f"ERROR: {problem}", file=sys.stderr)
        print("refusing to evaluate a policy that is not a frozen calibration choice.",
              file=sys.stderr)
        return 2

    calib_ids = load_split_ids(args.manifest, args.calib_split)
    val_ids = load_split_ids(args.manifest, args.split)
    if calib_ids & val_ids:
        print("ERROR: calibration and evaluation splits overlap.", file=sys.stderr)
        return 2
    calib_records = load_records(args.calib_pred, calib_ids)
    records: list[dict[str, Any]] = []
    for path in args.pred:
        records.extend(load_records(path, val_ids))
    records.sort(key=lambda r: r["document_id"])
    if not records:
        print(f"ERROR: no prediction records for split {args.split!r}", file=sys.stderr)
        return 2

    policy = RoutingPolicy.from_dict(policy_file["policy"])
    from dataclasses import replace

    # Business-gating variant: only the payment field gates document
    # approval. This is a configuration choice (total is what gets paid),
    # not a threshold change and not a choice made from validation outcomes.
    total_gates = replace(policy, approval_fields=("total",))
    policies = {
        "selected": (policy, model),
        "selected_total_gates": (total_gates, model),
        "accept_validated (current gate)": (
            baseline_policies(policy.approval_fields or tuple(FIELDS), policy.required_fields)[
                "accept_validated (current gate)"
            ],
            None,
        ),
        "accept_all": (
            baseline_policies((), ())["accept_all"],
            None,
        ),
    }
    if args.previous_policy:
        prev_file = json.loads(args.previous_policy.read_text(encoding="utf-8"))
        policies["previous_p95_policy (reference)"] = (
            RoutingPolicy.from_dict(prev_file["policy"]),
            model,
        )

    comparisons = compare_policies(
        records, policies, resamples=args.resamples, seed=args.seed
    )
    selected_metrics = comparisons["selected"]["metrics"]
    selected_ci = comparisons["selected"]["bootstrap"]
    per_field_targets = {
        name: target_check(
            {"fields": {
                "accepted_field_precision": selected_metrics["per_field"][name][
                    "accepted_field_precision"
                ],
                "accepted_correct": selected_metrics["per_field"][name]["accepted_correct"],
                "accepted_incorrect": selected_metrics["per_field"][name]["accepted_incorrect"],
            }},
            ci_for(selected_ci, f"per_field.{name}.accepted_field_precision"),
            target=args.target,
            min_accepted=args.min_accepted,
        )
        for name in FIELDS
        if name in selected_metrics["per_field"]
    }
    payload = {
        "run": {
            "tool": "docket.evaluate_selective_routing",
            "created_at": datetime.now(UTC).isoformat(timespec="seconds"),
            "split": args.split,
            "calib_split": args.calib_split,
            "n_documents": len(records),
            "n_calibration_documents": len(calib_records),
            "manifest_assignment_hash": manifest.get("assignment_hash"),
            "manifest_candidate_ids_hash": manifest.get("candidate_ids_hash"),
            "manifest_dataset": manifest.get("dataset"),
            "manifest_seed": manifest.get("seed"),
            "model": str(args.model),
            "model_sha256": model_sha,
            "model_training_meta": model.meta,
            "policy": str(args.policy),
            "policy_sha256": sha256(args.policy),
            "policy_selected_on": selected_on.get("split"),
            "policy_created_at": selected_on.get("created_at"),
            "policy_target_precision": selected_on.get("target_precision"),
            "policy_provenance_verified": True,
            "resamples": args.resamples,
            "seed": args.seed,
            "git": git_info(),
            "test_split": "sealed; not loaded",
        },
        "thresholds": selected_on.get("per_field", {}),
        "policies": comparisons,
        "target_check": target_check(
            {"fields": {
                "accepted_field_precision": selected_metrics["fields"][
                    "accepted_field_precision"
                ],
                "accepted_correct": selected_metrics["fields"]["accepted_correct"],
                "accepted_incorrect": selected_metrics["fields"]["accepted_incorrect"],
            }},
            ci_for(selected_ci, "fields.accepted_field_precision"),
            target=args.target,
            min_accepted=args.min_accepted,
        ),
        "per_field_target_check": per_field_targets,
        "risk_coverage": risk_coverage_curve(records, model, policy),
    }

    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / "routing_evaluation.json").write_text(
        json.dumps(payload, indent=2) + "\n", encoding="utf-8"
    )
    (args.out_dir / "SELECTIVE_ROUTING.md").write_text(
        render_markdown(payload), encoding="utf-8"
    )
    with open(args.out_dir / "decisions.jsonl", "w", encoding="utf-8") as fh:
        for result, rec in route_scored(records, policy, model):
            fh.write(json.dumps({
                "document_id": rec["document_id"],
                "decision": result.decision.value,
                "reasons": result.reasons,
                "fields": {
                    name: {
                        **fd.to_dict(),
                        "outcome": (rec.get("fields") or {}).get(name, {}).get("outcome"),
                    }
                    for name, fd in result.fields.items()
                },
            }) + "\n")

    if not args.no_plots:
        try:
            _plot(payload["risk_coverage"], args.out_dir)
        except ImportError:
            print("matplotlib missing; skipped plot")

    print(f"split={args.split} documents={len(records)} policies={list(comparisons)}")
    print(f"target {args.target:.2f} demonstrated: "
          f"{'yes' if payload['target_check']['demonstrated'] else 'no'}")
    print(f"outputs: {args.out_dir}")
    return 0


def _plot(rows: list[dict[str, Any]], out_dir: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(5, 4))
    ax.plot(
        [r["field_automation_coverage"] for r in rows],
        [r["accepted_field_precision"] for r in rows],
        marker="o",
        ms=3,
    )
    ax.set_xlabel("field automation coverage")
    ax.set_ylabel("accepted-field precision")
    ax.set_title("Selective routing: coverage vs accepted precision")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_dir / "risk_coverage.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    raise SystemExit(main())

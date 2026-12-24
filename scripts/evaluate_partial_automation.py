"""Evaluate the FROZEN cross-fitted policy on the validation split.

Field-level automation only: accepting a field never requires accepting the
whole document. Document approval requires the business-configured mandatory
fields, nothing else.

The policy must have been selected from CROSS-FITTED calibration scores and
must name this model, manifest, and business config by hash; otherwise the
script refuses to run. Validation labels are used only to measure outcomes.

Outputs into --out-dir: automation_metrics.json, decisions.jsonl. Render the
Markdown report from the JSON artifact with scripts/render_partial_report.py.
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
from app.routing.partial import (  # noqa: E402
    automation_metrics,
    bootstrap_automation,
    risk_coverage,
    route_scored,
    target_check,
    verify_frozen_policy,
)
from app.routing.policy import RoutingPolicy  # noqa: E402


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


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--manifest", type=Path, required=True)
    ap.add_argument("--split", default="validation")
    ap.add_argument("--pred", type=Path, required=True)
    ap.add_argument("--model", type=Path, required=True)
    ap.add_argument("--policy", type=Path, required=True)
    ap.add_argument("--business-config", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--resamples", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=20261212)
    ap.add_argument("--target", type=float, default=0.95)
    ap.add_argument("--min-accepted", type=int, default=30)
    ap.add_argument("--allow-test-split", action="store_true")
    args = ap.parse_args(argv)

    if args.split == "test" and not args.allow_test_split:
        print("ERROR: test split is sealed.", file=sys.stderr)
        return 2

    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    business = json.loads(args.business_config.read_text(encoding="utf-8"))
    policy_file = json.loads(args.policy.read_text(encoding="utf-8"))
    selected_on = policy_file.get("selected_on") or {}
    model = ReliabilityModel.load(args.model)

    problems = verify_frozen_policy(
        selected_on,
        model_sha256=sha256(args.model),
        manifest_hash=manifest.get("assignment_hash"),
        business_config_sha256=sha256(args.business_config),
    )
    if problems:
        for problem in problems:
            print(f"ERROR: {problem}", file=sys.stderr)
        print("refusing to evaluate a policy that is not the frozen choice.",
              file=sys.stderr)
        return 2

    expected = tuple(business["expected_fields"])
    mandatory = tuple(business["mandatory_fields"])
    gates = tuple(business["document_approval_gates"])
    for name in mandatory:
        if name not in expected:
            print(f"ERROR: mandatory field {name!r} is not expected", file=sys.stderr)
            return 2

    ids = load_split_ids(args.manifest, args.split)
    records = load_records(args.pred, ids)
    if not records:
        print(f"ERROR: no records for split {args.split!r}", file=sys.stderr)
        return 2

    policy = RoutingPolicy.from_dict(policy_file["policy"])
    accept_all = RoutingPolicy(
        field_thresholds={"default": 0.0},
        required_fields=mandatory,
        approval_fields=gates,
        honor_validation_gates=False,
        require_evidence=False,
    )
    accept_validated = RoutingPolicy(
        field_thresholds={"default": 0.5},
        required_fields=mandatory,
        approval_fields=gates,
        honor_validation_gates=True,
        require_evidence=False,
    )

    def evaluate(name: str, pol: RoutingPolicy, m: ReliabilityModel | None):
        routed = route_scored(records, pol, m)
        metrics = automation_metrics(routed, expected_fields=expected,
                                     mandatory_fields=mandatory)
        ci = bootstrap_automation(
            routed, expected_fields=expected, mandatory_fields=mandatory,
            resamples=args.resamples, seed=args.seed,
        )
        return routed, metrics, ci

    routed, metrics, ci = evaluate("frozen", policy, model)
    comparisons = {
        "frozen": {"metrics": metrics, "bootstrap": ci},
        "accept_all (no router)": {
            "metrics": evaluate("accept_all", accept_all, None)[1]
        },
        "accept_validated (status rule)": {
            "metrics": evaluate("accept_validated", accept_validated, None)[1]
        },
    }
    # A business-gating variant of the frozen policy is NOT introduced here:
    # gates are fixed by the business config before evaluation.

    per_field_targets = {}
    for name in expected:
        stats = metrics["per_field"][name]
        per_field_targets[name] = target_check(
            {"fields": {
                "accepted_precision": stats["accepted_precision"],
                "accepted_scored": stats["accepted_scored"],
            }},
            ci.get(f"per_field.{name}.accepted_precision"),
            target=args.target, min_accepted=args.min_accepted,
        )

    payload = {
        "run": {
            "tool": "docket.evaluate_partial_automation",
            "created_at": datetime.now(UTC).isoformat(timespec="seconds"),
            "split": args.split,
            "n_documents": len(records),
            "test_split": "sealed; not loaded",
            "manifest_assignment_hash": manifest.get("assignment_hash"),
            "model": str(args.model),
            "model_sha256": sha256(args.model),
            "policy": str(args.policy),
            "policy_sha256": sha256(args.policy),
            "policy_selected_on": selected_on.get("split"),
            "policy_method": selected_on.get("method"),
            "business_config": str(args.business_config),
            "business_config_sha256": sha256(args.business_config),
            "expected_fields": list(expected),
            "mandatory_fields": list(mandatory),
            "document_approval_gates": list(gates),
            "resamples": args.resamples,
            "seed": args.seed,
            "git": git_info(),
        },
        "target_check": target_check(
            {"fields": {
                "accepted_precision": metrics["fields"]["accepted_precision"],
                "accepted_scored": metrics["fields"]["accepted_scored"],
            }},
            ci.get("fields.accepted_precision"),
            target=args.target, min_accepted=args.min_accepted,
        ),
        "per_field_target_check": per_field_targets,
        "policies": comparisons,
        "risk_coverage": risk_coverage(
            records, model, policy,
            expected_fields=expected, mandatory_fields=mandatory,
        ),
    }

    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / "automation_metrics.json").write_text(
        json.dumps(payload, indent=2) + "\n", encoding="utf-8"
    )
    with open(args.out_dir / "decisions.jsonl", "w", encoding="utf-8") as fh:
        for result, rec in routed:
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

    print(f"split={args.split} documents={len(records)}")
    print(f"accepted precision={metrics['fields']['accepted_precision']:.3f} "
          f"coverage_produced={metrics['fields']['coverage_produced']:.3f} "
          f"coverage_expected={metrics['fields']['coverage_expected']:.3f}")
    print(f"doc auto={metrics['documents']['auto_approve']:.3f} "
          f"completion={metrics['documents']['completion_rate']:.3f} "
          f"mandatory_satisfaction={metrics['documents']['mandatory_satisfaction']:.3f}")
    print(f"target {args.target:.2f} demonstrated: "
          f"{'yes' if payload['target_check']['demonstrated'] else 'no'}")
    print(f"outputs: {args.out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

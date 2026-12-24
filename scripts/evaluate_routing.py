"""Evaluate routing policies against held-out evaluation outcomes.

Compares three policies on the SAME documents:
  1. scored          — the selected thresholds + reliability model
  2. accept_validated— baseline: accept fields business validation promoted
  3. accept_all      — baseline: accept everything the pipeline produced

Reports auto-approval coverage, precision among accepted field values, the
share of approved documents containing at least one error (a different
quantity — both are reported with denominators), review/retry rates, plus a
threshold sweep for the coverage-risk curve.

Usage:
    python scripts/evaluate_routing.py \
        --manifest experiments/splits/sroie_v1.manifest.json \
        --split validation \
        --pred experiments/runs/sroie_val_rulebased_v2/predictions.jsonl \
        --model reports/reliability_v1/model.json \
        --policy configs/routing/sroie_rulebased_p95.json \
        --out-dir reports/routing_v1
"""

from __future__ import annotations

import argparse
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
from app.routing.evaluate import summarize  # noqa: E402
from app.routing.policy import RoutingPolicy, route  # noqa: E402
from app.routing.scoring import view_from_record  # noqa: E402

SWEEP = [round(0.05 * i, 2) for i in range(20)]  # 0.00..0.95


def load_records(pred_paths: list[Path], ids: set[str]) -> list[dict[str, Any]]:
    records = []
    for path in pred_paths:
        with open(path, encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                rec = json.loads(line)
                if rec["document_id"] in ids:
                    records.append(rec)
    return records


def run_policy(
    records: list[dict[str, Any]],
    policy: RoutingPolicy,
    model: ReliabilityModel | None,
) -> list[tuple[Any, dict[str, Any]]]:
    routed = []
    for rec in records:
        view = view_from_record(rec, model)
        result = route(view, policy)
        routed.append((result, rec))
    return routed


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--manifest", type=Path, required=True)
    ap.add_argument("--split", default="validation")
    ap.add_argument("--pred", type=Path, action="append", required=True)
    ap.add_argument("--model", type=Path, required=True)
    ap.add_argument("--policy", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--approval-fields", default=None,
                    help="comma-separated business-gating fields for the "
                         "'scored_business' comparison policy")
    ap.add_argument("--no-plots", action="store_true")
    ap.add_argument("--allow-test-split", action="store_true")
    args = ap.parse_args(argv)

    if args.split == "test" and not args.allow_test_split:
        print("ERROR: 'test' is sealed for final reporting only; use validation "
              "for development runs or pass --allow-test-split deliberately.",
              file=sys.stderr)
        return 2

    ids = load_split_ids(args.manifest, args.split)
    records = load_records(args.pred, ids)
    if not records:
        print(f"ERROR: no prediction records for split {args.split!r}", file=sys.stderr)
        return 2

    model = ReliabilityModel.load(args.model)
    policy_file = json.loads(args.policy.read_text(encoding="utf-8"))
    scored_policy = RoutingPolicy.from_dict(policy_file["policy"])

    baseline_validated = RoutingPolicy(
        field_thresholds={"default": 0.5},  # ignored without scores; status rule applies
        required_fields=scored_policy.required_fields,
        honor_validation_gates=True,
        require_evidence=False,
    )
    baseline_all = RoutingPolicy(
        field_thresholds={"default": 0.0},  # threshold 0 == accept everything produced
        required_fields=(),
        honor_validation_gates=False,
        require_evidence=False,
    )

    comparisons = {
        "scored": summarize(run_policy(records, scored_policy, model)),
        "accept_validated": summarize(run_policy(records, baseline_validated, None)),
        "accept_all": summarize(run_policy(records, baseline_all, None)),
    }
    if args.approval_fields:
        from dataclasses import replace

        business = replace(
            scored_policy,
            approval_fields=tuple(
                f.strip() for f in args.approval_fields.split(",") if f.strip()
            ),
        )
        comparisons["scored_business"] = summarize(run_policy(records, business, model))
        summary_extra = business.to_dict()
    else:
        summary_extra = None

    # threshold sweep (uniform default threshold, gates on) for coverage-risk
    sweep_rows = []
    for t in SWEEP:
        p = RoutingPolicy(
            field_thresholds={"default": t},
            required_fields=scored_policy.required_fields,
            honor_validation_gates=True,
            require_evidence=scored_policy.require_evidence,
        )
        summary = summarize(run_policy(records, p, model))
        sweep_rows.append(
            {
                "threshold": t,
                "doc_auto_coverage": summary["decision_rates"]["auto_approve"],
                "approved_doc_error_rate": summary["approved_doc_error_rate"],
                "approved_field_precision": summary["approved_field_precision"],
                "fields_accepted": summary["field_decisions"]["accepted"],
            }
        )

    # decision log with outcomes joined in (local artifact; gitignored dirs)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    routed = run_policy(records, scored_policy, model)
    with open(args.out_dir / "decisions.jsonl", "w", encoding="utf-8") as fh:
        for result, rec in routed:
            entry = {
                "document_id": rec["document_id"],
                "decision": result.decision.value,
                "reasons": result.reasons,
                "retries_done": result.retries_done,
                "fields": {
                    name: {
                        **fd.to_dict(),
                        "outcome": rec["fields"].get(name, {}).get("outcome"),
                    }
                    for name, fd in result.fields.items()
                },
            }
            fh.write(json.dumps(entry) + "\n")

    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    summary_out = {
        "run": {
            "tool": "docket.evaluate_routing",
            "created_at": datetime.now(UTC).isoformat(timespec="seconds"),
            "split": args.split,
            "manifest_assignment_hash": manifest.get("assignment_hash"),
            "n_documents": len(records),
            "model": str(args.model),
            "model_meta": model.meta,
            "policy_file": str(args.policy),
            "policy": policy_file.get("policy"),
            "policy_business_variant": summary_extra,
            "policy_selected_on": policy_file.get("selected_on", {}).get("split"),
        },
        "comparison": comparisons,
        "threshold_sweep": sweep_rows,
    }
    (args.out_dir / "routing_summary.json").write_text(
        json.dumps(summary_out, indent=2) + "\n", encoding="utf-8"
    )

    if not args.no_plots:
        try:
            plot_sweep(sweep_rows, args.out_dir)
        except ImportError:
            print("matplotlib missing; skipped plots")

    # console report
    print(f"split={args.split} documents={len(records)}")
    print(
        f"{'policy':<18}{'auto_cov':>9}{'fld_prec':>9}{'doc_err':>9}"
        f"{'review':>8}{'retry':>7}{'failed':>7}"
    )
    for name, s in comparisons.items():
        def pct(x):
            return "n/a" if x is None else f"{x:.3f}"
        print(
            f"{name:<18}"
            f"{pct(s['decision_rates']['auto_approve']):>9}"
            f"{pct(s['approved_field_precision']):>9}"
            f"{pct(s['approved_doc_error_rate']):>9}"
            f"{pct(s['decision_rates']['human_review']):>8}"
            f"{pct(s['decision_rates']['retry_with_stronger_model']):>7}"
            f"{pct(s['decision_rates']['failed']):>7}"
        )
    print("\ndenominators: see routing_summary.json (field precision counts accepted "
          "scoreable fields only; doc error rate counts auto-approved documents)")
    print(f"outputs: {args.out_dir}")
    return 0


def plot_sweep(sweep_rows: list[dict[str, Any]], out_dir: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    cov = [r["doc_auto_coverage"] for r in sweep_rows]
    doc_err = [r["approved_doc_error_rate"] for r in sweep_rows]
    fld_prec = [r["approved_field_precision"] for r in sweep_rows]
    fig, ax = plt.subplots(figsize=(5, 4))
    ax.plot(cov, doc_err, marker="o", ms=3, label="approved-doc error rate")
    ax.plot(cov, [None if p is None else 1 - p for p in fld_prec], marker="s", ms=3,
            label="1 - accepted-field precision")
    ax.set_xlabel("document auto-approval coverage")
    ax.set_ylabel("error among accepted")
    ax.set_title("Routing coverage vs risk (validation split)")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_dir / "routing_coverage_risk.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    raise SystemExit(main())

"""Freeze a routing policy from CROSS-FITTED calibration scores.

Thresholds must not be selected on scores that saw their own labels. This
script reads the persisted cross-fitted calibration predictions, re-derives
them from the base model to prove artifact integrity, selects per-field
thresholds, and writes a frozen policy file. It never reads validation data.

Objective (documented in the output): for each field, pick the LOWEST
threshold whose accepted precision on cross-fitted calibration scores meets
--target, with at least --min-accepted accepted values. If no threshold
reaches the target, keep the most precise operating point and record
`target_unreachable: true` — an unreachable target is a finding.

Usage:
    python scripts/select_crossfit_policy.py \
        --reliability-report reports/reliability_crossfit_v1/metrics.json \
        --crossfit-predictions reports/reliability_crossfit_v1/predictions.jsonl \
        --model reports/reliability_crossfit_v1/model.json \
        --business-config configs/business/sroie_fields.json \
        --calib-pred experiments/runs/sroie_cal_rule_based_tess540/predictions.jsonl \
        --out configs/routing/sroie_crossfit_p95.json
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from datetime import UTC, datetime
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from app.calibration.crossfit import cross_fitted_probabilities  # noqa: E402
from app.calibration.estimator import ReliabilityModel  # noqa: E402
from app.calibration.features import iter_rows  # noqa: E402
from app.routing.policy import RoutingPolicy  # noqa: E402
from app.routing.thresholds import select_field_thresholds  # noqa: E402


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--reliability-report", type=Path, required=True)
    ap.add_argument("--crossfit-predictions", type=Path, required=True)
    ap.add_argument("--model", type=Path, required=True)
    ap.add_argument("--business-config", type=Path, required=True)
    ap.add_argument("--calib-pred", type=Path, required=True,
                    help="calibration prediction records, to re-derive scores")
    ap.add_argument("--target", type=float, default=0.95)
    ap.add_argument("--min-accepted", type=int, default=5)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args(argv)

    report = json.loads(args.reliability_report.read_text(encoding="utf-8"))
    protocol = report["protocol"]
    if protocol.get("base_fit_split") != "train":
        print("ERROR: reliability report was not fit on the train split.",
              file=sys.stderr)
        return 2
    if report["model"]["sha256"] != sha256(args.model):
        print("ERROR: model file does not match the reliability report.",
              file=sys.stderr)
        return 2

    model = ReliabilityModel.load(args.model)
    rows, labels, docs, fields = [], [], [], []
    for row, label, doc, field in iter_rows([args.calib_pred]):
        rows.append(row)
        labels.append(label)
        docs.append(doc)
        fields.append(field)

    # Re-derive cross-fitted scores and require an exact match with the
    # persisted artifact. This proves the policy is selected on the
    # cross-fitted scores that were actually reported.
    scores, info = cross_fitted_probabilities(
        model, rows, labels, docs,
        n_folds=protocol["folds"], seed=protocol["crossfit_seed"],
    )
    persisted = {}
    with open(args.crossfit_predictions, encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            rec = json.loads(line)
            if rec["split"] == "calibration":
                persisted[(rec["document_id"], rec["field"])] = rec["score"]
    for i, (doc, field) in enumerate(zip(docs, fields, strict=True)):
        key = (doc, field)
        if key not in persisted or abs(persisted[key] - scores[i]) > 1e-6:
            print(f"ERROR: persisted cross-fitted score mismatch for {key}",
                  file=sys.stderr)
            return 2

    selections = select_field_thresholds(
        [(fields[i], scores[i], labels[i]) for i in range(len(rows))],
        args.target, min_accepted=args.min_accepted,
    )
    business = json.loads(args.business_config.read_text(encoding="utf-8"))
    mandatory = tuple(business["mandatory_fields"])
    gates = tuple(business["document_approval_gates"])
    for name in mandatory:
        if name not in business["expected_fields"]:
            print(f"ERROR: mandatory field {name!r} is not an expected field.",
                  file=sys.stderr)
            return 2

    policy = RoutingPolicy(
        field_thresholds={name: sel.threshold for name, sel in selections.items()},
        required_fields=mandatory,
        approval_fields=gates,
        max_retries=1,
    )
    out = {
        "policy": policy.to_dict(),
        "business_config": business,
        "selected_on": {
            "split": "calibration",
            "method": "cross_fitted",
            "n_rows": len(rows),
            "n_documents": len(set(docs)),
            "target_precision": args.target,
            "min_accepted": args.min_accepted,
            "objective": (
                "lowest threshold whose cross-fitted accepted precision meets "
                "the target with at least min_accepted values; unreachable "
                "fields keep the most precise point and are flagged"
            ),
            "model": str(args.model),
            "model_sha256": sha256(args.model),
            "reliability_report": str(args.reliability_report),
            "reliability_report_sha256": sha256(args.reliability_report),
            "business_config": str(args.business_config),
            "business_config_sha256": sha256(args.business_config),
            "manifest_assignment_hash": report["metadata"]["manifest"]["assignment_hash"],
            "crossfit": {
                "folds": protocol["folds"],
                "seed": protocol["crossfit_seed"],
                "fold_temperatures": info["folds"],
            },
            "per_field": {name: sel.to_dict() for name, sel in selections.items()},
            "created_at": datetime.now(UTC).isoformat(timespec="seconds"),
        },
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")

    print(f"cross-fitted calibration rows={len(rows)} documents={len(set(docs))}")
    for name, sel in selections.items():
        flag = "  [TARGET UNREACHABLE]" if sel.target_unreachable else ""
        prec = "n/a" if sel.precision_at_threshold is None else f"{sel.precision_at_threshold:.3f}"
        print(f"  {name:<22} t={sel.threshold:.2f} prec={prec} n={sel.n_accepted}{flag}")
    print(f"mandatory={mandatory} gates={gates}")
    print(f"policy written: {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

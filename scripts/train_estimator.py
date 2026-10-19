"""Train the field-reliability estimator and evaluate it honestly.

Three splits, three roles, enforced by document-id sets from the split
manifest (not by which file you point at):

    --train-pred  rows the logistic model is fit on        (train split)
    --calib-pred  rows used to fit temperature scaling     (calibration split)
    --eval-pred   rows used for reported metrics           (validation split)

The eval split may not be 'test' without --allow-test-split (same friction
as run_evaluation.py). All three id sets must be disjoint or the script
refuses to run.

Outputs (into --out-dir): model.json (JSON coefficients, no pickle),
metrics.json, reliability.png, coverage_risk.png (unless --no-plots).

Usage:
    python scripts/train_estimator.py \
        --manifest experiments/splits/sroie_v1.manifest.json \
        --train-split train --calib-split calibration --eval-split validation \
        --train-pred experiments/runs/sroie_train_rulebased_v1_a/predictions.jsonl \
        --train-pred experiments/runs/sroie_train_rulebased_v1_b/predictions.jsonl \
        --calib-pred experiments/runs/sroie_cal_rulebased_v1/predictions.jsonl \
        --eval-pred  experiments/runs/sroie_val_rulebased_v2/predictions.jsonl \
        --out-dir reports/reliability_v1
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from app.calibration.estimator import (  # noqa: E402
    fit_temperature,
    train_logistic,
)
from app.calibration.features import (  # noqa: E402
    FEATURE_NAMES,
    assert_disjoint,
    iter_rows,
    load_split_ids,
    rows_to_matrix,
)
from app.calibration.metrics import (  # noqa: E402
    brier,
    coverage_risk,
    ece,
    pr_points,
    reliability_bins,
    risk_at_coverage,
)

COVERAGES = (0.5, 0.6, 0.7, 0.8, 0.9, 1.0)


def collect(pred_paths: list[Path] | Path, ids: set[str]):
    if isinstance(pred_paths, Path):
        pred_paths = [pred_paths]
    rows, labels, fields = [], [], []
    for row, label, _doc, field in iter_rows(pred_paths, allowed_ids=ids):
        rows.append(row)
        labels.append(label)
        fields.append(field)
    return rows, labels, fields


def eval_scores(scores: list[float], y: list[int]) -> dict[str, Any]:
    out: dict[str, Any] = {
        "n": len(scores),
        "base_rate": (sum(y) / len(y)) if y else None,
        "brier": brier(scores, y),
        "ece10": ece(scores, y, bins=10),
        "reliability_bins": reliability_bins(scores, y, bins=10),
        "at_coverage": {
            str(c): risk_at_coverage(scores, y, c) for c in COVERAGES
        },
    }
    pts = pr_points(scores, y)
    if pts and sum(y):
        # average precision, step-wise over the PR curve
        ap, prev_r = 0.0, 0.0
        for p in pts:
            if p["recall"] is None:
                continue
            ap += p["precision"] * (p["recall"] - prev_r)
            prev_r = p["recall"]
        out["average_precision"] = ap
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--manifest", type=Path, required=True)
    ap.add_argument("--train-split", default="train")
    ap.add_argument("--calib-split", default="calibration")
    ap.add_argument("--eval-split", default="validation")
    ap.add_argument("--train-pred", type=Path, action="append", default=[])
    ap.add_argument("--calib-pred", type=Path, default=None)
    ap.add_argument("--eval-pred", type=Path, action="append", required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--model", type=Path, default=None,
                    help="frozen model to load (required with --eval-only)")
    ap.add_argument("--l2", type=float, default=1.0)
    ap.add_argument("--no-plots", action="store_true")
    ap.add_argument("--eval-only", action="store_true",
                    help="skip training; evaluate the given --model as-is "
                         "(final reporting on a sealed split)")
    ap.add_argument("--allow-test-split", action="store_true")
    args = ap.parse_args(argv)

    for role in ("train", "calib", "eval"):
        split = getattr(args, f"{role}_split")
        if split == "test" and not args.allow_test_split:
            print(
                f"ERROR: {role} split is 'test' — sealed. Use validation for "
                "development; --allow-test-split only for final reporting.",
                file=sys.stderr,
            )
            return 2

    try:
        id_sets = {
            args.train_split: load_split_ids(args.manifest, args.train_split),
            args.calib_split: load_split_ids(args.manifest, args.calib_split),
            args.eval_split: load_split_ids(args.manifest, args.eval_split),
        }
        assert_disjoint(id_sets)
    except ValueError as e:
        print(f"ERROR: {e}", file=sys.stderr)
        return 2

    if args.eval_only:
        from app.calibration.estimator import ReliabilityModel as _RM

        if args.model is None:
            print("ERROR: --eval-only requires --model", file=sys.stderr)
            return 2
        model = _RM.load(args.model)
        eval_rows, eval_y, eval_fields = collect(args.eval_pred, id_sets[args.eval_split])
        if not eval_rows:
            print("ERROR: no eval rows", file=sys.stderr)
            return 2
        print(f"eval-only mode: frozen model {args.model} "
              f"(T={model.temperature}); eval rows={len(eval_rows)} "
              f"positive rate={sum(eval_y)/len(eval_y):.3f}")
    else:
        if not args.train_pred or args.calib_pred is None:
            print("ERROR: training mode requires --train-pred and --calib-pred",
                  file=sys.stderr)
            return 2
        train_rows, train_y, _ = collect(args.train_pred, id_sets[args.train_split])
        calib_rows, calib_y, _ = collect(args.calib_pred, id_sets[args.calib_split])
        eval_rows, eval_y, eval_fields = collect(args.eval_pred, id_sets[args.eval_split])
        if not train_rows or not calib_rows or not eval_rows:
            print(
                f"ERROR: empty row sets (train={len(train_rows)} calib={len(calib_rows)} "
                f"eval={len(eval_rows)}); run run_evaluation.py on those splits first",
                file=sys.stderr,
            )
            return 2

        print(f"rows: train={len(train_rows)} calib={len(calib_rows)} eval={len(eval_rows)}")
        for name, y in (("train", train_y), ("calib", calib_y), ("eval", eval_y)):
            print(f"  {name} positive rate: {sum(y)/len(y):.3f}")

        model = train_logistic(rows_to_matrix(train_rows), train_y, list(FEATURE_NAMES), l2=args.l2)
        model.meta.update(
            {
                "train_split": args.train_split,
                "calib_split": args.calib_split,
                "eval_split": args.eval_split,
                "manifest": str(args.manifest),
            }
        )

        # temperature on the calibration split only
        model.temperature = fit_temperature(model, calib_rows, calib_y)
        print(f"temperature: {model.temperature} (fit on {args.calib_split} split)")

    scores = [model.score(r) for r in eval_rows]
    result = eval_scores(scores, eval_y)

    # baselines on the same eval rows
    ocr_scores = [r["ocr_conf"] if r["has_conf"] else 0.5 for r in eval_rows]
    fixed_scores = [r["status_validated"] for r in eval_rows]
    result["baselines"] = {
        "ocr_confidence": eval_scores(ocr_scores, eval_y),
        "fixed_rule_validated": eval_scores(fixed_scores, eval_y),
    }

    # per-field breakdown
    by_field: dict[str, Any] = {}
    for fname in sorted(set(eval_fields)):
        idx = [i for i, f in enumerate(eval_fields) if f == fname]
        if len(idx) < 5:
            continue
        fs = [scores[i] for i in idx]
        fy = [eval_y[i] for i in idx]
        by_field[fname] = {
            "n": len(idx),
            "base_rate": sum(fy) / len(fy),
            "brier": brier(fs, fy),
            "ece10": ece(fs, fy, bins=10),
            "risk_at_cov80": risk_at_coverage(fs, fy, 0.8),
        }
    result["per_field"] = by_field

    # honest verdict, with a documented rule rather than vibes
    verdict = (
        "reasonably calibrated (ECE10 < 0.05 on eval split)"
        if result["ece10"] < 0.05
        else "NOT well calibrated — treat outputs as a risk score, not a probability"
    )
    result["verdict"] = verdict
    print(f"eval brier={result['brier']:.4f} ece10={result['ece10']:.4f}")
    print(f"verdict: {verdict}")
    for c in COVERAGES:
        pt = result["at_coverage"][str(c)]
        if pt:
            print(
                f"  coverage {c:.0%}: risk={pt['risk']:.3f} "
                f"precision={pt['precision']:.3f} n={pt['n']}"
            )

    args.out_dir.mkdir(parents=True, exist_ok=True)
    if not args.eval_only:
        model.save(args.out_dir / "model.json")
    (args.out_dir / "metrics.json").write_text(
        json.dumps(result, indent=2) + "\n", encoding="utf-8"
    )

    if not args.no_plots:
        try:
            make_plots(scores, eval_y, result, args.out_dir)
        except ImportError:
            print("matplotlib not installed — skipping plots (pip install -e '.[exp]')")

    print(f"outputs: {args.out_dir}")
    return 0


def make_plots(
    scores: list[float], y: list[int], result: dict[str, Any], out_dir: Path
) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(4.5, 4.5))
    for b in result["reliability_bins"]:
        if b["n"]:
            ax.scatter(b["mean_score"], b["mean_label"], s=10 + b["n"] / 2, alpha=0.7)
    ax.plot([0, 1], [0, 1], "k--", lw=1)
    ax.set_xlabel("predicted score")
    ax.set_ylabel("observed correctness")
    ax.set_title(f"Reliability (ECE10={result['ece10']:.3f})")
    fig.tight_layout()
    fig.savefig(out_dir / "reliability.png", dpi=150)
    plt.close(fig)

    curve = coverage_risk(scores, y)
    fig, ax = plt.subplots(figsize=(4.5, 4.5))
    ax.plot([p["coverage"] for p in curve], [p["risk"] for p in curve], lw=1.5)
    base = result["base_rate"]
    if base is not None:
        ax.axhline(1 - base, color="grey", ls="--", lw=1, label="accept-everything risk")
    ax.set_xlabel("coverage (fraction auto-accepted)")
    ax.set_ylabel("risk (error rate among accepted)")
    ax.set_title("Selective risk vs coverage")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_dir / "coverage_risk.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    raise SystemExit(main())

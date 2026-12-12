"""Render REPORT.md from the cross-fitted reliability metrics JSON artifact."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

METRICS = ("brier", "ece10", "auroc", "average_precision")


def fmt(value: float | None) -> str:
    return "n/a" if value is None else f"{value:.4f}"


def ci(entry: dict, metric: str) -> str:
    boot = entry.get("bootstrap") or {}
    block = boot.get(metric) or {}
    if block.get("ci_low") is None:
        return "n/a"
    return f"[{block['ci_low']:.4f}, {block['ci_high']:.4f}]"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--metrics", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args(argv)

    d = json.loads(args.metrics.read_text(encoding="utf-8"))
    p = d["protocol"]
    fam = d["metrics"]
    meta = d["metadata"]
    lines = [
        "# Leakage-free reliability evaluation",
        "",
        "The base estimator is fit on the TRAIN split only. The calibration split",
        "is never used to fit the base model. Calibration is measured with",
        "document-level cross-fitting: each fold's temperature comes from the other",
        "folds, so no document is scored by a calibrator that saw its label. The",
        "deployment temperature is then fit on the full calibration split "
        f"(T = {p['deployment_temperature']}). The validation split is evaluated",
        "once with the frozen deployment model. The test split was not loaded.",
        "",
        f"- base fit split: `{p['base_fit_split']}`",
        f"- calibrator fit split: `{p['calibrator_fit_split']}`",
        f"- folds: {p['folds']}, cross-fit seed: {p['crossfit_seed']}, base seed: {p['base_seed']}",
        f"- bootstrap: {meta['bootstrap']['resamples']} document-level resamples, "
        f"seed {meta['bootstrap']['seed']}",
        f"- manifest assignment hash: `{meta['manifest']['assignment_hash']}`",
        f"- model sha256: `{d['model']['sha256']}`",
        f"- code commit: `{meta['git']['commit']}` (dirty: {meta['git']['dirty']})",
        "",
        "## Metric families (the distinction matters)",
        "",
        "| family | meaning |",
        "|---|---|",
    ]
    for name, meaning in p["metric_families"].items():
        lines.append(f"| {name} | {meaning} |")
    lines += [
        "",
        "| family | rows | docs | Brier | ECE10 | AUROC | AvgPrec |",
        "|---|---|---|---|---|---|---|",
    ]
    for name, m in fam.items():
        lines.append(
            f"| {name} | {m['n_rows']} | {m['n_documents']} "
            f"| {fmt(m['brier'])} | {fmt(m['ece10'])} | {fmt(m['auroc'])} "
            f"| {fmt(m['average_precision'])} |"
        )
    lines += ["", "### 95% intervals for the honest families", "",
              "| family | Brier | ECE10 | AUROC | AvgPrec |",
              "|---|---|---|---|---|"]
    for name in ("calibration_cross_fitted", "validation"):
        m = fam[name]
        lines.append(
            f"| {name} | {ci(m, 'brier')} | {ci(m, 'ece10')} "
            f"| {ci(m, 'auroc')} | {ci(m, 'average_precision')} |"
        )
    lines += ["", "## Raw OCR confidence baseline and paired differences", "",
              "| rows | Brier | ECE10 | AUROC | AvgPrec |",
              "|---|---|---|---|---|"]
    for name, m in d["baselines"].items():
        lines.append(
            f"| {name} | {fmt(m['brier'])} | {fmt(m['ece10'])} "
            f"| {fmt(m['auroc'])} | {fmt(m['average_precision'])} |"
        )
    lines += ["", "Paired document-level differences (model minus OCR confidence):", "",
              "| split | metric | difference | 95% CI |",
              "|---|---|---|---|"]
    for split, comp in d["comparison_vs_ocr_confidence"].items():
        for metric, entry in comp.items():
            lines.append(
                f"| {split} | {metric} | {entry['point']:+.4f} "
                f"| [{entry['ci_low']:+.4f}, {entry['ci_high']:+.4f}] |"
            )
    lines += ["", "## Per field", "",
              "| field | crossfit rows | crossfit Brier | crossfit ECE | crossfit AUROC "
              "| validation rows | validation Brier | validation ECE | validation AUROC |",
              "|---|---|---|---|---|---|---|---|---|"]
    cf = d["per_field"]["calibration_cross_fitted"]
    vf = d["per_field"]["validation"]
    for name in sorted(set(cf) | set(vf)):
        c = cf.get(name, {})
        v = vf.get(name, {})
        lines.append(
            f"| {name} | {c.get('n_rows', 'n/a')} | {fmt(c.get('brier'))} "
            f"| {fmt(c.get('ece10'))} | {fmt(c.get('auroc'))} "
            f"| {v.get('n_rows', 'n/a')} | {fmt(v.get('brier'))} "
            f"| {fmt(v.get('ece10'))} | {fmt(v.get('auroc'))} |"
        )
    dist = d["feature_distributions_calibration_vs_validation"]
    largest = sorted(
        dist.items(), key=lambda kv: abs(kv[1]["standardized_mean_difference"]),
        reverse=True,
    )[:6]
    lines += [
        "",
        "## Calibration vs validation feature distributions (largest shifts)",
        "",
        "| feature | calibration mean (sd) | validation mean (sd) | standardized difference |",
        "|---|---|---|---|",
    ]
    for name, row in largest:
        lines.append(
            f"| {name} | {row['calibration_mean']:.3f} ({row['calibration_std']:.3f}) "
            f"| {row['validation_mean']:.3f} ({row['validation_std']:.3f}) "
            f"| {row['standardized_mean_difference']:+.3f} |"
        )
    lines += ["", "## Feature importance (standardized coefficients, base model)", "",
              "| feature | coefficient | train sd | standardized | direction |",
              "|---|---|---|---|---|"]
    for row in d["feature_importance"][:10]:
        lines.append(
            f"| {row['feature']} | {row['coefficient']:+.3f} | {row['train_std']:.3f} "
            f"| {row['standardized_coefficient']:+.4f} | {row['direction']} |"
        )
    lines += [
        "",
        "Every feature is built from serving-time information (OCR confidence,",
        "validation status, issue codes, value length, field identity). No",
        "ground-truth outcome or label-derived value enters the feature builder;",
        "`tests/unit/test_calibration.py` exercises that builder.",
        "",
        "## Overfitting and sample size",
        "",
        "| diagnostic | value |",
        "|---|---|",
        f"| train AUROC | {fmt(d['overfitting']['train_in_sample_auroc'])} |",
        "| calibration cross-fitted AUROC | "
        f"{fmt(d['overfitting']['calibration_cross_fitted_auroc'])} |",
        f"| validation AUROC | {fmt(d['overfitting']['validation_auroc'])} |",
        "| train → crossfit AUROC gap | "
        f"{d['overfitting']['train_to_calibration_auroc_gap']:+.4f} |",
        "| in-sample minus crossfit calibration Brier | "
        f"{d['overfitting']['brier_in_sample_vs_crossfit_calibration']:+.4f} |",
        "| in-sample minus crossfit calibration ECE | "
        f"{d['overfitting']['ece_in_sample_vs_crossfit_calibration']:+.4f} |",
        "",
        f"Calibration has {d['sample_sizes']['calibration_rows']} produced values from "
        f"{d['sample_sizes']['calibration_documents']} documents "
        f"(positive rate {d['sample_sizes']['calibration_positive_rate']:.3f}). "
        f"Validation has {d['sample_sizes']['validation_rows']} values from "
        f"{d['sample_sizes']['validation_documents']} documents. Intervals are wide;",
        "per-field comparisons rest on small counts and should not be over-read.",
        "",
        "## Files",
        "",
        "- `model.json` — deployment model (base coefficients + calibration temperature)",
        "- `metrics.json` — every number in this report, with provenance",
        "- `predictions.jsonl` — cross-fitted calibration rows and validation rows",
        "- `fold_assignment.json` — document-to-fold assignment and fold temperatures",
    ]
    args.out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"report written: {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

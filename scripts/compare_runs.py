"""Compare two experiment runs on the same split, from their artifacts only.

Both runs must contain the same document set (a paired comparison). The tool
reports document exact match with a paired document-level bootstrap interval
and an exact McNemar test, per-field precision/recall/F1/coverage for both
runs, measured latency, and environment. Every number is read from the six
artifact files; nothing is typed by hand.

Usage:
    python scripts/compare_runs.py \
        --run-a experiments/runs/rule_run --label-a rule_based \
        --run-b experiments/runs/cand_run --label-b candidate \
        --out-dir reports/comparison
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

from app.evaluation.report import load_experiment  # noqa: E402
from app.evaluation.statistics import (  # noqa: E402
    DEFAULT_BOOTSTRAP_RESAMPLES,
    DEFAULT_BOOTSTRAP_SEED,
    compare_runs,
)

FIELDS = ("supplier_name", "supplier_address", "document_date", "total")


def _field_rows(exp: dict[str, Any]) -> dict[str, dict[str, Any]]:
    return exp["summary.json"].get("fields", {})


def _num(value: Any) -> str:
    if value is None:
        return "unavailable"
    if isinstance(value, float):
        return f"{value:.4f}"
    return str(value)


def build_comparison(
    run_a: Path,
    run_b: Path,
    *,
    label_a: str,
    label_b: str,
    n_resamples: int,
    seed: int,
) -> dict[str, Any]:
    exp_a = load_experiment(run_a)
    exp_b = load_experiment(run_b)
    cfg_a = exp_a["run_config.json"]
    cfg_b = exp_b["run_config.json"]
    if cfg_a.get("split") != cfg_b.get("split"):
        raise ValueError(
            f"runs use different splits: {cfg_a.get('split')} vs {cfg_b.get('split')}"
        )
    if cfg_a.get("manifest_assignment_hash") != cfg_b.get("manifest_assignment_hash"):
        raise ValueError("runs use different split manifests (assignment hash differs)")

    paired = compare_runs(
        exp_a["predictions.jsonl"],
        exp_b["predictions.jsonl"],
        label_a=label_a,
        label_b=label_b,
        n_resamples=n_resamples,
        seed=seed,
    )

    fields: dict[str, Any] = {}
    fa = _field_rows(exp_a)
    fb = _field_rows(exp_b)
    for name in FIELDS:
        a = fa.get(name, {})
        b = fb.get(name, {})
        entry: dict[str, Any] = {
            "a": {k: a.get(k) for k in
                  ("n_scored", "accuracy", "precision", "recall", "f1", "coverage",
                   "precision_denominator", "recall_denominator")},
            "b": {k: b.get(k) for k in
                  ("n_scored", "accuracy", "precision", "recall", "f1", "coverage",
                   "precision_denominator", "recall_denominator")},
            "delta_accuracy": (
                None if a.get("accuracy") is None or b.get("accuracy") is None
                else round(a["accuracy"] - b["accuracy"], 6)
            ),
            "delta_f1": (
                None if a.get("f1") is None or b.get("f1") is None
                else round(a["f1"] - b["f1"], 6)
            ),
        }
        fields[name] = entry

    docs_a = exp_a["summary.json"].get("documents", {})
    docs_b = exp_b["summary.json"].get("documents", {})
    lat_a = exp_a["summary.json"].get("latency_ms", {})
    lat_b = exp_b["summary.json"].get("latency_ms", {})

    return {
        "schema_version": "docket-comparison/1.0",
        "runs": {
            label_a: {
                "experiment_id": cfg_a.get("experiment_id"),
                "run_dir": str(run_a),
                "git_commit": (cfg_a.get("git") or {}).get("commit"),
                "extractor": (cfg_a.get("backend") or {}).get("extractor") or {},
                "ocr": (cfg_a.get("backend") or {}).get("ocr_engine") or {},
                "documents": docs_a,
                "latency_ms": lat_a,
                "environment": exp_a["environment.json"],
            },
            label_b: {
                "experiment_id": cfg_b.get("experiment_id"),
                "run_dir": str(run_b),
                "git_commit": (cfg_b.get("git") or {}).get("commit"),
                "extractor": (cfg_b.get("backend") or {}).get("extractor") or {},
                "ocr": (cfg_b.get("backend") or {}).get("ocr_engine") or {},
                "documents": docs_b,
                "latency_ms": lat_b,
                "environment": exp_b["environment.json"],
            },
        },
        "split": cfg_a.get("split"),
        "manifest_assignment_hash": cfg_a.get("manifest_assignment_hash"),
        "paired_documents": paired,
        "fields": fields,
        "bootstrap": {"n_resamples": n_resamples, "seed": seed, "unit": "document"},
    }


def render_markdown(data: dict[str, Any], label_a: str, label_b: str) -> str:
    runs = data["runs"]
    a = runs[label_a]
    b = runs[label_b]
    paired = data["paired_documents"]
    lines: list[str] = []
    lines.append(f"# Run comparison: {label_a} vs {label_b}")
    lines.append("")
    lines.append(
        "Generated by `scripts/compare_runs.py` from both runs' six artifact "
        "files. Paired comparison on the same document set."
    )
    lines.append("")
    lines.append("## Runs")
    lines.append("")
    lines.append("| Item | " + label_a + " | " + label_b + " |")
    lines.append("|---|---|---|")
    lines.append(f"| Experiment | {a['experiment_id']} | {b['experiment_id']} |")
    lines.append(
        f"| Extractor | {a['extractor'].get('name')} v{a['extractor'].get('version')} "
        f"| {b['extractor'].get('name')} v{b['extractor'].get('version')} |"
    )
    lines.append(
        f"| OCR | {a['ocr'].get('engine')} {a['ocr'].get('engine_version')} "
        f"| {b['ocr'].get('engine')} {b['ocr'].get('engine_version')} |"
    )
    lines.append(f"| Git commit | {a['git_commit']} | {b['git_commit']} |")
    lines.append(f"| Split | {data['split']} | {data['split']} |")
    lines.append(f"| Manifest hash | {data['manifest_assignment_hash']} | same |")
    lines.append("")
    lines.append("## Document exact match")
    lines.append("")
    if not paired.get("available"):
        lines.append(f"Not available: {paired.get('reason')}")
    else:
        diff = paired["difference_a_minus_b"]
        tests = paired.get("tests", {})
        lines.append(
            "| Item | Value |\n|---|---|\n"
            f"| Paired documents | {paired['n_paired_documents']} |\n"
            f"| Exact match {label_a} | {_num(paired['exact_match_rate']['a'])} |\n"
            f"| Exact match {label_b} | {_num(paired['exact_match_rate']['b'])} |\n"
            f"| Difference ({label_a} - {label_b}) | {_num(diff.get('point'))} |\n"
            f"| 95% CI | [{_num(diff.get('ci_low'))}, {_num(diff.get('ci_high'))}] |\n"
            f"| Paired bootstrap p | {_num((tests.get('bootstrap') or {}).get('p_value'))} |\n"
            f"| McNemar exact p | {_num((tests.get('mcnemar_exact') or {}).get('p_value'))} |\n"
            f"| Discordant a-only / b-only | "
            f"{(tests.get('mcnemar_exact') or {}).get('a_only')} / "
            f"{(tests.get('mcnemar_exact') or {}).get('b_only')} |"
        )
    lines.append("")
    lines.append("## Field metrics")
    lines.append("")
    header = (
        f"| Field | n | {label_a} acc | P | R | F1 | cov "
        f"| {label_b} acc | P | R | F1 | cov |"
    )
    lines.append(header)
    lines.append("|" + "|".join(["---"] * 12) + "|")
    for name, entry in data["fields"].items():
        a_f = entry["a"]
        b_f = entry["b"]
        lines.append(
            f"| {name} | {a_f['n_scored']} | {_num(a_f['accuracy'])} | "
            f"{_num(a_f['precision'])} | {_num(a_f['recall'])} | {_num(a_f['f1'])} | "
            f"{_num(a_f['coverage'])} | {_num(b_f['accuracy'])} | "
            f"{_num(b_f['precision'])} | {_num(b_f['recall'])} | {_num(b_f['f1'])} | "
            f"{_num(b_f['coverage'])} |"
        )
    lines.append("")
    lines.append("## Latency (measured)")
    lines.append("")
    lines.append("| Stage | " + label_a + " mean ms | p95 ms | " + label_b + " mean ms | p95 ms |")
    lines.append("|---|---|---|---|---|")
    for stage in ("ingest", "ocr", "extract", "validate"):
        a_s = a["latency_ms"].get(stage) or {}
        b_s = b["latency_ms"].get(stage) or {}
        lines.append(
            f"| {stage} | {_num(a_s.get('mean_ms'))} | {_num(a_s.get('p95_ms'))} "
            f"| {_num(b_s.get('mean_ms'))} | {_num(b_s.get('p95_ms'))} |"
        )
    lines.append("")
    lines.append("## Environment")
    lines.append("")
    env = a["environment"]
    lines.append(
        "| Item | Value |\n|---|---|\n"
        f"| Python | {env.get('python', {}).get('version')} |\n"
        f"| OS | {env.get('os', {}).get('platform')} |\n"
        f"| CPU count | {env.get('hardware', {}).get('cpu_count')} |\n"
        f"| RAM (GB) | {_num(env.get('hardware', {}).get('ram_gb'))} |\n"
        f"| Device | {env.get('device')} |"
    )
    lines.append("")
    lines.append("## Reading this comparison")
    lines.append("")
    lines.append(
        "A paired bootstrap interval that contains zero, or a McNemar p-value "
        "above the chosen alpha, is not evidence of a real difference. These "
        "are validation-split results; the test split stays sealed."
    )
    lines.append("")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--run-a", type=Path, required=True)
    ap.add_argument("--run-b", type=Path, required=True)
    ap.add_argument("--label-a", default="a")
    ap.add_argument("--label-b", default="b")
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--n-resamples", type=int, default=DEFAULT_BOOTSTRAP_RESAMPLES)
    ap.add_argument("--seed", type=int, default=DEFAULT_BOOTSTRAP_SEED)
    args = ap.parse_args(argv)

    try:
        data = build_comparison(
            args.run_a,
            args.run_b,
            label_a=args.label_a,
            label_b=args.label_b,
            n_resamples=args.n_resamples,
            seed=args.seed,
        )
    except (ValueError, OSError) as e:
        print(f"ERROR: {e}", file=sys.stderr)
        return 2

    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / "comparison.json").write_text(
        json.dumps(data, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    (args.out_dir / "COMPARISON.md").write_text(
        render_markdown(data, args.label_a, args.label_b), encoding="utf-8"
    )
    paired = data["paired_documents"]
    if paired.get("available"):
        diff = paired["difference_a_minus_b"]
        print(
            f"paired docs={paired['n_paired_documents']} "
            f"EM {args.label_a}={paired['exact_match_rate']['a']:.4f} "
            f"{args.label_b}={paired['exact_match_rate']['b']:.4f} "
            f"diff={diff['point']:.4f} "
            f"CI=[{diff['ci_low']:.4f}, {diff['ci_high']:.4f}] "
            f"p_boot={paired['tests']['bootstrap']['p_value']}"
        )
    print(f"outputs: {args.out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

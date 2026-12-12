"""Paired, field-level comparison of two extraction runs on one split.

Verifies that both runs used the same split, manifest, candidate-id hash, and
document set before computing anything. Then compares per-field
exact-match accuracy, precision, recall, F1, and coverage with a
document-level clustered bootstrap (whole documents resampled, so fields of
one document never split across resamples) plus an exact McNemar test for
field-level accuracy.

Usage:
    python scripts/compare_fields.py \
        --run-a experiments/runs/sroie_val_rule_based_tess540 \
        --label-a rule_based \
        --run-b experiments/runs/sroie_val_candidate_tess540 \
        --label-b candidate \
        --out-dir reports/field_comparison_v1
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

from app.evaluation.artifacts import git_info  # noqa: E402
from app.evaluation.field_comparison import (  # noqa: E402
    FIELDS,
    METRICS,
    compare_runs_field_level,
)


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_run(run_dir: Path) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    config = json.loads((run_dir / "run_config.json").read_text(encoding="utf-8"))
    records = [
        json.loads(line)
        for line in (run_dir / "predictions.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    return config, records


def assert_same_split(a: dict[str, Any], b: dict[str, Any]) -> None:
    keys = (
        "split",
        "manifest_assignment_hash",
        "manifest_candidate_ids_hash",
        "dataset_root",
        "evaluation",
    )
    for key in keys:
        if a.get(key) != b.get(key):
            raise SystemExit(f"runs differ on {key}: {a.get(key)!r} != {b.get(key)!r}")
    if a.get("split_is_test"):
        raise SystemExit("refusing to compare on the sealed test split")


def fmt(value: float | None) -> str:
    return "n/a" if value is None else f"{value:.4f}"


def render_markdown(result: dict[str, Any], meta: dict[str, Any]) -> str:
    a, b = meta["label_a"], meta["label_b"]
    lines = [
        "# Field-level paired comparison",
        "",
        f"- runs: `{a}` vs `{b}`",
        f"- split: `{meta['split']}` ({result['n_documents']} documents, identical id set)",
        f"- manifest assignment hash: `{meta['manifest_assignment_hash']}`",
        f"- unit of resampling: document; resamples: {result['resamples']}, seed: {result['seed']}",
        f"- code commit: `{meta['git']['commit']}` (dirty: {meta['git']['dirty']})",
        "",
        "Differences are `a - b`. 95% intervals are percentile bootstraps over whole",
        "documents. The exact McNemar test applies to field-level accuracy only;",
        "for precision, recall, F1 and coverage the bootstrap p-value is the only",
        "available test because those metrics are not per-document binary outcomes.",
        "",
    ]
    for field in FIELDS:
        block = result["fields"][field]
        lines += [
            f"## {field}",
            "",
            f"| metric | {a} | {b} | diff | 95% CI | p | n resamples |",
            "|---|---|---|---|---|---|---|",
        ]
        for metric in METRICS:
            m = block["metrics"][metric]
            ci = (
                "n/a"
                if m["ci_low"] is None
                else f"[{m['ci_low']:.4f}, {m['ci_high']:.4f}]"
            )
            p = "n/a" if m["p_bootstrap_two_sided"] is None else f"{m['p_bootstrap_two_sided']:.4f}"
            lines.append(
                f"| {metric} | {fmt(m['a'])} | {fmt(m['b'])} | {fmt(m['difference'])} "
                f"| {ci} | {p} | {m['n_usable_resamples']} |"
            )
        mc = block["mcnemar_accuracy"]
        lines += [
            "",
            f"McNemar (accuracy): b={mc['b']}, c={mc['c']}, "
            f"p={fmt(mc['p_two_sided'])}"
            + (f" — {mc['note']}" if mc["note"] else ""),
            "",
        ]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--run-a", type=Path, required=True)
    ap.add_argument("--label-a", default="run_a")
    ap.add_argument("--run-b", type=Path, required=True)
    ap.add_argument("--label-b", default="run_b")
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--resamples", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=20261212)
    args = ap.parse_args(argv)

    config_a, records_a = load_run(args.run_a)
    config_b, records_b = load_run(args.run_b)
    assert_same_split(config_a, config_b)

    ids_a = {r["document_id"] for r in records_a}
    ids_b = {r["document_id"] for r in records_b}
    if ids_a != ids_b:
        raise SystemExit("document id sets differ between runs")
    if len(ids_a) != len(records_a) or len(records_a) != len(records_b):
        raise SystemExit("duplicate or missing documents in one run")
    # stable pairing order: sort by document id
    records_a.sort(key=lambda r: r["document_id"])
    records_b.sort(key=lambda r: r["document_id"])

    result = compare_runs_field_level(
        records_a, records_b, resamples=args.resamples, seed=args.seed
    )
    meta = {
        "created_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "label_a": args.label_a,
        "label_b": args.label_b,
        "split": config_a["split"],
        "manifest_assignment_hash": config_a["manifest_assignment_hash"],
        "n_documents": len(records_a),
        "git": git_info(),
        "run_a": {
            "dir": str(args.run_a),
            "extractor": config_a["backend"]["extractor"],
            "git_commit": config_a["git"]["commit"],
            "predictions_sha256": sha256(args.run_a / "predictions.jsonl"),
        },
        "run_b": {
            "dir": str(args.run_b),
            "extractor": config_b["backend"]["extractor"],
            "git_commit": config_b["git"]["commit"],
            "predictions_sha256": sha256(args.run_b / "predictions.jsonl"),
        },
    }
    payload = {"meta": meta, "comparison": result}
    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / "field_comparison.json").write_text(
        json.dumps(payload, indent=2) + "\n", encoding="utf-8"
    )
    (args.out_dir / "FIELD_COMPARISON.md").write_text(
        render_markdown(result, meta), encoding="utf-8"
    )

    print(
        f"split={meta['split']} documents={meta['n_documents']} "
        f"resamples={args.resamples} seed={args.seed}"
    )
    for field in FIELDS:
        entries = result["fields"][field]["metrics"]
        acc = entries["accuracy"]
        mc = result["fields"][field]["mcnemar_accuracy"]
        print(
            f"  {field:<18} acc {fmt(acc['a'])} vs {fmt(acc['b'])} "
            f"diff {fmt(acc['difference'])} [{fmt(acc['ci_low'])}, {fmt(acc['ci_high'])}] "
            f"mcnemar p={fmt(mc['p_two_sided'])} (b={mc['b']}, c={mc['c']})"
        )
    print(f"outputs: {args.out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

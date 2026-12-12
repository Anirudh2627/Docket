"""Render PARTIAL_AUTOMATION.md from the persisted automation metrics JSON."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def fmt(value: float | None) -> str:
    return "n/a" if value is None else f"{value:.3f}"


def ci(entry: dict | None) -> str:
    if not entry:
        return "n/a"
    return f"[{entry['ci_low']:.3f}, {entry['ci_high']:.3f}]"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--metrics", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args(argv)

    data = json.loads(args.metrics.read_text(encoding="utf-8"))
    run = data["run"]
    frozen = data["policies"]["frozen"]
    m, b = frozen["metrics"], frozen["bootstrap"]
    lines = [
        "# Field-level partial automation (validation)",
        "",
        f"- split: `{run['split']}` ({run['n_documents']} documents); {run['test_split']}",
        f"- model: `{run['model']}` sha256 `{run['model_sha256'][:16]}…`",
        f"- policy: `{run['policy']}` sha256 `{run['policy_sha256'][:16]}…`",
        f"- policy selected on `{run['policy_selected_on']}` via `{run['policy_method']}`",
        f"- business config: `{run['business_config']}` sha256 "
        f"`{run['business_config_sha256'][:16]}…`",
        f"- mandatory fields: {', '.join(run['mandatory_fields'])}; "
        f"document gates: {', '.join(run['document_approval_gates'])}",
        f"- bootstrap: {run['resamples']} document-level resamples, seed {run['seed']}",
        f"- code commit: `{run['git']['commit']}` (dirty: {run['git']['dirty']})",
        "",
        "A field can be accepted without accepting the whole document. Document",
        "approval requires only the business-configured mandatory fields. Routing",
        "changes which values are accepted, not the extractor's accuracy.",
        "",
        "## Aggregate (validation)",
        "",
        "| metric | value | 95% CI | counts |",
        "|---|---|---|---|",
        f"| accepted-field precision | {fmt(m['fields']['accepted_precision'])} "
        f"| {ci(b.get('fields.accepted_precision'))} "
        f"| {m['fields']['accepted_correct']} correct / "
        f"{m['fields']['accepted_scored']} scored accepted |",
        f"| coverage over produced values | {fmt(m['fields']['coverage_produced'])} "
        f"| {ci(b.get('fields.coverage_produced'))} "
        f"| {m['fields']['accepted']} / {m['fields']['produced']} produced |",
        f"| coverage over expected fields | {fmt(m['fields']['coverage_expected'])} "
        f"| {ci(b.get('fields.coverage_expected'))} "
        f"| {m['fields']['accepted']} / {m['fields']['expected']} GT-present |",
        f"| human-review rate (fields) | {fmt(m['fields']['review_rate'])} "
        f"| {ci(b.get('fields.review_rate'))} | {m['fields']['reviewed']} reviewed |",
        f"| rejection rate (fields) | {fmt(m['fields']['rejection_rate'])} "
        f"| {ci(b.get('fields.rejection_rate'))} | {m['fields']['rejected']} invalid |",
        f"| missing-field rate | {fmt(m['fields']['missing_field_rate'])} "
        f"| {ci(b.get('fields.missing_field_rate'))} | {m['fields']['missing']} missing |",
        f"| document completion | {fmt(m['documents']['completion_rate'])} "
        f"| {ci(b.get('documents.completion_rate'))} "
        f"| {m['documents']['completed_documents']} / {run['n_documents']} |",
        f"| mandatory-field satisfaction | {fmt(m['documents']['mandatory_satisfaction'])} "
        f"| {ci(b.get('documents.mandatory_satisfaction'))} "
        f"| {m['documents']['satisfied_documents']} / {run['n_documents']} |",
        f"| document auto-approval | {fmt(m['documents']['auto_approve'])} "
        f"| {ci(b.get('documents.auto_approve'))} "
        f"| {m['documents']['decision_counts']['auto_approve']} documents |",
        f"| document human review | {fmt(m['documents']['human_review'])} "
        f"| {ci(b.get('documents.human_review'))} "
        f"| {m['documents']['decision_counts']['human_review']} documents |",
        "",
        "## 95% accepted-field precision target",
        "",
        f"Demonstrated: **{'yes' if data['target_check']['demonstrated'] else 'no'}**.",
        "",
    ]
    for reason in data["target_check"]["reasons"]:
        lines.append(f"- {reason}")
    lines += ["", "## Per field", "",
              "| field | precision | 95% CI | accepted | produced | expected "
              "| coverage/produced | review | rejected | missing |",
              "|---|---|---|---|---|---|---|---|---|---|"]
    for name, stats in m["per_field"].items():
        lines.append(
            f"| {name} | {fmt(stats['accepted_precision'])} "
            f"| {ci(b.get(f'per_field.{name}.accepted_precision'))} "
            f"| {stats['accepted']} | {stats['produced']} | {stats['expected']} "
            f"| {fmt(stats['coverage_produced'])} | {stats['reviewed']} "
            f"| {stats['rejected']} | {stats['missing']} |"
        )
    lines += ["", "Per-field 95% target checks:", ""]
    for name, check in data["per_field_target_check"].items():
        state = "demonstrated" if check["demonstrated"] else "not demonstrated"
        lines.append(
            f"- `{name}`: {state} (point {fmt(check['point_precision'])}, "
            f"CI low {fmt(check['ci_low'])}, n={check['n_accepted_scored']})"
        )
    lines += ["", "## Comparison with baselines", "",
              "| policy | accepted precision | field coverage/produced | doc auto |",
              "|---|---|---|---|"]
    for name, entry in data["policies"].items():
        em = entry["metrics"]
        lines.append(
            f"| {name} | {fmt(em['fields']['accepted_precision'])} "
            f"| {fmt(em['fields']['coverage_produced'])} "
            f"| {fmt(em['documents']['auto_approve'])} |"
        )
    lines += ["", "## Risk-coverage curve (validation, uniform threshold)", "",
              "| threshold | precision | coverage/produced | coverage/expected "
              "| accepted | doc auto | mandatory satisfied |",
              "|---|---|---|---|---|---|---|"]
    for row in data["risk_coverage"]:
        lines.append(
            f"| {row['threshold']:.2f} | {fmt(row['accepted_precision'])} "
            f"| {fmt(row['coverage_produced'])} | {fmt(row['coverage_expected'])} "
            f"| {row['accepted_fields']} | {fmt(row['doc_auto_approve'])} "
            f"| {fmt(row['mandatory_satisfaction'])} |"
        )
    args.out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"report written: {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

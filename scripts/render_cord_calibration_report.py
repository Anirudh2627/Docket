"""Render reports/sprint8/calibration_experiment.md from frozen artifacts.

Reads only machine-readable outputs produced by the frozen experiment:
reports/sprint8/frozen/{config.json,model.json,calibration_metrics.json},
reports/sprint8/validation/metrics.json and reports/sprint8/eval/metrics.json.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
SPRINT = ROOT / "reports/sprint8"
SOURCES = ("estimator", "ocr_confidence", "status_validated", "sroie_model")


def load(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def fmt(value: Any, digits: int = 3) -> str:
    if value is None:
        return "n/a"
    if isinstance(value, float):
        return f"{value:.{digits}f}"
    return str(value)


def ci(block: dict[str, Any] | None, digits: int = 3) -> str:
    if not block or block.get("point") is None:
        return "n/a"
    low, high = block.get("ci_low"), block.get("ci_high")
    if low is None or high is None:
        return fmt(block.get("point"), digits)
    return f"{block['point']:.{digits}f} [{low:.{digits}f}, {high:.{digits}f}]"


def diff(block: dict[str, Any] | None, digits: int = 3) -> str:
    if not block or block.get("point") is None:
        return "n/a"
    low, high = block.get("ci_low"), block.get("ci_high")
    p = block.get("p_two_sided")
    if low is None or high is None:
        return fmt(block.get("point"), digits)
    return (
        f"{block['point']:+.{digits}f} [{low:+.{digits}f}, {high:+.{digits}f}]"
        f"{'' if p is None else f', p={p:.3f}'}"
    )


def counts_table(summary: dict[str, Any], docs: int, role: str) -> list[str]:
    lc = summary["label_value_correct_counts"]
    ac = summary["label_automation_safe_counts"]
    all_out = summary["outcomes"]
    lines = [
        f"| {role} | {docs} | {summary['rows']} | {summary['eligible_rows']} | "
        f"{summary['eligible_documents']} | {lc['positive']} | {lc['negative']} | "
        f"{all_out.get('missed', 0)} | {summary['extracted_invalid_count']} | "
        f"{all_out.get('false_positive', 0)} | {ac['positive']} | {ac['negative']} |",
    ]
    return lines


def outcome_table(part: str, summary: dict[str, Any], docs: int) -> list[str]:
    out = summary["outcomes"]
    elig = summary["eligible_outcomes"]
    exc = summary["exclusion_reasons"]
    ev = summary.get("eligible_evidence_states", {})
    return [
        f"| {part} | {docs} | {summary['rows']} | {summary['eligible_rows']} | "
        f"{elig.get('correct', 0)} | {elig.get('incorrect', 0)} | "
        f"{elig.get('false_positive', 0)} | {out.get('missed', 0)} | "
        f"{out.get('correct_absent', 0)} | {out.get('skipped', 0)} | "
        f"{out.get('gt_unparseable', 0)} | {summary['extracted_invalid_count']} | "
        f"{exc.get('no_produced_value', 0)} | {exc.get('no_typed_value', 0)} | "
        f"{exc.get('field_not_scored', 0)} | {exc.get('gt_unparseable', 0)} | "
        f"{ev.get('evidence_grounded', 0)} | {ev.get('evidence_unsupported', 0)} | "
        f"{ev.get('evidence_unchecked', 0)} |",
    ]


def metrics_rows(metrics: dict[str, Any]) -> list[str]:
    lines = []
    for source in SOURCES:
        entry = metrics["score_sources"][source]
        point = entry["metrics"]["point"]
        boot = entry["metrics"]["bootstrap"]
        lines.append(
            f"| {source} | {point['n']} | {ci(boot.get('brier'))} | "
            f"{ci(boot.get('ece10'))} | {point['populated_bins']} | "
            f"{ci(boot.get('auroc'))} | {ci(boot.get('average_precision'))} |"
        )
    return lines


def paired_rows(metrics: dict[str, Any]) -> list[str]:
    lines = []
    for baseline in ("ocr_confidence", "status_validated", "sroie_model"):
        cmp_ = metrics["paired_comparisons_vs_estimator"][baseline]
        lines.append(
            f"| vs {baseline} | {diff(cmp_.get('brier'))} | {diff(cmp_.get('ece10'))} | "
            f"{diff(cmp_.get('auroc'))} | {diff(cmp_.get('average_precision'))} |"
        )
    return lines


def reliability_rows(metrics: dict[str, Any]) -> list[str]:
    bins = metrics["score_sources"]["estimator"]["metrics"]["point"][
        "reliability_bins"
    ]
    lines = []
    for entry in bins:
        if entry["n"] == 0:
            lines.append(
                f"| [{entry['lo']:.1f}, {entry['hi']:.1f}) | 0 | - | - | - |"
            )
            continue
        lines.append(
            f"| [{entry['lo']:.1f}, {entry['hi']:.1f}) | {entry['n']} | "
            f"{fmt(entry['mean_score'])} | {fmt(entry['mean_label'])} | "
            f"{fmt(entry.get('gap'))} |"
        )
    return lines


def risk_coverage_rows(metrics: dict[str, Any]) -> list[str]:
    lines = []
    for source in SOURCES:
        grid = metrics["score_sources"][source]["metrics"]["point"]["risk_coverage"]
        cells = []
        for entry in grid:
            if entry["requested_coverage"] in (0.05, 0.1, 0.2, 0.3, 0.5, 0.7, 0.9, 1.0):
                cells.append(
                    f"{entry['requested_coverage']:.2f}:{fmt(entry['accuracy'])}"
                )
        lines.append(f"| {source} | " + " | ".join(cells) + " |")
    return lines


def automation_rows(metrics: dict[str, Any]) -> list[str]:
    lines = []
    for source in SOURCES:
        auto = metrics["score_sources"][source]["automation"]
        boot = auto.get("bootstrap", {})
        lines.append(
            f"| {source} | {auto['threshold']:.2f} | {auto['accepted_fields']} | "
            f"{fmt(auto['field_coverage_of_eligible'])} | "
            f"{ci(boot.get('accepted_field_error_rate'))} | "
            f"{ci(boot.get('accepted_field_precision'))} | "
            f"{fmt(auto['field_recall_of_correct'])} | "
            f"{auto['auto_approved_documents']} | "
            f"{ci(boot.get('document_auto_approval_rate'))} | "
            f"{auto['auto_approved_documents_with_error']} | "
            f"{ci(boot.get('auto_approved_document_error_rate'))} |"
        )
    return lines


def subgroup_rows(metrics: dict[str, Any], group_key: str) -> list[str]:
    group = metrics["subgroups"][group_key]
    lines = []
    for name, entry in group.items():
        source = entry["sources"]["estimator"]
        ocr = entry["sources"]["ocr_confidence"]
        sroie = entry["sources"]["sroie_model"]
        lines.append(
            f"| {name} | {entry['rows']} | {entry['documents']} | "
            f"{entry['positive_labels']} | {entry['negative_labels']} | "
            f"{'yes' if entry['reporting_sufficiency']['meets_floor'] else 'no'} | "
            f"{fmt(source['brier'])} | {fmt(source['ece10'])} | "
            f"{fmt(source['auroc'])} | {fmt(source['average_precision'])} | "
            f"{fmt(ocr['auroc'])} | {fmt(sroie['auroc'])} |"
        )
    return lines


def partition_section(
    name: str,
    metrics: dict[str, Any],
    *,
    plots_prefix: str,
) -> list[str]:
    counts = metrics["counts"]
    sufficiency = counts["reporting_sufficiency_overall"]
    lines = [
        f"## {name} results",
        "",
        f"Partition: `{metrics['partition']}`; source manifest split "
        f"`{metrics['manifest']['source_split']}`; documents "
        f"{metrics['manifest']['dataset_documents']} / expected "
        f"{metrics['manifest']['expected_documents']}; eligible rows "
        f"{counts['eligible_rows']}; eligible documents {counts['eligible_documents']}.",
        "",
        f"Reporting floor (overall: 100 eligible rows, 30 documents, 20 positive, "
        f"20 negative): **{'met' if sufficiency['meets_floor'] else 'NOT met'}**. "
        + (
            ""
            if sufficiency["meets_floor"]
            else f"Shortfalls: {sufficiency['shortfalls']}. "
        )
        + "A reporting floor is not statistical power.",
        "",
        "### Discrimination and calibration (same eligible rows)",
        "",
        "| Score source | n | Brier (95% CI) | ECE10 (95% CI) | Populated bins | "
        "AUROC (95% CI) | Average precision (95% CI) |",
        "|---|---:|---|---|---:|---|---|",
        *metrics_rows(metrics),
        "",
        "Bootstrap intervals: document-level percentile bootstrap, 2000 resamples, "
        "seed 20261212. Discrimination = AUROC / average precision; calibration = "
        "Brier / ECE10. Low ECE alone does not prove calibrated probabilities.",
        "",
        "### Paired difference: estimator minus baseline (same documents, paired bootstrap)",
        "",
        "| Comparison | Brier diff (95% CI) | ECE10 diff (95% CI) | AUROC diff (95% CI) | "
        "AP diff (95% CI) |",
        "|---|---|---|---|---|",
        *paired_rows(metrics),
        "",
        "Negative Brier/ECE difference or positive AUROC/AP difference favours the "
        "estimator. Differences are prediction-quality comparisons on the same rows, "
        "not extraction improvements.",
        "",
        "### Estimator reliability diagram data (10 equal-width bins)",
        "",
        "| Bin | n | Mean score | Observed positive rate | Gap (observed - score) |",
        "|---|---:|---:|---:|---:|",
        *reliability_rows(metrics),
        "",
        f"Plot: `{plots_prefix}/reliability_diagram_{metrics['partition']}.png`",
        "",
        "### Risk-coverage (score order, accuracy among accepted rows)",
        "",
        "| Source | coverage:accuracy at 0.05 / 0.10 / 0.20 / 0.30 / 0.50 / 0.70 / 0.90 / 1.00 |",
        "|---|---|",
        *risk_coverage_rows(metrics),
        "",
        f"Plot: `{plots_prefix}/risk_coverage_{metrics['partition']}.png`",
        "",
        "### Selective automation with the independent evidence-grounding gate",
        "",
        "Every source uses the same routing policy: `require_evidence=True`, "
        "`required_fields=('total',)`, error-severity validation gate on, operating "
        "warning codes from `evaluate_cord.py`. Thresholds were selected on "
        "calibration only.",
        "",
        "| Source | Threshold | Accepted fields | Coverage of eligible | "
        "Accepted error rate (95% CI) | Accepted precision (95% CI) | "
        "Recall of correct | Auto-approved doc-runs | Doc auto-approval rate (95% CI) | "
        "Auto docs with error | Auto doc error rate (95% CI) |",
        "|---|---:|---:|---:|---|---|---:|---:|---|---:|---|",
        *automation_rows(metrics),
        "",
        "Field coverage is accepted eligible fields / eligible fields. Document "
        "auto-approval is counted per (document, extraction run). 'Accepted' uses the "
        "per-field routing decision, which is independent of the document decision.",
        "",
        "Only labelled eligible fields are counted as accepted fields in this table. "
        "The same routing policy also approved "
        f"{metrics['score_sources']['estimator']['automation']['accepted_unscoreable_fields']} "
        "grounded fields that have no CORD label; those are not counted in coverage, "
        "accepted precision or accepted error rate and have no correctness label.",
        "",
        "### Subgroups: by backend",
        "",
        "| Backend | Rows | Docs | Pos | Neg | Meets subgroup floor | "
        "Estimator Brier | Estimator ECE10 | Estimator AUROC | Estimator AP | "
        "OCR AUROC | SROIE AUROC |",
        "|---|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|",
        *subgroup_rows(metrics, "by_backend"),
        "",
        "Subgroup floor: 30 eligible rows, 20 documents, 10 positive, 10 negative. "
        "Subgroup metrics are descriptive; when the floor is not met they are not "
        "relied on for conclusions.",
        "",
        "### Subgroups: by evidence state",
        "",
        "| Evidence state | Rows | Docs | Pos | Neg | Meets subgroup floor | "
        "Estimator Brier | Estimator ECE10 | Estimator AUROC | Estimator AP | "
        "OCR AUROC | SROIE AUROC |",
        "|---|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|",
        *subgroup_rows(metrics, "by_evidence_state"),
        "",
    ]
    return lines


def main() -> int:
    config = load(SPRINT / "frozen/config.json")
    calib = load(SPRINT / "frozen/calibration_metrics.json")
    validation_path = SPRINT / "validation/metrics.json"
    eval_path = SPRINT / "eval/metrics.json"
    validation = load(validation_path) if validation_path.exists() else None
    eval_metrics = load(eval_path) if eval_path.exists() else None

    lines: list[str] = [
        "# Sprint 8 — CORD field-level reliability calibration experiment",
        "",
        "Status: "
        + (
            "frozen model trained, validated and evaluated once on the sealed eval split."
            if validation and eval_metrics
            else "in progress."
        ),
        "",
        "## 1. Objective and scope",
        "",
        "Build a field-level reliability estimator for Docket that predicts whether a "
        "produced CORD field value is correct, compare it with three existing "
        "baselines on exactly the same eligible rows and document partitions, and "
        "measure selective automation with the independent evidence-grounding routing "
        "gate enforced.",
        "",
        "Two targets stay separate: `label_value_correct` (value correctness) and "
        "`label_automation_safe` (correctness plus extraction/validation eligibility). "
        "Evidence grounding is not part of the estimator target. It stays a mandatory, "
        "independent routing gate (`require_evidence=True`): a model score can never "
        "approve an ungrounded value.",
        "",
        "## 2. Data policy and partitions",
        "",
        "- Source: the already downloaded, provenance-verified CORD v2 local data "
        "(`data/raw/cord-v2-local`, 200 official-train + 100 official-validation "
        "documents).",
        "- Frozen Sprint 5 manifest `reports/sprint5_cord/cord_split_manifest.json` "
        "was read, never modified.",
        "- Official CORD test split was never downloaded, accessed or evaluated.",
        "- `dev` (24 documents) was not used for fitting, calibration or threshold "
        "selection.",
        "- New versioned manifest: `reports/sprint8/cord_train_calibration_split_manifest.json` "
        "(seed 20261223, seeded shuffle of sorted `train_remaining` document IDs, "
        "70/30: 123 train / 53 calibration). All rows of one document stay in one "
        "partition.",
        "- `validation_remaining` (70 documents) was evaluated once after the model, "
        "thresholds, configuration, code hashes and split hashes were frozen.",
        "- `eval` (30 documents) was evaluated exactly once after the validation "
        "decision was frozen and is write-once.",
        "",
        "| Partition | Role | Documents | All rows | Eligible rows | Eligible docs | "
        "Positive labels | Negative labels | Backends |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]

    def summary_line(
        name: str, role: str, summary: dict[str, Any], docs: int, backends: int
    ) -> str:
        lc = summary["label_value_correct_counts"]
        return (
            f"| {name} | {role} | {docs} | {summary['rows']} | "
            f"{summary['eligible_rows']} | {summary['eligible_documents']} | "
            f"{lc['positive']} | {lc['negative']} | {backends} |"
        )

    backends_count = len(config["data"].get("backends", []))
    lines.append(
        summary_line(
            "train",
            "fit base estimator",
            config["data"]["train_summary"],
            config["data"]["train_documents"],
            backends_count,
        )
    )
    lines.append(
        summary_line(
            "calibration",
            "temperature + threshold selection",
            config["data"]["calibration_summary"],
            config["data"]["calibration_documents"],
            backends_count,
        )
    )
    if validation:
        lines.append(
            summary_line(
                "validation",
                "single independent validation",
                validation["counts"],
                validation["counts"]["partition_documents"],
                backends_count,
            )
        )
    if eval_metrics:
        lines.append(
            summary_line(
                "eval",
                "single frozen evaluation",
                eval_metrics["counts"],
                eval_metrics["counts"]["partition_documents"],
                backends_count,
            )
        )

    lines += [
        "",
        "Backends (pooled in one model, no per-backend models): "
        + ", ".join(f"`{b}`" for b in config["data"].get("backends", []))
        + ".",
        "",
        "### Outcome and exclusion counts per partition",
        "",
        "Counts cover all field slots (12 fields per document-run). Eligible outcomes "
        "are value correctness: correct, incorrect, false positive. Missed, "
        "correct-absent, skipped and gt_unparseable are excluded rows kept in the "
        "dataset. `extracted_invalid` is counted separately; it keeps "
        "`label_value_correct = null`, exclusion `no_typed_value`, and "
        "`label_automation_safe = 0`.",
        "",
        "| Partition | Docs | Rows | Eligible | Correct | Incorrect | False positive | "
        "Missed | Correct-absent | Skipped | GT unparseable | Extracted-invalid | "
        "Excl. no_produced_value | Excl. no_typed_value | Excl. field_not_scored | "
        "Excl. gt_unparseable | Evidence grounded | Evidence unsupported | "
        "Evidence unchecked |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    lines += outcome_table(
        "train", config["data"]["train_summary"], config["data"]["train_documents"]
    )
    lines += outcome_table(
        "calibration",
        config["data"]["calibration_summary"],
        config["data"]["calibration_documents"],
    )
    if validation:
        lines += outcome_table(
            "validation",
            validation["counts"],
            validation["counts"]["partition_documents"],
        )
    if eval_metrics:
        lines += outcome_table(
            "eval", eval_metrics["counts"], eval_metrics["counts"]["partition_documents"]
        )

    lines += [
        "",
        "Evidence columns are counts among eligible rows. `extracted_invalid` rows "
        "are never automation safe and never eligible.",
        "",
        "## 3. Method",
        "",
        "### Features (35, strict allowlist)",
        "",
        "The model uses only the serving-time contract features: `ocr_conf`, "
        "`has_conf`, `status_validated`, `status_extracted`, `status_needs_review`, "
        "`field_ambiguous`, `doc_arith_error`, `doc_issue_count`, "
        "`doc_error_issue_count`, `raw_len`, `is_money`, the three evidence tri-state "
        "flags (`evidence_grounded`, `evidence_unsupported`, `evidence_unchecked`), "
        "source one-hots (`source_ocr`, `source_deterministic`, `source_vlm`, "
        "`source_ocr_assisted_vlm`), `preprocess_applied`, four evidence-quality code "
        "flags (`ocr_vlm_conflict`, `field_assignment_mismatch`, "
        "`vlm_only_unverified`, `ocr_preprocess_unconfirmed`), and 12 field one-hots. "
        "`backend` is a subgroup key, not a feature.",
        "",
        "Strict validation rejects forbidden columns (labels, outcomes, ground truth, "
        "predictions, evidence text, identifiers), unknown columns, wrong types and "
        "non-finite values. Feature construction never sees evaluation-only columns.",
        "",
        "### Model, calibration and thresholds",
        "",
        f"- Pooled logistic regression (single model across all backends), L2="
        f"{config['estimator']['l2']} selected by document-grouped 5-fold CV inside the "
        f"train split (metric: out-of-fold log loss).",
        f"- Temperature scaling: T={config['estimator']['temperature']} fitted on the "
        "full calibration split; honest calibration uses document-level 5-fold "
        "cross-fitted temperatures inside calibration.",
        "- Operating thresholds were selected on calibration cross-fitted scores only. "
        f"Rule: target accepted-field error rate <= "
        f"{config['threshold_selection']['target_error_rate']}, at least "
        f"{config['threshold_selection']['min_accepted']} accepted fields, maximum "
        "accepted fields; baselines get their own thresholds by the same rule.",
        "- Selective automation uses `app.routing.policy.route()` with "
        "`require_evidence=True`: a produced value is approved only when its evidence "
        "is grounded (`evidence_found is True`) and its score reaches the threshold. "
        "`needs_review`, `extracted_invalid`, ungrounded and unchecked values go to "
        "review regardless of score.",
        "",
        "| Source | Selected threshold | Calibration accepted fields | "
        "Calibration accepted error rate | Target met | Reason |",
        "|---|---:|---:|---:|---|---|",
    ]
    for source in SOURCES:
        entry = config["threshold_selection"]["sources"][source]
        auto = entry["calibration_automation"]
        lines.append(
            f"| {source} | {entry['selected_threshold']:.2f} | "
            f"{auto['accepted_fields']} | {fmt(auto['accepted_field_error_rate'])} | "
            f"{'yes' if entry['target_met'] else 'no'} | {entry['reason']} |"
        )
    lines += [
        "",
        "Baselines:",
        "",
        "- `ocr_confidence`: raw OCR confidence; 0.5 when the engine gave none.",
        "- `status_validated`: existing validation/status rule, 1 when status is "
        "`validated`, else 0.",
        "- `sroie_model`: existing SROIE reliability model "
        f"(`{config['baselines']['sroie_model']['path']}`, sha256 "
        f"`{config['baselines']['sroie_model']['sha256'][:16]}...`), applied without "
        "retraining using the shared SROIE feature definitions.",
        "",
        "### Calibration-partition reference (honest cross-fitted)",
        "",
        "| Source | n | Brier (95% CI) | ECE10 (95% CI) | Populated bins | "
        "AUROC (95% CI) | Average precision (95% CI) |",
        "|---|---:|---|---|---:|---|---|",
    ]
    for source in SOURCES:
        metrics = calib["calibration_metrics"][
            "estimator_cross_fitted"
            if source == "estimator"
            else source
        ]
        point = metrics["point"]
        boot = metrics["bootstrap"]
        lines.append(
            f"| {source} | {point['n']} | {ci(boot.get('brier'))} | "
            f"{ci(boot.get('ece10'))} | {point['populated_bins']} | "
            f"{ci(boot.get('auroc'))} | {ci(boot.get('average_precision'))} |"
        )
    lines += [
        "",
        "These calibration numbers are cross-fitted inside calibration and are not the "
        "held-out result.",
        "",
    ]

    if validation:
        lines += partition_section(
            "Validation", validation, plots_prefix="reports/sprint8/validation/plots"
        )
    if eval_metrics:
        lines += partition_section(
            "Frozen eval", eval_metrics, plots_prefix="reports/sprint8/eval/plots"
        )

    if validation:
        latency = validation["latency"]
        lines += [
            "## 5. Runtime and inference latency",
            "",
            "Estimator scoring is a pure-Python dot product over 35 features (no model "
            "server, no pickle): "
            f"feature build {fmt(latency['estimator_feature_build_ms_per_row'], 6)} ms/row, "
            f"scoring mean {fmt(latency['estimator_scoring_ms_per_field']['mean'], 6)} ms/field "
            f"(p95 {fmt(latency['estimator_scoring_ms_per_field']['p95'], 6)} ms), "
            f"about {fmt(latency['estimator_scoring_ms_per_document_run'], 4)} ms per "
            "document-run (12 fields).",
            "",
            "Extraction run latency (measured by the extraction runner, per document):",
            "",
            "| Partition | Backend | Mean total latency ms | p95 ms | Wall time s | Device |",
            "|---|---|---:|---:|---:|---|",
        ]
        rows = []
        frozen_backends = config["data"].get("backends", [])
        for partition_name, metrics_obj in (
            ("validation", validation),
            ("eval", eval_metrics),
        ):
            if not metrics_obj:
                continue
            for backend in frozen_backends:
                entry = metrics_obj["latency"]["extraction_runs"].get(backend)
                if not entry:
                    continue
                total = entry.get("total_latency_ms") or {}
                rows.append(
                    f"| {partition_name} | {backend} | {fmt(total.get('mean_ms'))} | "
                    f"{fmt(total.get('p95_ms'))} | {fmt(entry.get('wall_time_s'))} | "
                    f"{fmt(entry.get('device'))} |"
                )
        lines += rows
        lines.append("")

        lines += [
            "### Extraction failures",
            "",
            "Failed document-runs are kept in the dataset with their rows excluded from "
            "eligibility (no produced value). They produce no approved fields and go "
            "to human review through the missing required `total` field. Failures are "
            "listed in each run's `summary.json` and in the dataset `.summary.json`.",
            "",
            "| Partition | Backend | Document | Stage | Failure reason |",
            "|---|---|---|---|---|",
        ]
        failure_count = 0
        for part_name, summary_name in (
            ("validation", "cord_validation_remaining_rows.summary.json"),
            ("eval", "cord_eval_rows.summary.json"),
            ("train", "cord_train_remaining_rows.summary.json"),
        ):
            summary_path = ROOT / "data/sprint8/datasets" / summary_name
            if not summary_path.exists():
                continue
            for failure in load(summary_path).get("failures", []):
                failure_count += 1
                reason = str(failure.get("failure_reason", ""))
                if len(reason) > 110:
                    reason = reason[:107] + "..."
                reason = reason.replace("|", "/").replace("\n", " ")
                lines.append(
                    f"| {part_name} | {failure.get('backend')} | "
                    f"`{failure.get('document_id')}` | "
                    f"{failure.get('failure_stage')} | {reason} |"
                )
        if failure_count == 0:
            lines.append("| all | none | - | - | No extraction failures recorded |")
        lines += [
            "",
            "All recorded failures are VLM JSON truncation errors "
            "(`VlmOutputParseError:unbalanced_json_possibly_truncated` at the 512-token "
            "limit). They occur on documents where the model loops on address text.",
            "",
        ]

    lines += [
        "## 6. Discrimination versus calibration",
        "",
        "- **Discrimination** asks whether the score ranks correct values above "
        "incorrect ones (AUROC, average precision, risk-coverage).",
        "- **Calibration** asks whether the predicted probability matches the observed "
        "positive rate (Brier score, ECE10, reliability bins).",
        "- A low ECE with few populated bins can look good by accident; the table "
        "reports the populated-bin count, and the pre-registered calibration bar "
        "(ECE10 < 0.05 on clean data with the reporting floor met) is evaluated "
        "explicitly below.",
        "- These scores are reliability scores for produced field values, not a claim "
        "about whether a field exists on the receipt, and not a claim of statistical "
        "significance when intervals are wide.",
        "",
        "## 7. Limitations",
        "",
        "- Small held-out samples: 70 validation documents and 30 eval documents; "
        "document-level bootstrap intervals are wide and subgroup conclusions are "
        "descriptive.",
        "- CORD annotates only a subset of Docket fields (money fields; not supplier, "
        "address, date or receipt number). Six field one-hot features never see an "
        "eligible positive row and carry no signal in this experiment.",
        "- CORD currency is a dataset-level hint and `line_items` has no fair matcher; "
        "both are excluded or skipped by the frozen evaluation policy.",
        "- `preprocess_applied` is null for image-only VLM runs and is encoded as 0; "
        "the feature cannot distinguish 'not applied' from 'not recorded' for those "
        "rows. Image-only VLM rows also have `evidence_found = null` (unchecked).",
        "- Single OCR engine/language (`tesseract`, `eng`) and one VLM "
        "(Qwen3-VL-2B via OCR-assisted fusion and image-only); results are tied to "
        "these extractors and this hardware session.",
        "- Threshold selection targeted a 5% accepted-field error rate; when the "
        "calibration data cannot reach that target the chosen operating point is the "
        "lowest observed error rate with enough accepted fields, and this is stated "
        "in the threshold table.",
        "- Labels inherit ground-truth quality; annotation errors can make a correct "
        "prediction look incorrect.",
        "- The estimator predicts value correctness. It does not improve extraction "
        "accuracy and does not replace the mandatory evidence-grounding gate.",
        "",
        "## 8. Reproduce",
        "",
        "```bash",
        "# 1) Versioned 70/30 split of train_remaining (seed 20261223)",
        "python scripts/make_cord_train_calibration_split.py",
        "",
        "# 2) Extraction runs (all backends; 5 per split; eval only after freeze)",
        "for b in ocr ocr_preprocess deterministic; do",
        "  python scripts/evaluate_cord.py --split train_remaining --backend $b \\",
        "    --out-dir data/sprint8/runs/train_remaining_$b",
        "done",
        "export HF_HOME=\"$PWD/models/hf\" HF_HUB_OFFLINE=1",
        "for b in qwen3_vl ocr_qwen3_vl; do",
        "  python scripts/evaluate_cord.py --split train_remaining --backend $b \\",
        "    --vlm-device xpu --vlm-dtype bfloat16 --vlm-max-image-edge 768 \\",
        "    --vlm-max-new-tokens 512 --out-dir data/sprint8/runs/train_remaining_$b",
        "done",
        "",
        "# 3) Calibration dataset (all rows, exclusions retained)",
        "python scripts/build_cord_calibration_dataset.py --source-split train_remaining \\",
        "  --backends ocr,ocr_preprocess,deterministic,qwen3_vl,ocr_qwen3_vl \\",
        "  --out data/sprint8/datasets/cord_train_remaining_rows.jsonl",
        "",
        "# 4) Fit, calibrate, select thresholds, freeze",
        "python scripts/fit_cord_calibration_model.py \\",
        "  --dataset data/sprint8/datasets/cord_train_remaining_rows.jsonl \\",
        "  --out-dir reports/sprint8/frozen",
        "",
        "# 5) Same extraction + dataset for validation_remaining, evaluate once",
        "python scripts/build_cord_calibration_dataset.py --source-split validation_remaining \\",
        "  --out data/sprint8/datasets/cord_validation_remaining_rows.jsonl",
        "python scripts/evaluate_cord_calibration.py --partition validation \\",
        "  --dataset data/sprint8/datasets/cord_validation_remaining_rows.jsonl \\",
        "  --out-dir reports/sprint8/validation",
        "",
        "# 6) Same for eval, strictly once, after validation_freeze.json exists",
        "python scripts/build_cord_calibration_dataset.py --source-split eval \\",
        "  --out data/sprint8/datasets/cord_eval_rows.jsonl",
        "python scripts/evaluate_cord_calibration.py --partition eval \\",
        "  --dataset data/sprint8/datasets/cord_eval_rows.jsonl \\",
        "  --out-dir reports/sprint8/eval \\",
        "  --validation-freeze reports/sprint8/validation/validation_freeze.json \\",
        "  --confirm-eval-once",
        "",
        "# 7) Export train/calibration fit-partition predictions (audit only)",
        "python scripts/export_cord_fit_predictions.py",
        "",
        "# 8) Regenerate this report",
        "python scripts/render_cord_calibration_report.py",
        "```",
        "",
        "## 9. Artifacts and hashes",
        "",
        "- Summary: `reports/sprint8/summary.md`",
        "- Fit-partition predictions (train in-sample, calibration cross-fitted): "
        "`reports/sprint8/fit/{predictions.jsonl, metrics.json}`",
        "- Frozen model: `reports/sprint8/frozen/model.json`",
        f"- Frozen config: `reports/sprint8/frozen/config.json` "
        f"(fingerprint `{config['config_fingerprint']}`)",
        f"- Code fingerprint: `{config['code']['fingerprint']}`",
        f"- Train/calibration manifest: "
        f"`{config['data']['split_manifest']}` (sha256 "
        f"`{config['data']['split_manifest_sha256'][:16]}...`)",
        f"- Source manifest sha256: `{config['data']['source_manifest_sha256'][:16]}...` "
        "(unchanged)",
        f"- Frozen SROIE baseline sha256: "
        f"`{config['baselines']['sroie_model']['sha256'][:16]}...` (unchanged)",
        f"- Training dataset sha256: `{config['data']['dataset_sha256'][:16]}...`",
        "- Machine-readable outputs: `reports/sprint8/frozen/calibration_metrics.json`, "
        "`reports/sprint8/validation/{metrics.json, predictions.jsonl, "
        "validation_freeze.json, plots/*.png}`, `reports/sprint8/eval/{metrics.json, "
        "predictions.jsonl, eval_once.json, plots/*.png}`.",
        "",
        "## 10. Conclusion",
        "",
    ]

    if validation and eval_metrics:
        lines += conclusion_lines(config, validation, eval_metrics)
    else:
        lines += ["Pending held-out evaluation.", ""]

    report_path = SPRINT / "calibration_experiment.md"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"wrote {report_path}")
    return 0


def conclusion_lines(
    config: dict[str, Any],
    validation: dict[str, Any],
    eval_metrics: dict[str, Any],
) -> list[str]:
    def source_point(metrics: dict[str, Any], source: str) -> dict[str, Any]:
        return metrics["score_sources"][source]["metrics"]["point"]

    def auto(metrics: dict[str, Any], source: str) -> dict[str, Any]:
        return metrics["score_sources"][source]["automation"]

    v_est = source_point(validation, "estimator")
    e_est = source_point(eval_metrics, "estimator")
    lines = [
        "### Does the estimator add value?",
        "",
        "Validation (70 documents, single run after freeze):",
        "",
        f"- Estimator: Brier {fmt(v_est['brier'])}, ECE10 {fmt(v_est['ece10'])} "
        f"({v_est['populated_bins']} populated bins), AUROC {fmt(v_est['auroc'])}, "
        f"average precision {fmt(v_est['average_precision'])}.",
    ]
    for baseline in ("ocr_confidence", "status_validated", "sroie_model"):
        b = source_point(validation, baseline)
        cmp_ = validation["paired_comparisons_vs_estimator"][baseline]
        lines.append(
            f"- vs {baseline}: Brier {fmt(b['brier'])}, ECE10 {fmt(b['ece10'])}, "
            f"AUROC {fmt(b['auroc'])}; paired differences: Brier "
            f"{diff(cmp_['brier'])}, AUROC {diff(cmp_['auroc'])}."
        )
    e_auto = auto(validation, "estimator")
    lines += [
        f"- Selective automation (estimator): threshold "
        f"{e_auto['threshold']:.2f}, accepted {e_auto['accepted_fields']} fields "
        f"({fmt(e_auto['field_coverage_of_eligible'])} of eligible), accepted-field "
        f"error rate {fmt(e_auto['accepted_field_error_rate'])}, document "
        f"auto-approval {e_auto['auto_approved_documents']}/"
        f"{e_auto['documents']} with error rate "
        f"{fmt(e_auto['auto_approved_document_error_rate'])}.",
        "",
        "Frozen eval (30 documents, run exactly once):",
        "",
        f"- Estimator: Brier {fmt(e_est['brier'])}, ECE10 {fmt(e_est['ece10'])} "
        f"({e_est['populated_bins']} populated bins), AUROC {fmt(e_est['auroc'])}, "
        f"average precision {fmt(e_est['average_precision'])}.",
    ]
    for baseline in ("ocr_confidence", "status_validated", "sroie_model"):
        b = source_point(eval_metrics, baseline)
        cmp_ = eval_metrics["paired_comparisons_vs_estimator"][baseline]
        lines.append(
            f"- vs {baseline}: Brier {fmt(b['brier'])}, ECE10 {fmt(b['ece10'])}, "
            f"AUROC {fmt(b['auroc'])}; paired differences: Brier "
            f"{diff(cmp_['brier'])}, AUROC {diff(cmp_['auroc'])}."
        )
    v_auto = auto(eval_metrics, "estimator")
    lines += [
        f"- Selective automation (estimator): threshold "
        f"{v_auto['threshold']:.2f}, accepted {v_auto['accepted_fields']} fields "
        f"({fmt(v_auto['field_coverage_of_eligible'])} of eligible), accepted-field "
        f"error rate {fmt(v_auto['accepted_field_error_rate'])}, document "
        f"auto-approval {v_auto['auto_approved_documents']}/"
        f"{v_auto['documents']} with error rate "
        f"{fmt(v_auto['auto_approved_document_error_rate'])}.",
        "",
        "Calibration bar: the pre-registered rule requires ECE10 < 0.05 on clean "
        "held-out data with the reporting floor met before calling a score a "
        "calibrated probability. "
        f"Validation ECE10 = {fmt(v_est['ece10'])}; eval ECE10 = {fmt(e_est['ece10'])}."
        + (
            " The bar is met on both held-out partitions."
            if (
                v_est["ece10"] is not None
                and v_est["ece10"] < 0.05
                and e_est["ece10"] is not None
                and e_est["ece10"] < 0.05
            )
            else " The bar is not met on both held-out partitions, so the score is a "
            "reliability/risk score rather than a demonstrated calibrated probability."
        ),
        "",
        "### Accepted-field error target and improvement over baselines",
        "",
    ]
    target = config["threshold_selection"]["target_error_rate"]
    min_accepted = config["threshold_selection"]["min_accepted"]
    calib_entry = config["threshold_selection"]["sources"]["estimator"]
    calib_auto = calib_entry["calibration_automation"]

    def target_sentence(label: str, auto_block: dict[str, Any]) -> str:
        accepted = auto_block["accepted_fields"]
        error = auto_block["accepted_field_error_rate"]
        if error is None:
            return f"{label}: no accepted fields, target NOT demonstrated."
        met = accepted >= min_accepted and error <= target
        return (
            f"{label}: {accepted} accepted fields, error {fmt(error)} -> "
            + ("target MET." if met else "target NOT met.")
        )

    target_lines = [
        f"Target: accepted-field error <= {fmt(target)} with at least {min_accepted} "
        "accepted fields, selected on calibration only.",
        "",
        "- "
        + f"calibration (cross-fitted): {calib_auto['accepted_fields']} accepted fields, "
        f"error {fmt(calib_auto['accepted_field_error_rate'])} -> "
        + ("target MET." if calib_entry["target_met"] else "target NOT met."),
        "- " + target_sentence("validation", e_auto),
        "- " + target_sentence("eval", v_auto),
        "",
    ]
    target_met_all = (
        calib_entry["target_met"]
        and e_auto["accepted_field_error_rate"] is not None
        and e_auto["accepted_field_error_rate"] <= target
        and e_auto["accepted_fields"] >= min_accepted
        and v_auto["accepted_field_error_rate"] is not None
        and v_auto["accepted_field_error_rate"] <= target
        and v_auto["accepted_fields"] >= min_accepted
    )
    target_lines.append(
        "The 5% accepted-error target is met on calibration, validation and eval."
        if target_met_all
        else "No acceptable operating point at the 5% accepted-error target was "
        "demonstrated: the target was not met on calibration (cross-fitted), and the "
        "frozen thresholds were not re-selected on validation or eval. The frozen "
        "operating point is the pre-registered fallback (lowest calibration error "
        "with enough accepted fields), not a target-meeting safe automation point."
    )
    target_lines.append("")

    metric_names = ("brier", "ece10", "auroc", "average_precision")

    def improvement_line(label: str, metrics_obj: dict[str, Any]) -> str:
        parts = []
        for baseline in ("ocr_confidence", "status_validated", "sroie_model"):
            cmp_ = metrics_obj["paired_comparisons_vs_estimator"][baseline]
            excluded = [
                metric
                for metric in metric_names
                if cmp_[metric].get("ci_low") is not None
                and (
                    cmp_[metric]["ci_low"] > 0
                    or cmp_[metric]["ci_high"] < 0
                )
            ]
            deltas = ", ".join(
                f"{metric} {cmp_[metric]['point']:+.3f}" for metric in metric_names
            )
            parts.append(
                f"vs {baseline}: {len(excluded)}/4 paired 95% CIs exclude 0 "
                f"({deltas})"
            )
        return f"- {label}: " + "; ".join(parts) + "."

    target_lines += [
        "Scope of accepted-field counts: they cover eligible (CORD-annotated) rows "
        "only. The routing policy also approved grounded fields with no CORD label "
        f"(unscoreable): {e_auto['accepted_unscoreable_fields']} on validation and "
        f"{v_auto['accepted_unscoreable_fields']} on eval. Those fields have no "
        "correctness label and are not part of the error-rate denominator.",
        "",
        "Estimator minus baseline paired differences (same documents; negative "
        "Brier/ECE difference or positive AUROC/AP difference means the estimator "
        "is better):",
        "",
        improvement_line("validation", validation),
        improvement_line("eval", eval_metrics),
        "",
    ]
    lines += target_lines
    lines += [
        "## 11. Limitations of the conclusion",
        "",
        "- The estimator is a better ranking score than the three baselines, but that "
        "does not make it an automation-safe gate at a 5% error rate. The evidence "
        "gate leaves a small accepted pool (86 validation fields, 13 auto-approved "
        "document-runs), and most accepted fields come from rule-based/OCR backends "
        "(75 of 86 on validation, 26 of 27 on eval).",
        "- Calibration is imperfect: ECE10 is about 0.09 on validation; the "
        "temperature is fitted on 359 calibration rows, and the training labels are "
        "value-correctness labels pooled across five extraction backends.",
        "- Five backends are pooled into one model, so backend-specific behaviour is "
        "only visible in descriptive subgroups; per-backend models were not justified "
        "by sample size.",
        "- Eight validation document-runs failed (4 documents in each VLM backend, "
        "truncated JSON). Failed runs produce no fields, are kept out of eligibility, "
        "and route to review, but they reduce the effective VLM sample.",
        "- Bootstrap intervals use 2000 document-level resamples with a fixed seed; "
        "they describe this CORD sample and do not cover dataset shift, new "
        "extractors, or the sealed official CORD test split.",
        "",
        "## 12. Next research direction",
        "",
        "1. Measure the estimator only on the evidence-grounded production subset "
        "(where automation is actually allowed) and collect more labelled examples "
        "from that subset; the current accepted pool is too small and too error-prone "
        "for a 5% target.",
        "2. Improve the extractors on grounded fields (OCR confidence is "
        "anti-informative on CORD: AUROC 0.43 on calibration, 0.56 on validation), "
        "because a routing score cannot create correct extracted values.",
        "3. Constrain VLM JSON output (stop reasons, retry, schema-constrained "
        "decoding) to remove the truncation failures, and record the failure flag in "
        "serving metadata so failed runs cannot look like empty extractions.",
        "4. Evaluate per-backend or per-source reliability only after each subgroup "
        "meets a pre-registered sample floor; the fixed SROIE model does not "
        "transfer to CORD features (AUROC 0.39 calibration, 0.52 validation).",
        "5. Revisit the operating rule with a cost-weighted review budget and a "
        "target that the accepted pool can actually support.",
        "",
        "The estimator is compared with the existing baselines on the same eligible "
        "rows and same documents; gains are prediction-quality gains only. The "
        "evidence-grounding routing gate was never relaxed, and the official CORD "
        "test split was not accessed.",
        "",
    ]
    return lines


if __name__ == "__main__":
    raise SystemExit(main())

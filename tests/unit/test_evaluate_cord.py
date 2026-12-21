"""Unit tests for the unified Sprint 7 evaluator and denominator logic."""

from __future__ import annotations

from pathlib import Path

from app.common.normalization import MoneyParsePolicy
from app.evaluation.evidence_metrics import (
    DocEval,
    FieldEval,
    summarize_evidence,
    summarize_selective,
)
from app.extraction.deterministic import DeterministicFinancialExtractor
from app.extraction.fusion import OcrVlmFusionExtractor
from app.extraction.rule_based import RuleBasedExtractor
from app.extraction.vlm import VlmJsonExtractor
from app.extraction.vlm.prompts import DOCKET_FLAT_PROMPT_VERSION
from scripts.evaluate_cord import (
    _extraction_summary,
    _n_a,
    _uses_ocr_candidates,
    build_extractor,
    build_parser,
    ensure_output_dir_available,
    validate_split_request,
)
from scripts.prepare_cord_split import (
    prepare_split_root,
    validate_prepare_request,
)


def field_metric(correct=0, absent=0, incorrect=0, missed=0, fp=0, skipped=0):
    n = correct + absent + incorrect + missed + fp
    return {
        "n_scored": n,
        "counts": {
            "correct": correct,
            "correct_absent": absent,
            "incorrect": incorrect,
            "missed": missed,
            "false_positive": fp,
            "gt_unparseable": 0,
            "skipped": skipped,
        },
        "accuracy": None,
        "precision": None,
        "recall": None,
        "f1": None,
    }


def doc_eval(schema_valid=True):
    return DocEval(
        document_id="d",
        pipeline_status="completed",
        exact_match=False,
        schema_valid=schema_valid,
    )


def test_split_guards():
    assert "sealed" in (validate_split_request("test", False) or "")
    assert "held-out" in (validate_split_request("eval", False) or "")
    assert validate_split_request("eval", True) is None
    assert validate_split_request("dev", False) is None


def test_output_dir_overwrite_guard(tmp_path: Path):
    target = tmp_path / "run"
    assert ensure_output_dir_available(target, False) is None
    target.mkdir()
    assert ensure_output_dir_available(target, False) is None  # empty is fine
    (target / "summary.json").write_text("{}", encoding="utf-8")
    assert "already exists" in (ensure_output_dir_available(target, False) or "")
    assert ensure_output_dir_available(target, True) is None


def test_parser_defaults_and_options():
    args = build_parser().parse_args([])
    assert args.split == "dev"
    assert args.backend == "ocr"
    assert args.vlm_allow_download is False
    assert args.fusion_vlm == "qwen3_vl"

    args2 = build_parser().parse_args(
        ["--split", "dev", "--backend", "ocr_qwen3_vl", "--vlm-device", "xpu",
         "--vlm-dtype", "bfloat16", "--vlm-cpu-fallback"]
    )
    assert args2.backend == "ocr_qwen3_vl"
    assert args2.vlm_device == "xpu"
    assert args2.vlm_cpu_fallback is True


def test_build_extractor_selects_backends_without_loading_models():
    args = build_parser().parse_args([])
    policy = MoneyParsePolicy.zero_decimal("IDR")
    assert isinstance(build_extractor("ocr", args, policy), RuleBasedExtractor)
    assert isinstance(
        build_extractor("ocr_preprocess", args, policy), RuleBasedExtractor
    )
    assert isinstance(
        build_extractor("deterministic", args, policy),
        DeterministicFinancialExtractor,
    )

    qwen = build_extractor("qwen3_vl", args, policy)
    assert isinstance(qwen, VlmJsonExtractor)
    assert qwen.config.model_id == "Qwen/Qwen3-VL-2B-Instruct"
    assert qwen.config.model_revision == "89644892e4d85e24eaac8bacfd4f463576704203"
    assert qwen.config.allow_download is False
    assert qwen.config.dtype == "bfloat16"
    assert qwen.prompt_info()["prompt_version"] == DOCKET_FLAT_PROMPT_VERSION
    assert qwen.model.loaded is False

    smol = build_extractor("smolvlm", args, policy)
    assert isinstance(smol, VlmJsonExtractor)
    assert smol.config.model_id == "HuggingFaceTB/SmolVLM-500M-Instruct"
    assert smol.model.loaded is False

    fusion = build_extractor("ocr_qwen3_vl", args, policy)
    assert isinstance(fusion, OcrVlmFusionExtractor)
    assert fusion.vlm_extractor.model.loaded is False
    assert fusion.ocr_extractor.name == "deterministic"
    fusion_alias = build_extractor("fusion", args, policy)
    assert isinstance(fusion_alias, OcrVlmFusionExtractor)
    assert fusion_alias.name == fusion.name
    assert fusion_alias.vlm_extractor.config.model_id == fusion.vlm_extractor.config.model_id


def test_fusion_backends_enable_ocr_candidate_selection():
    assert _uses_ocr_candidates("fusion", False)
    assert _uses_ocr_candidates("ocr_qwen3_vl", False)
    assert _uses_ocr_candidates("ocr_smolvlm", False)
    assert not _uses_ocr_candidates("ocr", False)
    assert _uses_ocr_candidates("ocr", True)


def test_overrides_do_not_imply_download():
    args = build_parser().parse_args(
        ["--backend", "qwen3_vl", "--vlm-revision", "rev-test", "--vlm-max-new-tokens", "64"]
    )
    ex = build_extractor("qwen3_vl", args, MoneyParsePolicy())
    assert ex.config.model_revision == "rev-test"
    assert ex.config.max_new_tokens == 64
    assert ex.config.allow_download is False


def test_extraction_summary_undefined_metrics_are_none_not_zero():
    summary = {
        "documents": {
            "n_documents": 2,
            "n_pipeline_failures": 0,
            "n_docs_with_gt_unparseable": 0,
            "n_em_scoreable": 0,
            "n_exact_match": 0,
            "exact_match_rate": None,
        },
        "fields": {
            "total": field_metric(skipped=2),
            "tax": field_metric(skipped=2),
        },
    }
    out = _extraction_summary(summary, [doc_eval(), doc_eval()])
    assert out["exact_document_accuracy"] is None
    assert out["micro_field_accuracy_all_slots"] is None
    assert out["field_precision_micro"] is None
    assert out["gt_present_field_recall_micro"] is None
    assert out["gt_present_field_accuracy_micro"] is None
    assert out["hallucination_rate_of_gt_absent"] is None
    assert out["missing_field_count"] == 0
    assert out["gt_present_fields"] == 0
    assert out["gt_absent_fields"] == 0
    assert "GT-absent" in out["all_slot_accuracy_note"]


def test_extraction_summary_counts_and_denominators():
    summary = {
        "documents": {
            "n_documents": 2,
            "n_pipeline_failures": 0,
            "n_docs_with_gt_unparseable": 0,
            "n_em_scoreable": 2,
            "n_exact_match": 1,
            "exact_match_rate": 0.5,
        },
        "fields": {
            "total": field_metric(correct=1, incorrect=1, missed=1),
            "subtotal": field_metric(correct=1, missed=1, fp=1),
            "tax": field_metric(absent=2),
        },
    }
    out = _extraction_summary(summary, [doc_eval(), doc_eval(schema_valid=False)])
    # 2 exact-scoreable documents; 1 exact.
    assert out["exact_document_accuracy"] == 0.5
    assert out["exact_document_accuracy_denominator"] == 2
    # GT-present: total 3 + subtotal 2 + tax 0 = 5; correct = 2.
    assert out["gt_present_fields"] == 5
    assert out["gt_present_field_recall_micro"] == 0.4
    assert out["gt_present_field_accuracy_micro"] == 0.4
    # Produced + GT-present slots: total 3 + subtotal 3 + tax 2 absents = 8?
    # all slots counted = n_scored values: total 3, subtotal 3, tax 2 = 8.
    assert out["micro_field_accuracy_all_slots_denominator"] == 8
    assert out["micro_field_accuracy_all_slots"] == (2 + 2) / 8
    # Precision denominator = correct + incorrect + fp = 2 + 1 + 1 = 4.
    assert out["field_precision_micro"] == 0.5
    assert out["field_precision_micro_denominator"] == 4
    assert out["missing_field_count"] == 2
    assert out["false_positive_count"] == 1
    assert out["hallucination_count"] == 1
    assert out["gt_absent_fields"] == 3
    assert out["hallucination_rate_of_gt_absent"] == 1 / 3
    assert out["fields"]["total"]["gt_present_accuracy"] == 1 / 3
    assert out["schema_valid_documents"] == 1
    assert out["schema_valid_denominator"] == 2


def test_evidence_unresolved_and_candidate_counts():
    fields = {
        "total": FieldEval(
            field="total",
            outcome="correct",
            pred_status="validated",
            pred_has_value=True,
            evidence_found=True,
            source_type="deterministic",
            gt_present=True,
            accepted=True,
        ),
        "tax": FieldEval(
            field="tax",
            outcome="incorrect",
            pred_status="needs_review",
            pred_has_value=True,
            evidence_found=False,
            source_type="vlm",
            issue_codes=("ocr_vlm_conflict",),
            gt_present=True,
        ),
        "subtotal": FieldEval(
            field="subtotal",
            outcome="missed",
            pred_status="missing",
            pred_has_value=False,
            evidence_found=None,
            source_type=None,
            gt_present=True,
        ),
    }
    docs = [
        DocEval(
            document_id="d",
            pipeline_status="completed",
            exact_match=False,
            fields=fields,
            routing_decision="human_review",
        )
    ]
    ev = summarize_evidence(docs)
    assert ev["produced_fields"] == 2
    assert ev["supported_candidate_count"] == 1
    assert ev["unsupported_candidate_count"] == 1
    assert ev["unresolved_candidate_count"] == 1
    assert ev["unresolved_candidate_denominator"] == 2
    assert ev["evidence_match_rate"] == 0.5
    assert ev["ocr_vlm_disagreement_count"] == 1
    sel = summarize_selective(docs)
    assert sel["accepted_fields"] == 1
    assert sel["accepted_field_precision"] == 1.0
    assert sel["human_review_rate"] == 1.0


def test_selective_metrics_undefined_precision_is_none():
    docs = [
        DocEval(
            document_id="d",
            pipeline_status="completed",
            exact_match=False,
            fields={
                "total": FieldEval(
                    field="total",
                    outcome="missed",
                    pred_status="missing",
                    pred_has_value=False,
                    evidence_found=None,
                    source_type=None,
                    gt_present=True,
                )
            },
            routing_decision="failed",
        )
    ]
    sel = summarize_selective(docs)
    assert sel["accepted_field_precision"] is None
    assert sel["accepted_field_precision_denominator"] == 0
    assert sel["auto_approved_document_error_rate"] is None
    assert sel["field_automation_coverage_of_gt_present"] == 0.0


def test_n_a_formatting():
    assert _n_a(None) == "n/a"
    assert _n_a(0.5) == "0.5000"
    assert _n_a(3) == "3"


def _write_cord_source(root: Path) -> None:
    import json

    (root / "train/annotations").mkdir(parents=True)
    (root / "train/images").mkdir(parents=True)
    for i in range(4):
        stem = f"cord_train_s0_{i:05d}"
        payload = {"gt_parse": {"total": {"total_price": str(i + 1) + "000"}}}
        (root / "train/annotations" / f"{stem}.json").write_text(
            json.dumps(payload), encoding="utf-8"
        )
        (root / "train/images" / f"{stem}.png").write_bytes(b"img")


def test_prepare_split_guard_refuses_sealed_test_and_unconfirmed_eval():
    assert "sealed" in (validate_prepare_request("test", True) or "")
    assert "held-out" in (validate_prepare_request("eval", False) or "")
    assert validate_prepare_request("eval", True) is None
    assert validate_prepare_request("dev", False) is None


def test_prepare_split_root_copies_only_requested_split(tmp_path: Path):
    import json

    import pytest

    source = tmp_path / "source"
    _write_cord_source(source)
    manifest = tmp_path / "manifest.json"
    manifest.write_text(
        json.dumps(
            {
                "splits": {
                    "dev": ["cord:cord_train_s0_00000", "cord:cord_train_s0_00002"],
                    "eval": ["cord:cord_train_s0_00003"],
                }
            }
        ),
        encoding="utf-8",
    )
    out = tmp_path / "dev-only"
    result = prepare_split_root(
        split="dev",
        source_root=source,
        out_root=out,
        manifest_path=manifest,
    )
    assert result == out
    ann_names = sorted(p.name for p in out.rglob("*.json"))
    img_names = sorted(p.name for p in out.rglob("*.png"))
    assert ann_names == ["cord_train_s0_00000.json", "cord_train_s0_00002.json"]
    assert img_names == ["cord_train_s0_00000.png", "cord_train_s0_00002.png"]
    with pytest.raises(FileExistsError):
        prepare_split_root(
            split="dev",
            source_root=source,
            out_root=out,
            manifest_path=manifest,
        )
    with pytest.raises(ValueError, match="held-out"):
        prepare_split_root(
            split="eval",
            source_root=source,
            out_root=tmp_path / "eval-only",
            manifest_path=manifest,
        )

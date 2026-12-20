"""Unit tests for Qwen3-VL integration, prompts, parsing and safe failures.

No weights are downloaded and no model inference runs here. The model seam is
injected or mocked.
"""

from __future__ import annotations

import sys
import types
from decimal import Decimal
from pathlib import Path

import pytest

from app.common.contracts import FieldStatus
from app.extraction.vlm import (
    DOCKET_FLAT_PROMPT_VERSION,
    QWEN3_VL_MODEL_ID,
    QWEN3_VL_REVISION,
    HuggingFaceVlm,
    VlmConfig,
    VlmGeneration,
    VlmJsonExtractor,
    VlmOutputParseError,
    build_docket_flat_prompt,
    parse_vlm_output,
    preset_config,
)
from app.ingestion.documents import IngestedDocument

GOOD_JSON = (
    '{"supplier_name": "TOKO UJIAN", "supplier_address": "JL. UJIAN 1",'
    ' "invoice_or_receipt_number": "INV-001", "document_date": "2026-03-15",'
    ' "currency": "IDR", "subtotal": "37.70", "tax": "2.26", "total": "39.96"}'
)


class FakeModel:
    def __init__(self, text=None, error=None):
        self.text = text
        self.error = error
        self.calls = 0

    def generate(self, image_paths, prompt):
        self.calls += 1
        if self.error:
            raise self.error
        return VlmGeneration(
            text=self.text,
            model_id="fake-qwen",
            model_revision="rev-qwen",
            device="cpu",
            dtype="bfloat16",
            new_tokens=42,
            mean_token_logprob=None,
            duration_ms=12.5,
            generate_kwargs={"max_new_tokens": 256, "do_sample": False},
        )

    def describe(self):
        return {"runtime": "fake", "model_id": "fake-qwen", "loaded": True}


def make_ingested(tmp_path: Path) -> IngestedDocument:
    img = tmp_path / "page0.png"
    if not img.exists():
        img.write_bytes(b"fakepng")
    return IngestedDocument(
        document_id="file:x:000000000000",
        source_path=img,
        source_sha256="0" * 64,
        kind="image",
        file_size_bytes=7,
        page_count=1,
        page_image_paths=(img,),
        page_sizes=((100, 100),),
        warnings=(),
        ingest_duration_ms=1.0,
    )


class _FakeTorch:
    def __init__(self, *, xpu: bool = False, cuda: bool = False):
        self.xpu = type("Xpu", (), {"is_available": staticmethod(lambda: xpu)})()
        self.cuda = type("Cuda", (), {"is_available": staticmethod(lambda: cuda)})()


def test_qwen_preset_metadata_and_defaults():
    cfg = preset_config("qwen3_vl")
    assert cfg.model_id == QWEN3_VL_MODEL_ID == "Qwen/Qwen3-VL-2B-Instruct"
    assert cfg.model_revision == QWEN3_VL_REVISION
    assert cfg.model_family == "qwen3_vl"
    assert cfg.dtype == "bfloat16"
    assert cfg.prompt_style == "docket_flat"
    assert cfg.allow_download is False
    assert cfg.max_image_edge == 1280
    assert cfg.max_new_tokens == 256


def test_smolvlm_preset_preserves_cached_defaults():
    cfg = preset_config("smolvlm")
    assert cfg.model_id == "HuggingFaceTB/SmolVLM-500M-Instruct"
    assert cfg.model_revision is None  # cache-friendly default
    assert cfg.dtype == "float32"
    assert cfg.prompt_style == "strict_flat"


def test_unknown_preset_rejected():
    with pytest.raises(ValueError, match="unknown VLM preset"):
        preset_config("not-a-model")


def test_docket_flat_prompt_is_versioned_and_strict():
    p1 = build_docket_flat_prompt()
    p2 = build_docket_flat_prompt()
    assert p1 == p2
    assert DOCKET_FLAT_PROMPT_VERSION == "docket-vlm-docket-flat/1.0"
    assert "menu" in p1 and "null" in p1 and "currency" in p1
    assert "subtotal" in p1 and "tax" in p1 and "total" in p1
    assert "Never invent" in p1 or "never invent" in p1
    assert "OCR text" in p1 and "not ground truth" in p1


def test_config_validation_new_fields():
    VlmConfig(prompt_style="docket_flat", model_family="qwen3_vl").validate()
    with pytest.raises(ValueError, match="prompt_style"):
        VlmConfig(prompt_style="nope").validate()
    with pytest.raises(ValueError, match="model_family"):
        VlmConfig(model_family="llava").validate()
    with pytest.raises(ValueError, match="max_image_edge"):
        VlmConfig(max_image_edge=10).validate()


def test_device_cpu_fallback_only_when_enabled():
    assert (
        HuggingFaceVlm._resolve_device(
            "xpu", _FakeTorch(xpu=False), cpu_fallback=True
        )
        == "cpu"
    )
    assert (
        HuggingFaceVlm._resolve_device(
            "cuda", _FakeTorch(cuda=False), cpu_fallback=True
        )
        == "cpu"
    )
    with pytest.raises(RuntimeError, match="Intel XPU is not available"):
        HuggingFaceVlm._resolve_device("xpu", _FakeTorch(xpu=False))
    assert HuggingFaceVlm._resolve_device("xpu", _FakeTorch(xpu=True)) == "xpu"


def test_qwen_model_class_resolution_uses_qwen_class(monkeypatch):
    qwen_cls = type("Qwen3VLForConditionalGeneration", (), {})
    generic_cls = type("AutoModelForImageTextToText", (), {})
    fake_transformers = types.ModuleType("transformers")
    fake_transformers.Qwen3VLForConditionalGeneration = qwen_cls
    fake_transformers.AutoModelForImageTextToText = generic_cls
    monkeypatch.setitem(sys.modules, "transformers", fake_transformers)

    cfg = VlmConfig(model_id="Qwen/Qwen3-VL-2B-Instruct", model_family="auto")
    assert HuggingFaceVlm._resolve_model_class(cfg) is qwen_cls
    smol = VlmConfig(model_id="HuggingFaceTB/SmolVLM-500M-Instruct", model_family="auto")
    assert HuggingFaceVlm._resolve_model_class(smol) is generic_cls


def test_qwen_model_class_missing_raises_clear_error(monkeypatch):
    fake_transformers = types.ModuleType("transformers")
    monkeypatch.setitem(sys.modules, "transformers", fake_transformers)
    cfg = VlmConfig(model_id="Qwen/Qwen3-VL-2B-Instruct", model_family="qwen3_vl")
    with pytest.raises(RuntimeError, match="Qwen3-VL requires"):
        HuggingFaceVlm._resolve_model_class(cfg)


def test_oom_helpers():
    err = RuntimeError("CUDA out of memory while allocating")
    assert HuggingFaceVlm._is_oom(err)
    assert not HuggingFaceVlm._is_oom(ValueError("bad shape"))
    msg = HuggingFaceVlm._oom_message("Qwen/Qwen3-VL-2B-Instruct", "xpu", "generation")
    assert "out-of-memory" in msg and "cpu" in msg


def test_unload_clears_model_and_processor():
    vlm = HuggingFaceVlm(
        VlmConfig(device="cpu"),
        model=object(),
        processor=object(),
    )
    assert vlm.loaded is True
    vlm.unload()
    assert vlm.loaded is False
    assert vlm._processor is None


def test_parse_error_separates_truncation_from_schema_failures():
    with pytest.raises(VlmOutputParseError) as trunc:
        parse_vlm_output('{"total": "39.9', model_id="m")
    assert trunc.value.truncated is True
    assert trunc.value.category == "truncation"
    assert trunc.value.schema_errors

    with pytest.raises(VlmOutputParseError) as no_json:
        parse_vlm_output("no json here", model_id="m")
    assert no_json.value.truncated is False
    assert no_json.value.category == "no_json_object"

    with pytest.raises(VlmOutputParseError) as invalid:
        parse_vlm_output("{total: 1}", model_id="m")
    assert invalid.value.truncated is False
    assert invalid.value.category == "invalid_json"


def test_parse_diagnostics_reports_schema_errors_and_extra_keys():
    out = parse_vlm_output(
        '{"supplier_name": true, "total": "10.00", "menu": []}', model_id="m"
    )
    assert out.fields["supplier_name"].status is FieldStatus.EXTRACTED_INVALID
    assert out.fields["total"].value == Decimal("10.00")
    assert out.diagnostics["ignored_keys"] == ["menu"]
    codes = {e["code"] for e in out.diagnostics["schema_errors"]}
    assert "schema_validation" in codes


def test_cord_style_menu_and_nested_total_price_do_not_become_fields():
    raw = (
        '{"menu": [{"nm": "ITEM", "price": "10.00"}],'
        ' "sub_total": {"subtotal_price": "9.43"},'
        ' "total": {"total_price": "10.00"}}'
    )
    out = parse_vlm_output(raw, model_id="m")
    assert out.fields["total"].value is None
    assert out.fields["subtotal"].value is None
    assert "menu" in out.diagnostics["ignored_keys"]
    assert out.diagnostics["schema_errors"]


def test_null_and_absent_fields_stay_missing():
    out = parse_vlm_output(
        '{"supplier_name": null, "total": "39.96"}', model_id="m"
    )
    assert out.fields["supplier_name"].status is FieldStatus.MISSING
    assert out.fields["tax"].status is FieldStatus.MISSING
    assert out.fields["total"].value == Decimal("39.96")
    assert out.diagnostics["schema_errors"] == []


def test_qwen_backend_maps_generation_and_records_prompt(tmp_path: Path):
    cfg = preset_config(
        "qwen3_vl", model_id="fake-qwen", dtype="float32", device="cpu"
    )
    ex = VlmJsonExtractor(cfg, model=FakeModel(text=GOOD_JSON))
    info = ex.prompt_info()
    assert info["prompt_version"] == DOCKET_FLAT_PROMPT_VERSION
    assert info["prompt_style"] == "docket_flat"
    assert info["prompt_sha256"]
    out = ex.extract(make_ingested(tmp_path), None)
    doc = out.document
    assert doc.total.value == Decimal("39.96")
    assert doc.currency.value == "IDR"
    assert doc.metadata.extra["prompt_version"] == DOCKET_FLAT_PROMPT_VERSION
    assert out.diagnostics["parse_status"] == "ok"
    assert out.diagnostics["truncated"] is False
    assert out.diagnostics["schema_valid"] is True
    assert out.diagnostics["schema_errors"] == []


def test_qwen_truncated_output_raises_and_keeps_reason(tmp_path: Path):
    cfg = preset_config("qwen3_vl", model_id="fake-qwen", dtype="float32")
    ex = VlmJsonExtractor(cfg, model=FakeModel(text='{"total": "39.9'))
    with pytest.raises(VlmOutputParseError) as e:
        ex.extract(make_ingested(tmp_path), None)
    assert e.value.truncated is True
    assert e.value.reason == "unbalanced_json_possibly_truncated"


def test_qwen_model_generation_failure_propagates(tmp_path: Path):
    cfg = preset_config("qwen3_vl", model_id="fake-qwen", dtype="float32")
    ex = VlmJsonExtractor(cfg, model=FakeModel(error=RuntimeError("generation boom")))
    with pytest.raises(RuntimeError, match="generation boom"):
        ex.extract(make_ingested(tmp_path), None)


def test_qwen_backend_construction_is_lazy():
    from app.extraction.base import get_extractor

    ex = get_extractor("vlm_json", config=preset_config("qwen3_vl"))
    assert isinstance(ex, VlmJsonExtractor)
    assert ex.model.loaded is False

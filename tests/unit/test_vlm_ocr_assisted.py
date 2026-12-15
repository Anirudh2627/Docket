"""Unit tests for OCR-assisted VLM extraction and evidence grounding.

No weights, no torch, no network: OCR comes from the deterministic stub engine
and the model seam (VlmModel) is scripted.
"""

from __future__ import annotations

import json
from decimal import Decimal
from pathlib import Path

import pytest

from app.common.contracts import BoundingBox, ExtractedDocument, FieldStatus, IssueCodes
from app.extraction.base import get_extractor
from app.extraction.rule_based import RuleBasedExtractor
from app.extraction.vlm import (
    OCR_ASSISTED_PROMPT_VERSION,
    VlmConfig,
    VlmGeneration,
    VlmOcrAssistedExtractor,
    VlmOutputParseError,
)
from app.extraction.vlm.ocr_assisted import (
    check_field_assignment,
    locate_evidence,
    normalize_evidence,
)
from app.extraction.vlm.prompts import build_ocr_assisted_prompt
from app.ingestion.ocr.base import OcrDocument, OcrLine, OcrPage
from app.pipeline import PipelineConfig, PipelineStatus, process_document
from app.routing.policy import DocumentView, FieldView, RoutingPolicy, route
from app.routing.scoring import view_from_document
from tests.conftest import StubOcrEngine, make_text_image

RECEIPT_LINES = [
    "SYNTHETIC TEST MART SDN BHD",
    "NO.1, JALAN UJIAN 1",
    "RECEIPT NO: ST-2026-000123",
    "DATE: 15/03/2026",
    "SUBTOTAL 37.70",
    "GST 6% 2.26",
    "TOTAL RM 39.96",
]


def _entry(value, evidence):
    return {"value": value, "evidence": evidence}


def receipt_json(**overrides) -> str:
    data = {
        "supplier_name": _entry("SYNTHETIC TEST MART SDN BHD", "SYNTHETIC TEST MART SDN BHD"),
        "supplier_address": _entry("NO.1, JALAN UJIAN 1", "NO.1, JALAN UJIAN 1"),
        "invoice_or_receipt_number": _entry("ST-2026-000123", "ST-2026-000123"),
        "document_date": _entry("2026-03-15", "15/03/2026"),
        "currency": _entry(None, None),
        "subtotal": _entry("37.70", "SUBTOTAL 37.70"),
        "tax": _entry("2.26", "GST 6% 2.26"),
        "total": _entry("39.96", "TOTAL RM 39.96"),
    }
    data.update(overrides)
    return json.dumps(data)


class FakeModel:
    def __init__(self, text: str):
        self.text = text
        self.prompts: list[str] = []
        self.image_paths: list[list[Path]] = []

    def generate(self, image_paths, prompt):
        self.image_paths.append(list(image_paths))
        self.prompts.append(prompt)
        return VlmGeneration(
            text=self.text,
            model_id="fake-model",
            model_revision="rev123",
            device="cpu",
            dtype="float32",
            new_tokens=42,
            mean_token_logprob=-0.2,
            duration_ms=12.5,
            generate_kwargs={"max_new_tokens": 256, "do_sample": False},
        )

    def describe(self):
        return {"runtime": "fake", "model_id": "fake-model", "loaded": True}


def make_ocr(lines: list[str], tmp_path: Path) -> OcrDocument:
    img = make_text_image(tmp_path / "receipt.png", lines)
    from app.ingestion.documents import ingest_document
    from app.ingestion.ocr.base import run_ocr

    engine = StubOcrEngine(pages=[[(line, 0.92) for line in lines]])
    ingested = ingest_document(img, tmp_path / "work_ingest")
    return run_ocr(
        engine,
        document_id=ingested.document_id,
        source_path=ingested.source_path,
        page_image_paths=ingested.page_image_paths,
    )


def make_ingested(tmp_path: Path, lines: list[str] | None = None):
    img = make_text_image(tmp_path / "receipt.png", lines or RECEIPT_LINES)
    from app.ingestion.documents import ingest_document

    return ingest_document(img, tmp_path / "work_ingest")


def make_ocr_for(ingested, lines: list[str]) -> OcrDocument:
    page = OcrPage(
        page_number=0,
        width=900,
        height=600,
        lines=[
            OcrLine(
                text=line,
                confidence=0.92,
                box=BoundingBox(left=10, top=10 + 30 * i, right=500, bottom=30 + 30 * i),
            )
            for i, line in enumerate(lines)
        ],
    )
    return OcrDocument(
        document_id=ingested.document_id,
        source_uri=str(ingested.source_path),
        engine="stub",
        engine_version="0.0.0-test",
        pages=[page],
    )


def run_assisted(tmp_path: Path, lines: list[str], model_text: str):
    ingested = make_ingested(tmp_path, lines)
    ocr = make_ocr_for(ingested, lines)
    model = FakeModel(model_text)
    extractor = VlmOcrAssistedExtractor(VlmConfig(model_id="fake-model"), model=model)
    output = extractor.extract(ingested, ocr)
    return extractor, model, output


class TestEvidenceMatching:
    def test_normalization_case_and_whitespace(self):
        assert normalize_evidence("  Synthetic   Test\nMART ") == "synthetic test mart"

    def test_evidence_found_and_attached(self, tmp_path: Path):
        _, _, out = run_assisted(tmp_path, RECEIPT_LINES, receipt_json())
        doc = out.document
        assert doc.total.status is FieldStatus.EXTRACTED
        assert doc.total.value == Decimal("39.96")
        ev = doc.total.evidence
        assert ev is not None
        assert ev.source_type == "ocr_assisted_vlm"
        assert ev.evidence_found is True
        assert ev.source_text == "TOTAL RM 39.96"
        assert ev.locator.startswith("p0:l")
        assert ev.ocr_confidence == 0.92
        assert ev.method == "vlm_ocr_assisted:fake-model"
        assert doc.metadata.extra["prompt_version"] == OCR_ASSISTED_PROMPT_VERSION
        assert doc.metadata.extra["prompt_sha256"]
        assert doc.metadata.extra["grounding"]["total"]["evidence_found"] is True

    def test_evidence_normalized_match(self, tmp_path: Path):
        text = receipt_json(
            supplier_name=_entry("SYNTHETIC TEST MART SDN BHD", "synthetic  test mart sdn bhd")
        )
        _, _, out = run_assisted(tmp_path, RECEIPT_LINES, text)
        assert out.document.supplier_name.status is FieldStatus.EXTRACTED
        assert out.document.supplier_name.evidence.evidence_found is True

    def test_value_located_when_evidence_missing(self, tmp_path: Path):
        text = receipt_json(total=_entry("39.96", None))
        _, _, out = run_assisted(tmp_path, RECEIPT_LINES, text)
        assert out.document.total.status is FieldStatus.EXTRACTED
        assert out.document.total.evidence.evidence_found is True
        assert out.document.total.evidence.source_text == "TOTAL RM 39.96"

    def test_locate_prefers_line_passing_assignment(self, tmp_path: Path):
        lines = ["TOTAL 12.50", "CASH 12.50"]
        ingested = make_ingested(tmp_path, lines)
        ocr = make_ocr_for(ingested, lines)
        from app.extraction.vlm.ocr_assisted import _collect_ocr_refs

        refs = _collect_ocr_refs(ocr)
        match, problem = locate_evidence(refs, "total", Decimal("12.50"), "12.50", "12.50")
        assert problem is None and match is not None
        assert match.ref.text == "TOTAL 12.50"


class TestUnsupportedFields:
    def test_hallucinated_value_not_in_ocr_is_needs_review(self, tmp_path: Path):
        text = receipt_json(currency=_entry("USD", "USD"))
        _, _, out = run_assisted(tmp_path, RECEIPT_LINES, text)
        fv = out.document.currency
        assert fv.status is FieldStatus.NEEDS_REVIEW
        assert fv.value == "USD"  # candidate kept, not silently replaced
        assert fv.evidence.evidence_found is False
        assert any(
            i.field == "currency" and i.code == IssueCodes.EVIDENCE_NOT_FOUND
            for i in out.document.validation_issues
        )

    def test_missing_value_is_missing_not_uncertain(self, tmp_path: Path):
        text = receipt_json(currency=_entry(None, None), tax=_entry(None, None))
        _, _, out = run_assisted(tmp_path, RECEIPT_LINES, text)
        assert out.document.currency.status is FieldStatus.MISSING
        assert out.document.tax.status is FieldStatus.MISSING
        assert out.document.tax.evidence.evidence_found is None

    def test_line_item_text_assigned_to_supplier_is_flagged(self, tmp_path: Path):
        lines = RECEIPT_LINES + ["2 x NASI GORENG 24.00"]
        text = receipt_json(supplier_name=_entry("2 x NASI GORENG", "2 x NASI GORENG"))
        _, _, out = run_assisted(tmp_path, lines, text)
        fv = out.document.supplier_name
        assert fv.status is FieldStatus.NEEDS_REVIEW
        assert fv.evidence.evidence_found is True  # it exists in OCR, but wrong field
        assert any(
            i.field == "supplier_name"
            and i.code == IssueCodes.FIELD_ASSIGNMENT_MISMATCH
            for i in out.document.validation_issues
        )

    def test_product_description_as_receipt_number_is_flagged(self, tmp_path: Path):
        lines = RECEIPT_LINES + ["1 x ROTI BAKAR 5.20"]
        text = receipt_json(
            invoice_or_receipt_number=_entry("ROTI BAKAR", "1 x ROTI BAKAR 5.20")
        )
        _, _, out = run_assisted(tmp_path, lines, text)
        fv = out.document.invoice_or_receipt_number
        assert fv.status is FieldStatus.NEEDS_REVIEW
        # The text exists in OCR, but on a line-item line without a number.
        assert any(
            i.field == "invoice_or_receipt_number"
            and i.code in (IssueCodes.FIELD_ASSIGNMENT_MISMATCH, IssueCodes.EVIDENCE_NOT_FOUND)
            for i in out.document.validation_issues
        )

    def test_date_as_receipt_number_is_flagged(self, tmp_path: Path):
        lines = ["HARDWARE SHOP", "DATE: 28/02/2026", "TOTAL 4.80"]
        text = receipt_json(
            supplier_name=_entry("HARDWARE SHOP", "HARDWARE SHOP"),
            supplier_address=_entry(None, None),
            invoice_or_receipt_number=_entry("28/02/2026", "28/02/2026"),
            document_date=_entry("2026-02-28", "28/02/2026"),
            subtotal=_entry(None, None),
            tax=_entry(None, None),
            total=_entry("4.80", "TOTAL 4.80"),
        )
        _, _, out = run_assisted(tmp_path, lines, text)
        fv = out.document.invoice_or_receipt_number
        assert fv.status is FieldStatus.NEEDS_REVIEW
        assert any(
            i.field == "invoice_or_receipt_number"
            and i.code == IssueCodes.FIELD_ASSIGNMENT_MISMATCH
            for i in out.document.validation_issues
        )

    def test_total_copied_into_subtotal_and_tax_is_flagged(self, tmp_path: Path):
        lines = ["KEDAI KOPI SENTOSA", "DATE: 02 Jan 2026", "TOTAL RM 12.50"]
        text = receipt_json(
            supplier_name=_entry("KEDAI KOPI SENTOSA", "KEDAI KOPI SENTOSA"),
            supplier_address=_entry(None, None),
            invoice_or_receipt_number=_entry(None, None),
            document_date=_entry("2026-01-02", "02 Jan 2026"),
            currency=_entry("MYR", "TOTAL RM 12.50"),
            subtotal=_entry("12.50", "TOTAL RM 12.50"),
            tax=_entry("12.50", "TOTAL RM 12.50"),
            total=_entry("12.50", "TOTAL RM 12.50"),
        )
        _, _, out = run_assisted(tmp_path, lines, text)
        assert out.document.subtotal.status is FieldStatus.NEEDS_REVIEW
        assert out.document.tax.status is FieldStatus.NEEDS_REVIEW
        for field in ("subtotal", "tax"):
            assert any(
                i.field == field and i.code == IssueCodes.FIELD_ASSIGNMENT_MISMATCH
                for i in out.document.validation_issues
            )

    def test_supplier_name_copied_into_address_is_flagged(self, tmp_path: Path):
        lines = ["KEDAI KOPI SENTOSA", "DATE: 02 Jan 2026", "TOTAL RM 12.50"]
        text = receipt_json(
            supplier_name=_entry("KEDAI KOPI SENTOSA", "KEDAI KOPI SENTOSA"),
            supplier_address=_entry("KEDAI KOPI SENTOSA", "KEDAI KOPI SENTOSA"),
            invoice_or_receipt_number=_entry(None, None),
            document_date=_entry("2026-01-02", "02 Jan 2026"),
            currency=_entry(None, None),
            subtotal=_entry(None, None),
            tax=_entry(None, None),
            total=_entry("12.50", "TOTAL RM 12.50"),
        )
        _, _, out = run_assisted(tmp_path, lines, text)
        fv = out.document.supplier_address
        assert fv.status is FieldStatus.NEEDS_REVIEW
        assert fv.evidence.evidence_found is True
        assert any(
            i.field == "supplier_address"
            and i.code == IssueCodes.FIELD_ASSIGNMENT_MISMATCH
            for i in out.document.validation_issues
        )

    def test_guessed_currency_without_printed_token_is_flagged(self, tmp_path: Path):
        lines = ["KEDAI KOPI SENTOSA", "TOTAL 12.50"]
        text = receipt_json(
            supplier_name=_entry("KEDAI KOPI SENTOSA", "KEDAI KOPI SENTOSA"),
            supplier_address=_entry(None, None),
            invoice_or_receipt_number=_entry(None, None),
            document_date=_entry(None, None),
            currency=_entry("MYR", "MYR"),
            subtotal=_entry(None, None),
            tax=_entry(None, None),
            total=_entry("12.50", "TOTAL 12.50"),
        )
        _, _, out = run_assisted(tmp_path, lines, text)
        assert out.document.currency.status is FieldStatus.NEEDS_REVIEW
        assert out.document.currency.evidence.evidence_found is False

    def test_check_field_assignment_direct(self):
        from app.extraction.vlm.ocr_assisted import _collect_ocr_refs

        line = OcrLine(
            text="TOTAL RM 39.96",
            confidence=0.9,
            box=BoundingBox(left=0, top=0, right=10, bottom=10),
        )
        ref = _collect_ocr_refs(
            OcrDocument(
                document_id="x",
                source_uri="x",
                engine="stub",
                pages=[OcrPage(page_number=0, width=10, height=10, lines=[line])],
            )
        )[0]
        assert check_field_assignment("total", Decimal("39.96"), ref) is None
        assert check_field_assignment("subtotal", Decimal("39.96"), ref) is not None


class TestConflictAndPipeline:
    def test_conflicting_ocr_and_vlm_values_go_to_review(self, tmp_path: Path):
        lines = ["SYNTHETIC SHOP", "SUBTOTAL 10.00", "TAX 1.00", "TOTAL 10.00", "TOTAL 11.00"]
        text = json.dumps(
            {
                "supplier_name": _entry("SYNTHETIC SHOP", "SYNTHETIC SHOP"),
                "supplier_address": _entry(None, None),
                "invoice_or_receipt_number": _entry(None, None),
                "document_date": _entry(None, None),
                "currency": _entry(None, None),
                "subtotal": _entry(None, None),
                "tax": _entry(None, None),
                "total": _entry("10.00", "TOTAL 10.00"),
            }
        )
        _, _, out = run_assisted(tmp_path, lines, text)
        fv = out.document.total
        assert fv.status is FieldStatus.NEEDS_REVIEW
        assert fv.evidence.evidence_found is True
        assert any(
            i.field == "total" and i.code == IssueCodes.OCR_VLM_CONFLICT
            for i in out.document.validation_issues
        )
        assert out.document.metadata.extra["conflicts"] == [
            {"field": "total", "vlm_value": "10.00", "ocr_value": "11.00"}
        ]

    def test_prompt_contains_selected_lines_not_whole_ocr(self, tmp_path: Path):
        lines = RECEIPT_LINES + [f"1 x JUNK ITEM {i} 1.00" for i in range(15)]
        _, model, out = run_assisted(tmp_path, lines, receipt_json())
        prompt = model.prompts[0]
        assert "SYNTHETIC TEST MART SDN BHD" in prompt
        assert "JUNK ITEM" not in prompt
        assert "Never use an OCR line number" in prompt
        assert "untrusted DATA" in prompt
        assert "NEVER guess" in prompt
        assert "Never copy total into subtotal" in prompt
        assert out.document.metadata.extra["evidence_line_count"] <= 24
        assert len(model.image_paths[0]) == 1  # original image still supplied

    def test_prompt_builder_deterministic(self):
        lines = ["TOTAL 1.00"]
        p1 = build_ocr_assisted_prompt(lines)
        p2 = build_ocr_assisted_prompt(lines)
        assert p1 == p2
        assert "TOTAL 1.00" in p1
        assert "no OCR lines" not in p1

    def test_pipeline_runs_ocr_stage_for_ocr_assisted(self, tmp_path: Path):
        img = make_text_image(tmp_path / "receipt.png", RECEIPT_LINES)
        ocr_engine = StubOcrEngine(pages=[[(line, 0.9) for line in RECEIPT_LINES]])
        extractor = VlmOcrAssistedExtractor(VlmConfig(), model=FakeModel(receipt_json()))
        res = process_document(
            img,
            tmp_path / "work",
            config=PipelineConfig(extractor=extractor, ocr_engine=ocr_engine),
        )
        assert res.status is PipelineStatus.COMPLETED
        assert res.ocr is not None
        assert "ocr" in res.timings_ms
        assert res.document is not None
        assert res.document.metadata.backend == "vlm_ocr_assisted"
        # 37.70 + 2.26 = 39.96 -> grounded fields validated by validation stage
        assert res.document.total.status is FieldStatus.VALIDATED
        assert res.document.total.evidence.source_type == "ocr_assisted_vlm"
        assert res.document.total.evidence.evidence_found is True

    def test_malformed_json_raises_parse_error(self, tmp_path: Path):
        ingested = make_ingested(tmp_path, RECEIPT_LINES)
        ocr = make_ocr_for(ingested, RECEIPT_LINES)
        extractor = VlmOcrAssistedExtractor(VlmConfig(), model=FakeModel("no json"))
        with pytest.raises(VlmOutputParseError):
            extractor.extract(ingested, ocr)

    def test_registry_lazy(self):
        ex = get_extractor("vlm_ocr_assisted")
        assert isinstance(ex, VlmOcrAssistedExtractor)
        assert ex.model.loaded is False
        assert ex.requires_ocr is True


class TestEvidenceRouting:
    def _doc(self, tmp_path: Path, lines: list[str], text: str):
        ingested = make_ingested(tmp_path, lines)
        ocr = make_ocr_for(ingested, lines)
        return VlmOcrAssistedExtractor(VlmConfig(), model=FakeModel(text)).extract(
            ingested, ocr
        ).document

    def test_needs_review_field_routes_to_human_review_even_with_high_score(self, tmp_path: Path):
        doc = self._doc(tmp_path, RECEIPT_LINES, receipt_json(currency=_entry("USD", "USD")))

        class _High:
            def score(self, features):
                return 0.99

        view = view_from_document(doc, _High())
        routed = route(
            view,
            RoutingPolicy(field_thresholds={"default": 0.9}, required_fields=("total",)),
        )
        assert routed.decision.value == "human_review"
        assert routed.fields["currency"].decision == "review"
        assert "needs_review" in routed.fields["currency"].reasons[0]

    def test_evidence_gate_blocks_unchecked_and_false(self, tmp_path: Path):
        policy = RoutingPolicy(
            field_thresholds={"default": 0.5},
            required_fields=("total",),
            require_evidence=True,
        )
        for evidence_found, expected in ((None, "human_review"), (False, "human_review")):
            view = DocumentView(
                fields={
                    "total": FieldView(
                        status="validated", score=None, has_value=True,
                        evidence_found=evidence_found,
                    )
                }
            )
            routed = route(view, policy)
            assert routed.decision.value == expected
            assert routed.fields["total"].decision == "review"

    def test_evidence_gate_accepts_grounded_value(self, tmp_path: Path):
        policy = RoutingPolicy(
            field_thresholds={"default": 0.5},
            required_fields=("total",),
            require_evidence=True,
        )
        view = DocumentView(
            fields={
                "total": FieldView(
                    status="validated", score=None, has_value=True, evidence_found=True
                )
            }
        )
        routed = route(view, policy)
        assert routed.decision.value == "auto_approve"
        assert routed.fields["total"].decision == "approve"

    def test_policy_roundtrip_includes_require_evidence(self):
        policy = RoutingPolicy(require_evidence=True)
        data = policy.to_dict()
        assert data["require_evidence"] is True
        assert RoutingPolicy.from_dict(data).require_evidence is True

    def test_rule_based_and_image_vlm_evidence_source_types(self, tmp_path: Path):
        from app.extraction.vlm import VlmJsonExtractor

        lines = RECEIPT_LINES
        ingested = make_ingested(tmp_path, lines)
        ocr = make_ocr_for(ingested, lines)
        rb_doc = RuleBasedExtractor().extract(ingested, ocr).document
        assert rb_doc.total.evidence.source_type == "ocr"
        assert rb_doc.total.evidence.evidence_found is True

        vlm_doc = VlmJsonExtractor(
            VlmConfig(), model=FakeModel("{\"total\": \"39.96\"}")
        ).extract(ingested, None).document
        assert vlm_doc.total.evidence.source_type == "vlm"
        assert vlm_doc.total.evidence.evidence_found is None

    def test_legacy_document_without_new_evidence_fields_still_loads(self):
        payload = {
            "document_id": "doc-1",
            "metadata": {"backend": "vlm_json", "is_ground_truth": False},
            "total": {
                "status": "extracted",
                "value": "10.00",
                "raw_value": "10.00",
                "evidence": {
                    "method": "vlm_json:model",
                    "locator": "json:total",
                    "source_text": None,
                },
            },
        }
        doc = ExtractedDocument.model_validate(payload)
        ev = doc.total.evidence
        assert ev is not None
        assert ev.source_type is None
        assert ev.evidence_found is None
        # New fields serialize without breaking older keys.
        dumped = doc.model_dump(mode="json")
        assert dumped["total"]["evidence"]["evidence_found"] is None

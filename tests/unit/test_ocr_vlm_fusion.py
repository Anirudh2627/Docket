"""Unit tests for evidence-aware OCR + VLM fusion and routing integration."""

from __future__ import annotations

import json
from datetime import date
from decimal import Decimal
from pathlib import Path

from app.common.contracts import (
    BoundingBox,
    DocumentType,
    ExtractedDocument,
    ExtractionMetadata,
    FieldEvidence,
    FieldStatus,
    FieldValue,
    IssueCodes,
)
from app.extraction.base import ExtractionOutput, get_extractor
from app.extraction.deterministic import DeterministicFinancialExtractor
from app.extraction.fusion import (
    FusionConfig,
    OcrVlmFusionExtractor,
    fuse_values,
)
from app.extraction.vlm.ocr_assisted import OcrLineRef
from app.ingestion.documents import IngestedDocument
from app.ingestion.ocr.base import OcrDocument, OcrLine, OcrPage, OcrWord
from app.pipeline import PipelineConfig
from app.routing.policy import RoutingPolicy, route
from app.routing.scoring import view_from_document
from app.validation.rules import validate_extraction
from scripts.evaluate_cord import make_routing_policy

BOX = BoundingBox(left=10.0, top=20.0, right=120.0, bottom=40.0)


def refs_for(texts: list[str]) -> list[OcrLineRef]:
    out: list[OcrLineRef] = []
    for i, text in enumerate(texts):
        out.append(
            OcrLineRef(
                locator=f"p0:l{i}",
                page=0,
                idx=i,
                text=text,
                lowered=text.casefold(),
                confidence=0.9,
                box=BOX,
            )
        )
    return out


def oe(value: Decimal | str, raw: str | None = None) -> FieldEvidence:
    return FieldEvidence(
        method="deterministic:v0.1.0",
        source_text=raw,
        locator="p0:l0",
        source_type="deterministic",
        evidence_found=True,
        ocr_confidence=0.9,
        bounding_boxes=[BOX],
    )


def ve(value: str | None = None, locator: str = "json:total") -> FieldEvidence:
    return FieldEvidence(
        method="vlm_json:fake",
        source_text=value,
        locator=locator,
        source_type="vlm",
        evidence_found=None,
    )


def money(value: str, evidence: FieldEvidence | None = None) -> FieldValue[Decimal]:
    return FieldValue[Decimal].extracted(Decimal(value), raw_value=value, evidence=evidence)


def vlm_money(value: str) -> FieldValue[Decimal]:
    return FieldValue[Decimal].extracted(
        Decimal(value), raw_value=value, evidence=ve(value)
    )


def missing_vlm() -> FieldValue[Decimal]:
    return FieldValue[Decimal].missing(evidence=FieldEvidence(method="vlm", source_type="vlm"))


def test_agree_with_evidence_is_eligible_for_validation():
    refs = refs_for(["TOTAL 10.00"])
    fused, decision, issues = fuse_values(
        "total", money("10.00", oe(Decimal("10.00"), "10.00")), vlm_money("10.00"), refs
    )
    assert fused.status is FieldStatus.EXTRACTED
    assert fused.value == Decimal("10.00")
    assert fused.evidence is not None
    assert any(a["source"] == "vlm" for a in fused.evidence.alternatives)
    assert decision.outcome == "agree"
    assert issues == []


def test_value_comparison_exception_uses_string_fallback(monkeypatch):
    def fail_comparison(*args, **kwargs):
        raise ValueError("unexpected comparison value")

    monkeypatch.setattr("app.extraction.fusion.values_match", fail_comparison)
    fused, decision, _ = fuse_values(
        "total",
        money("10.00", oe(Decimal("10.00"))),
        vlm_money("10.00"),
        refs_for(["TOTAL 10.00"]),
    )

    assert fused.status is FieldStatus.EXTRACTED
    assert decision.outcome == "agree"


def test_disagreement_goes_to_review_and_preserves_both_values():
    refs = refs_for(["TOTAL 10.00", "TOTAL 20.00"])
    fused, decision, issues = fuse_values(
        "total", money("10.00", oe(Decimal("10.00"))), vlm_money("20.00"), refs
    )
    assert fused.status is FieldStatus.NEEDS_REVIEW
    assert fused.value == Decimal("10.00")
    assert fused.evidence is not None
    assert fused.evidence.review_reason == "ocr_vlm_conflict"
    values = {a["value"] for a in fused.evidence.alternatives}
    assert "20.00" in values
    assert any(i.code == IssueCodes.OCR_VLM_CONFLICT for i in issues)
    assert decision.outcome == "conflict"


def test_vlm_only_without_ocr_support_is_never_trusted():
    refs = refs_for(["TOTAL 10.00"])
    fused, decision, issues = fuse_values(
        "total", missing_vlm(), vlm_money("99.00"), refs
    )
    assert fused.status is FieldStatus.NEEDS_REVIEW
    assert fused.value == Decimal("99.00")
    assert fused.evidence is not None
    assert fused.evidence.evidence_found is False
    assert fused.evidence.review_reason == "evidence_not_found"
    assert any(i.code == IssueCodes.EVIDENCE_NOT_FOUND for i in issues)
    assert decision.outcome == "vlm_only_unsupported"


def test_vlm_only_value_found_in_ocr_is_still_unverified():
    refs = refs_for(["TOTAL 10.00"])
    fused, decision, issues = fuse_values(
        "total", missing_vlm(), vlm_money("10.00"), refs
    )
    assert fused.status is FieldStatus.NEEDS_REVIEW
    assert fused.evidence is not None
    assert fused.evidence.source_type == "vlm"
    assert fused.evidence.evidence_found is True
    assert fused.evidence.review_reason == "vlm_only_unverified"
    assert decision.vlm_ocr_support is False
    assert any(i.code == IssueCodes.VLM_ONLY_UNVERIFIED for i in issues)
    assert decision.outcome == "vlm_only_unverified"


def test_ocr_only_candidate_uses_existing_policy_or_review():
    refs = refs_for(["TOTAL 10.00"])
    extracted, decision, _ = fuse_values(
        "total", money("10.00", oe(Decimal("10.00"))), missing_vlm(), refs
    )
    assert extracted.status is FieldStatus.EXTRACTED
    assert decision.outcome == "ocr_only"

    ambiguous = FieldValue[Decimal].needs_review(
        value=Decimal("10.00"),
        raw_value="10.00",
        evidence=oe(Decimal("10.00")).model_copy(
            update={"review_reason": "ambiguous_amount"}
        ),
    )
    fused, decision2, _ = fuse_values("total", ambiguous, missing_vlm(), refs)
    assert fused.status is FieldStatus.NEEDS_REVIEW
    assert fused.evidence is not None
    assert fused.evidence.review_reason == "ambiguous_amount"
    assert decision2.outcome == "ocr_only_ambiguous"


def test_both_missing_stays_missing_and_invalid_raw_is_preserved():
    refs = refs_for([])
    fused, decision, _ = fuse_values("total", missing_vlm(), missing_vlm(), refs)
    assert fused.status is FieldStatus.MISSING
    assert decision.outcome == "missing"

    invalid_ocr = FieldValue[Decimal].invalid("39.96.00", evidence=oe(Decimal("0")))
    fused2, decision2, _ = fuse_values("total", invalid_ocr, missing_vlm(), refs)
    assert fused2.status is FieldStatus.EXTRACTED_INVALID
    assert fused2.raw_value == "39.96.00"
    assert decision2.outcome == "invalid"


def _ocr_page(lines: list[str], candidate: str | None = None) -> OcrPage:
    ocr_lines: list[OcrLine] = []
    y = 20.0
    for text in lines:
        box = BoundingBox(left=20.0, top=y, right=420.0, bottom=y + 22.0)
        words = [
            OcrWord(
                text=token,
                confidence=0.9,
                box=BoundingBox(
                    left=20.0, top=y, right=20.0 + 9.0 * len(token), bottom=y + 22.0
                ),
            )
            for token in text.split()
        ]
        ocr_lines.append(OcrLine(text=text, confidence=0.9, box=box, words=words))
        y += 34.0
    preprocess = {"candidate": candidate} if candidate else {}
    return OcrPage(
        page_number=0,
        width=800.0,
        height=1600.0,
        lines=ocr_lines,
        preprocess=preprocess,
    )


def _ocr_doc(
    lines: list[str], *, original_lines: list[str] | None = None
) -> OcrDocument:
    return OcrDocument(
        document_id="file:page:test",
        source_uri="page.png",
        engine="stub",
        engine_version="0.0.0",
        pages=[_ocr_page(lines, "threshold" if original_lines is not None else None)],
        original_pages=(
            [_ocr_page(original_lines, "original")]
            if original_lines is not None
            else None
        ),
    )


def _ingested(tmp_path: Path) -> IngestedDocument:
    img = tmp_path / "page.png"
    if not img.exists():
        img.write_bytes(b"fake")
    return IngestedDocument(
        document_id="file:page:test",
        source_path=img,
        source_sha256="0" * 64,
        kind="image",
        file_size_bytes=4,
        page_count=1,
        page_image_paths=(img,),
        page_sizes=((800.0, 1600.0),),
        warnings=(),
        ingest_duration_ms=1.0,
    )


class FakeVlmExtractor:
    name = "vlm_json"
    version = "0.1.0"
    requires_ocr = False

    def __init__(self, **fields):
        self.fields = fields

    def prompt_info(self):
        return {"prompt_version": "fake/1.0", "prompt_sha256": "abc"}

    def extract(self, ingested, ocr=None):
        doc = ExtractedDocument(
            document_id=ingested.document_id,
            document_type=DocumentType.RECEIPT,
            metadata=ExtractionMetadata(
                backend=self.name,
                backend_version=self.version,
                extra={
                    "prompt_version": "fake/1.0",
                    "prompt_sha256": "abc",
                    "model": {"model_id": "fake-vlm"},
                    "generation": {"device": "cpu"},
                },
            ),
            **self.fields,
        )
        return ExtractionOutput(document=doc, diagnostics={"parse": {"fenced": False}})


def _vlm_field(value: str) -> FieldValue[Decimal]:
    return FieldValue[Decimal].extracted(Decimal(value), raw_value=value, evidence=ve(value))


def test_fusion_extractor_agrees_and_validates_arithmetic(tmp_path: Path):
    lines = ["SHOP SDN BHD", "SUBTOTAL 37.70", "TAX 2.26", "TOTAL 39.96"]
    fake = FakeVlmExtractor(
        subtotal=_vlm_field("37.70"), tax=_vlm_field("2.26"), total=_vlm_field("39.96")
    )
    fusion = OcrVlmFusionExtractor(fake, ocr_extractor=DeterministicFinancialExtractor())
    out = fusion.extract(_ingested(tmp_path), _ocr_doc(lines))
    doc = out.document
    assert doc.subtotal.value == Decimal("37.70")
    assert doc.tax.value == Decimal("2.26")
    assert doc.total.value == Decimal("39.96")
    assert doc.metadata.backend == "ocr_vlm_fusion"
    assert out.diagnostics["fusion"]["total"]["outcome"] == "agree"
    validated = validate_extraction(doc, today=date(2026, 10, 16))
    assert validated.total.status is FieldStatus.VALIDATED
    assert validated.subtotal.status is FieldStatus.VALIDATED
    routed = route(
        view_from_document(validated, None),
        RoutingPolicy(
            field_thresholds={"default": 0.5},
            required_fields=("total",),
            require_evidence=True,
        ),
    )
    assert routed.decision.value == "auto_approve"


def test_fusion_extractor_conflict_goes_to_review(tmp_path: Path):
    lines = ["SHOP SDN BHD", "SUBTOTAL 37.70", "TAX 2.26", "TOTAL 39.96"]
    fake = FakeVlmExtractor(total=_vlm_field("45.00"))
    fusion = OcrVlmFusionExtractor(fake, config=FusionConfig())
    out = fusion.extract(
        _ingested(tmp_path), _ocr_doc(lines, original_lines=lines)
    )
    doc = out.document
    assert doc.total.status is FieldStatus.NEEDS_REVIEW
    assert doc.total.value == Decimal("39.96")
    assert IssueCodes.OCR_VLM_CONFLICT in {i.code for i in doc.validation_issues}
    validated = validate_extraction(doc, today=date(2026, 10, 16))
    assert validated.total.status is FieldStatus.NEEDS_REVIEW
    routed = route(
        view_from_document(validated, None),
        RoutingPolicy(
            field_thresholds={"default": 0.5},
            required_fields=("total",),
            require_evidence=True,
        ),
    )
    assert routed.decision.value == "human_review"
    assert routed.fields["total"].decision == "review"


def test_fusion_uses_supported_preprocessed_ocr_and_keeps_original_diagnostics(
    tmp_path: Path,
):
    lines = ["TOTAL 39.96"]
    original_lines = [
        "TOTAL 39.96",
        *[f"FILLER LINE {i}" for i in range(12)],
        "ZZZ_ORIGINAL_ONLY_MARKER",
    ]
    fusion = OcrVlmFusionExtractor(
        FakeVlmExtractor(total=_vlm_field("39.96"))
    )

    out = fusion.extract(
        _ingested(tmp_path), _ocr_doc(lines, original_lines=original_lines)
    )

    assert out.document.total.status is FieldStatus.EXTRACTED
    assert out.diagnostics["fusion"]["total"]["outcome"] == "agree"
    assert out.diagnostics["ocr_candidates"]["total"][0]["raw"] == "39.96"
    assert out.diagnostics["original_ocr_candidates"]["total"][0]["raw"] == "39.96"
    comparison = out.diagnostics["ocr_preprocess_comparison"]["total"]
    assert comparison["corroborated"] is True
    assert out.document.metadata.extra["ocr_original_line_count"] == len(original_lines)
    assert "original_ocr_lines" not in out.diagnostics
    evidence = out.diagnostics["original_ocr_evidence"]["total"]
    assert set(evidence) == {"locator", "confidence", "box"}
    assert evidence["locator"] == "p0:l0"
    assert evidence["confidence"] == 0.9
    assert evidence["box"] is not None
    assert "ZZZ_ORIGINAL_ONLY_MARKER" not in json.dumps(out.diagnostics)


def test_fusion_empty_original_ocr_does_not_support_vlm_only_value(tmp_path: Path):
    fusion = OcrVlmFusionExtractor(
        FakeVlmExtractor(total=_vlm_field("39.96"))
    )

    out = fusion.extract(
        _ingested(tmp_path), _ocr_doc([], original_lines=[])
    )

    assert out.document.total.status is FieldStatus.NEEDS_REVIEW
    assert out.document.total.evidence is not None
    assert out.document.total.evidence.evidence_found is False
    assert out.diagnostics["fusion"]["total"]["outcome"] == "vlm_only_unsupported"
    assert out.diagnostics["fusion"]["total"]["vlm_ocr_support"] is False


def test_fusion_does_not_trust_incorrect_preprocessed_ocr_candidate(tmp_path: Path):
    original_lines = ["TOTAL 39.96"]
    candidate_lines = ["TOTAL 99.00"]
    fusion = OcrVlmFusionExtractor(
        FakeVlmExtractor(total=_vlm_field("99.00"))
    )

    out = fusion.extract(
        _ingested(tmp_path),
        _ocr_doc(candidate_lines, original_lines=original_lines),
    )

    assert out.document.total.status is FieldStatus.NEEDS_REVIEW
    assert out.document.total.value == Decimal("99.00")
    assert out.document.total.evidence is not None
    assert out.document.total.evidence.review_reason == "preprocessed_ocr_unconfirmed"
    assert IssueCodes.OCR_PREPROCESS_UNCONFIRMED in {
        issue.code for issue in out.document.validation_issues
    }
    alternatives = {
        (item["source"], item["value"])
        for item in out.document.total.evidence.alternatives
    }
    assert ("ocr_preprocessed", "99.00") in alternatives
    assert ("ocr_original", "39.96") in alternatives
    assert out.diagnostics["fusion"]["total"]["outcome"] == "preprocessed_ocr_unconfirmed"
    routed = route(
        view_from_document(validate_extraction(out.document), None),
        make_routing_policy(),
    )
    assert routed.decision.value == "human_review"


def test_fusion_preserves_ambiguous_ocr_reason_when_preprocess_unconfirmed(
    tmp_path: Path,
):
    candidate_lines = ["TOTAL 12,34"]
    original_lines = ["TOTAL 39.96"]
    fusion = OcrVlmFusionExtractor(
        FakeVlmExtractor(total=missing_vlm())
    )

    out = fusion.extract(
        _ingested(tmp_path),
        _ocr_doc(candidate_lines, original_lines=original_lines),
    )

    assert out.document.total.status is FieldStatus.NEEDS_REVIEW
    assert out.document.total.value == Decimal("12.34")
    assert out.document.total.evidence is not None
    assert out.document.total.evidence.review_reason == "ambiguous_amount"
    issue_codes = {issue.code for issue in out.document.validation_issues}
    assert IssueCodes.AMBIGUOUS_AMOUNT in issue_codes
    assert IssueCodes.OCR_PREPROCESS_UNCONFIRMED in issue_codes
    decision = out.diagnostics["fusion"]["total"]
    assert decision["outcome"] == "ocr_only_ambiguous"
    assert decision["reason"] == "ambiguous_amount"
    routed = route(
        view_from_document(validate_extraction(out.document), None),
        make_routing_policy(),
    )
    assert routed.decision.value == "human_review"


def test_fusion_original_ocr_comparison_exception_uses_string_fallback(
    tmp_path: Path, monkeypatch
):
    original_lines = ["TOTAL 39.96"]
    candidate_lines = ["TOTAL 99.00"]
    fusion = OcrVlmFusionExtractor(
        FakeVlmExtractor(total=_vlm_field("99.00"))
    )

    def fail_comparison(*args, **kwargs):
        raise ValueError("unexpected comparison value")

    monkeypatch.setattr("app.extraction.fusion.values_match", fail_comparison)
    out = fusion.extract(
        _ingested(tmp_path),
        _ocr_doc(candidate_lines, original_lines=original_lines),
    )

    assert out.document.total.status is FieldStatus.NEEDS_REVIEW
    assert out.document.total.evidence is not None
    assert out.document.total.evidence.review_reason == "preprocessed_ocr_unconfirmed"
    assert IssueCodes.OCR_PREPROCESS_UNCONFIRMED in {
        issue.code for issue in out.document.validation_issues
    }
    assert out.diagnostics["fusion"]["total"]["outcome"] == "preprocessed_ocr_unconfirmed"


def test_fusion_extractor_vlm_only_value_routes_to_review(tmp_path: Path):
    lines = ["SHOP SDN BHD", "SUBTOTAL 37.70"]
    fake = FakeVlmExtractor(total=_vlm_field("39.96"))
    fusion = OcrVlmFusionExtractor(fake)
    out = fusion.extract(_ingested(tmp_path), _ocr_doc(lines))
    doc = out.document
    assert doc.total.status is FieldStatus.NEEDS_REVIEW
    assert doc.total.value == Decimal("39.96")
    assert doc.total.evidence is not None
    assert doc.total.evidence.review_reason == "evidence_not_found"
    assert IssueCodes.EVIDENCE_NOT_FOUND in {i.code for i in doc.validation_issues}
    validated = validate_extraction(doc)
    routed = route(
        view_from_document(validated, None),
        RoutingPolicy(
            field_thresholds={"default": 0.5},
            required_fields=("total",),
            require_evidence=True,
        ),
    )
    assert routed.decision.value == "human_review"


def test_registry_exposes_new_backends():
    ex = get_extractor("deterministic")
    assert isinstance(ex, DeterministicFinancialExtractor)
    fake = FakeVlmExtractor(total=_vlm_field("1.00"))
    fusion = get_extractor("ocr_vlm_fusion", vlm_extractor=fake)
    assert isinstance(fusion, OcrVlmFusionExtractor)
    try:
        get_extractor("nope")
    except ValueError as e:
        assert "unknown extractor" in str(e)
    else:  # pragma: no cover
        raise AssertionError("unknown extractor should raise")


def test_api_service_processes_with_deterministic_backend(tmp_path: Path):
    from tests.conftest import RECEIPT_LINES, StubOcrEngine, make_text_image

    img = make_text_image(tmp_path / "receipt.png", RECEIPT_LINES)
    config = PipelineConfig(
        ocr_engine=StubOcrEngine(pages=[[(ln, 0.95) for ln in RECEIPT_LINES]]),
        extractor=DeterministicFinancialExtractor(),
        today=date(2026, 10, 16),
    )
    from app.api.service import DocketService, ServiceConfig

    service = DocketService(
        ServiceConfig(
            db_path=tmp_path / "jobs.sqlite",
            uploads_dir=tmp_path / "uploads",
            work_dir=tmp_path / "work",
            pipeline=config,
        )
    )
    job = service.submit(img.read_bytes(), "receipt.png")
    result = service.process_job(job["job_id"])
    assert result["status"] == "completed"
    extraction = service.get_extraction(result["document_id"])
    assert extraction["extraction"]["metadata"]["backend"] == "deterministic"
    assert extraction["extraction"]["total"]["value"] == "39.96"

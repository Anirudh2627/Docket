"""Evidence-aware OCR + VLM fusion.

Fusion never simply appends OCR and VLM output. For each field it compares
the deterministic OCR candidate with the VLM candidate, checks whether the
VLM value is supported by OCR evidence, preserves alternatives, and decides
whether the result is eligible for validation or must go to human review.

Rules implemented (matching the Sprint 7 fusion table):

- OCR and VLM agree with evidence -> use the OCR value and evidence; eligible
  for validation.
- OCR and VLM disagree -> ``NEEDS_REVIEW`` with ``ocr_vlm_conflict``; both
  candidates are preserved as alternatives.
- VLM value has no supporting OCR evidence -> ``NEEDS_REVIEW`` with
  ``evidence_not_found`` and ``evidence_found=False``.
- A VLM value that appears in OCR text but has no accepted OCR field
  candidate is still unverified -> ``NEEDS_REVIEW`` with
  ``vlm_only_unverified``.
- OCR candidate is ambiguous -> keep the OCR ``NEEDS_REVIEW`` status.
- Only OCR has a supported candidate -> use the existing OCR policy
  (``EXTRACTED``; validation decides promotion).
- Only VLM has a candidate -> never trusted automatically; ``NEEDS_REVIEW``.
- Both fail -> ``MISSING`` or ``EXTRACTED_INVALID``, never a hallucination.

OCR matching is supporting evidence, not proof that a VLM value is correct.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from decimal import Decimal
from typing import Any

from app.common.contracts import (
    FIELD_NAMES,
    ExtractedDocument,
    ExtractionMetadata,
    FieldEvidence,
    FieldStatus,
    FieldValue,
    IssueCodes,
    IssueSeverity,
    ValidationIssue,
)
from app.evaluation.normalizers import values_match
from app.extraction.base import ExtractionBackend, ExtractionOutput
from app.extraction.deterministic import DeterministicFinancialExtractor
from app.extraction.vlm.ocr_assisted import (
    OcrLineRef,
    check_field_assignment,
    normalize_evidence,
)
from app.ingestion.documents import IngestedDocument
from app.ingestion.ocr.base import OcrDocument

__all__ = ["FusionConfig", "OcrVlmFusionExtractor", "fuse_values"]

_VALUE_STATUSES = (FieldStatus.EXTRACTED, FieldStatus.VALIDATED, FieldStatus.NEEDS_REVIEW)


@dataclass(frozen=True)
class FusionConfig:
    #: Include VLM validation issues in the fused document.
    carry_vlm_issues: bool = True
    #: Include OCR validation issues in the fused document.
    carry_ocr_issues: bool = True
    #: Maximum alternatives preserved per field.
    max_alternatives: int = 6


@dataclass
class FusionDecision:
    field: str
    outcome: str
    ocr_value: str | None = None
    vlm_value: str | None = None
    vlm_ocr_support: bool | None = None
    reason: str | None = None


def _has_value(fv: FieldValue[Any] | None) -> bool:
    return (
        fv is not None
        and fv.status in _VALUE_STATUSES
        and fv.value is not None
    )


def _values_equal(field_name: str, left: Any, right: Any) -> bool:
    """Compare values with the conservative string fallback used in fusion."""
    try:
        return bool(values_match(field_name, left, right))
    except Exception:
        return str(left) == str(right)


def _refs(ocr: OcrDocument) -> list[OcrLineRef]:
    out: list[OcrLineRef] = []
    for page_number, idx, line in ocr.iter_lines():
        text = line.text.strip()
        if not text:
            continue
        out.append(
            OcrLineRef(
                locator=f"p{page_number}:l{idx}",
                page=page_number,
                idx=idx,
                text=text,
                lowered=text.casefold(),
                confidence=line.confidence,
                box=line.box,
            )
        )
    return out


def _support_diagnostics(ref: OcrLineRef) -> dict[str, Any]:
    """Field-level evidence metadata; never includes full OCR line text."""
    return {
        "locator": ref.locator,
        "confidence": ref.confidence,
        "box": ref.box.model_dump() if ref.box is not None else None,
    }


def _vlm_support(
    refs: list[OcrLineRef], field_name: str, fv: FieldValue[Any]
) -> OcrLineRef | None:
    """Return an OCR line that supports a VLM value, or None."""
    forms: list[str] = []
    if fv.raw_value:
        forms.append(str(fv.raw_value))
    if fv.value is not None:
        forms.append(str(fv.value))
    if isinstance(fv.value, Decimal):
        # OCR text may print thousands separators; allow the integer digits.
        forms.append(str(fv.value).replace(".", ""))
    for form in dict.fromkeys(forms):
        norm = normalize_evidence(form)
        if not norm:
            continue
        for ref in refs:
            if norm not in normalize_evidence(ref.text):
                continue
            problem = check_field_assignment(field_name, fv.value, ref)
            if problem is None:
                return ref
    return None


def _alt(
    value: Any, raw: str | None, source: str, locator: str | None, score: Any = None
) -> dict[str, Any]:
    return {
        "value": str(value) if value is not None else None,
        "raw": raw,
        "source": source,
        "locator": locator,
        "score": score,
    }


def _merge_alternatives(
    *groups: list[dict[str, Any]], limit: int = 6
) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    seen: set[tuple[Any, ...]] = set()
    for group in groups:
        for item in group:
            key = (
                item.get("source"),
                item.get("value"),
                item.get("raw"),
                item.get("locator"),
            )
            if key in seen:
                continue
            seen.add(key)
            out.append(item)
            if len(out) >= limit:
                return out
    return out


def fuse_values(
    field_name: str,
    ocr_fv: FieldValue[Any],
    vlm_fv: FieldValue[Any],
    refs: list[OcrLineRef],
    *,
    config: FusionConfig | None = None,
) -> tuple[FieldValue[Any], FusionDecision, list[ValidationIssue]]:
    """Fuse one field. Returns ``(field_value, decision, new_issues)``."""
    config = config or FusionConfig()
    issues: list[ValidationIssue] = []
    ocr_has = _has_value(ocr_fv)
    vlm_has = _has_value(vlm_fv)
    ocr_ev = ocr_fv.evidence
    vlm_ev = vlm_fv.evidence
    ocr_alt = list(ocr_ev.alternatives) if ocr_ev else []
    vlm_alt = list(vlm_ev.alternatives) if vlm_ev else []

    def ocr_alt_entry() -> dict[str, Any]:
        return _alt(
            ocr_fv.value,
            ocr_fv.raw_value,
            ocr_ev.source_type if ocr_ev and ocr_ev.source_type else "ocr",
            ocr_ev.locator if ocr_ev else None,
        )

    def vlm_alt_entry() -> dict[str, Any]:
        return _alt(
            vlm_fv.value,
            vlm_fv.raw_value,
            vlm_ev.source_type if vlm_ev and vlm_ev.source_type else "vlm",
            vlm_ev.locator if vlm_ev else None,
        )

    # Both candidates exist: compare normalized values.
    if ocr_has and vlm_has:
        same = _values_equal(field_name, ocr_fv.value, vlm_fv.value)
        if same:
            # Agreement. OCR is the primary evidence source (it has a
            # bounding box and OCR confidence); VLM is preserved as an
            # agreeing alternative.
            support = ocr_ev is None or ocr_ev.evidence_found is not False
            ocr_flagged = (
                ocr_fv.status is FieldStatus.NEEDS_REVIEW
                or (ocr_ev is not None and bool(ocr_ev.review_reason))
            )
            if ocr_flagged:
                reason = (
                    ocr_ev.review_reason
                    if ocr_ev and ocr_ev.review_reason
                    else "ocr_candidate_ambiguous"
                )
                evidence = (
                    ocr_ev.model_copy(
                        update={
                            "alternatives": _merge_alternatives(
                                ocr_alt, [vlm_alt_entry()], limit=config.max_alternatives
                            ),
                            "review_reason": reason,
                        }
                    )
                    if ocr_ev is not None
                    else FieldEvidence(
                        method="ocr_vlm_fusion",
                        source_type="deterministic",
                        evidence_found=True,
                        review_reason=reason,
                    )
                )
                return (
                    FieldValue.needs_review(
                        value=ocr_fv.value, raw_value=ocr_fv.raw_value, evidence=evidence
                    ),
                    FusionDecision(
                        field=field_name,
                        outcome="agree_but_ocr_ambiguous",
                        ocr_value=str(ocr_fv.value),
                        vlm_value=str(vlm_fv.value),
                        vlm_ocr_support=True,
                        reason=reason,
                    ),
                    issues,
                )
            if not support:
                reason = "ocr_evidence_not_grounded"
                evidence = (
                    ocr_ev.model_copy(update={"review_reason": reason})
                    if ocr_ev is not None
                    else FieldEvidence(
                        method="ocr_vlm_fusion",
                        source_type="deterministic",
                        evidence_found=False,
                        review_reason=reason,
                    )
                )
                issues.append(
                    ValidationIssue(
                        field=field_name,
                        code=IssueCodes.EVIDENCE_NOT_FOUND,
                        message=f"OCR evidence for {field_name} is not grounded",
                        severity=IssueSeverity.WARNING,
                    )
                )
                return (
                    FieldValue.needs_review(
                        value=ocr_fv.value, raw_value=ocr_fv.raw_value, evidence=evidence
                    ),
                    FusionDecision(
                        field=field_name,
                        outcome="agree_ocr_unsupported",
                        ocr_value=str(ocr_fv.value),
                        vlm_value=str(vlm_fv.value),
                        vlm_ocr_support=True,
                        reason=reason,
                    ),
                    issues,
                )
            evidence = (
                ocr_ev.model_copy(
                    update={
                        "alternatives": _merge_alternatives(
                            ocr_alt, [vlm_alt_entry()], limit=config.max_alternatives
                        ),
                        "review_reason": None,
                    }
                )
                if ocr_ev is not None
                else FieldEvidence(
                    method="ocr_vlm_fusion",
                    source_type="deterministic",
                    evidence_found=True,
                )
            )
            return (
                FieldValue.extracted(
                    ocr_fv.value, raw_value=ocr_fv.raw_value, evidence=evidence
                ),
                FusionDecision(
                    field=field_name,
                    outcome="agree",
                    ocr_value=str(ocr_fv.value),
                    vlm_value=str(vlm_fv.value),
                    vlm_ocr_support=True,
                ),
                issues,
            )

        reason = "ocr_vlm_conflict"
        issues.append(
            ValidationIssue(
                field=field_name,
                code=IssueCodes.OCR_VLM_CONFLICT,
                message=(
                    f"OCR gives {ocr_fv.value!r} but VLM gives {vlm_fv.value!r} "
                    f"for {field_name}; both candidates preserved for human review"
                ),
                severity=IssueSeverity.WARNING,
            )
        )
        alternatives = _merge_alternatives(
            ocr_alt,
            [vlm_alt_entry()],
            vlm_alt,
            limit=config.max_alternatives,
        )
        evidence = (
            ocr_ev.model_copy(
                update={"alternatives": alternatives, "review_reason": reason}
            )
            if ocr_ev is not None
            else FieldEvidence(
                method="ocr_vlm_fusion",
                source_type="deterministic",
                evidence_found=True,
                alternatives=alternatives,
                review_reason=reason,
            )
        )
        return (
            FieldValue.needs_review(
                value=ocr_fv.value, raw_value=ocr_fv.raw_value, evidence=evidence
            ),
            FusionDecision(
                field=field_name,
                outcome="conflict",
                ocr_value=str(ocr_fv.value),
                vlm_value=str(vlm_fv.value),
                vlm_ocr_support=None,
                reason=reason,
            ),
            issues,
        )

    # Only OCR has a candidate.
    if ocr_has:
        if ocr_fv.status is FieldStatus.NEEDS_REVIEW:
            reason = (
                ocr_ev.review_reason
                if ocr_ev and ocr_ev.review_reason
                else "ocr_candidate_ambiguous"
            )
            return (
                ocr_fv.model_copy(
                    update={
                        "evidence": ocr_ev.model_copy(update={"review_reason": reason})
                        if ocr_ev is not None
                        else FieldEvidence(
                            method="ocr_vlm_fusion",
                            source_type="deterministic",
                            evidence_found=True,
                            review_reason=reason,
                        )
                    }
                ),
                FusionDecision(
                    field=field_name,
                    outcome="ocr_only_ambiguous",
                    ocr_value=str(ocr_fv.value),
                    reason=reason,
                ),
                issues,
            )
        if ocr_ev is not None and ocr_ev.evidence_found is False:
            reason = "ocr_evidence_not_grounded"
            issues.append(
                ValidationIssue(
                    field=field_name,
                    code=IssueCodes.EVIDENCE_NOT_FOUND,
                    message=f"OCR evidence for {field_name} is not grounded",
                    severity=IssueSeverity.WARNING,
                )
            )
            return (
                FieldValue.needs_review(
                    value=ocr_fv.value,
                    raw_value=ocr_fv.raw_value,
                    evidence=ocr_ev.model_copy(update={"review_reason": reason}),
                ),
                FusionDecision(
                    field=field_name,
                    outcome="ocr_only_unsupported",
                    ocr_value=str(ocr_fv.value),
                    reason=reason,
                ),
                issues,
            )
        return (
            FieldValue.extracted(
                ocr_fv.value, raw_value=ocr_fv.raw_value, evidence=ocr_ev
            ),
            FusionDecision(
                field=field_name,
                outcome="ocr_only",
                ocr_value=str(ocr_fv.value),
            ),
            issues,
        )

    # Only the VLM has a candidate. Never trusted automatically.
    if vlm_has:
        support = _vlm_support(refs, field_name, vlm_fv)
        supported = support is not None
        if supported:
            reason = "vlm_only_unverified"
            issues.append(
                ValidationIssue(
                    field=field_name,
                    code=IssueCodes.VLM_ONLY_UNVERIFIED,
                    message=(
                        f"VLM value {vlm_fv.value!r} for {field_name} appears in OCR "
                        f"line {support.locator!r} but no OCR field candidate was "
                        "accepted; kept unverified for human review"
                    ),
                    severity=IssueSeverity.WARNING,
                )
            )
        else:
            reason = "evidence_not_found"
            issues.append(
                ValidationIssue(
                    field=field_name,
                    code=IssueCodes.EVIDENCE_NOT_FOUND,
                    message=(
                        f"VLM value {vlm_fv.value!r} for {field_name} has no supporting "
                        "OCR evidence; kept unverified for human review"
                    ),
                    severity=IssueSeverity.WARNING,
                )
            )
        alternatives = _merge_alternatives(
            [vlm_alt_entry()], vlm_alt, limit=config.max_alternatives
        )
        base_source = (
            vlm_ev.source_type
            if vlm_ev is not None and vlm_ev.source_type
            else "vlm"
        )
        source_text = (
            support.text
            if support is not None
            else (vlm_ev.source_text if vlm_ev else None)
        )
        locator = (
            support.locator
            if support is not None
            else (vlm_ev.locator if vlm_ev else f"vlm:{field_name}")
        )
        evidence = FieldEvidence(
            method="ocr_vlm_fusion",
            source_text=source_text,
            locator=locator,
            source_type=base_source,
            evidence_found=supported,
            ocr_confidence=support.confidence if support is not None else None,
            bounding_boxes=[support.box] if support is not None and support.box else [],
            alternatives=alternatives,
            review_reason=reason,
        )
        return (
            FieldValue.needs_review(
                value=vlm_fv.value, raw_value=vlm_fv.raw_value, evidence=evidence
            ),
            FusionDecision(
                field=field_name,
                outcome="vlm_only_unverified" if supported else "vlm_only_unsupported",
                vlm_value=str(vlm_fv.value),
                # Textual evidence is not an accepted OCR field candidate.
                vlm_ocr_support=False,
                reason=reason,
            ),
            issues,
        )

    # Neither produced a value. Preserve invalid raw text honestly.
    for candidate_fv, source in ((ocr_fv, "deterministic"), (vlm_fv, "vlm")):
        if candidate_fv.status is FieldStatus.EXTRACTED_INVALID and candidate_fv.raw_value:
            ev = candidate_fv.evidence
            return (
                FieldValue.invalid(
                    candidate_fv.raw_value,
                    evidence=ev.model_copy(update={"review_reason": "invalid_value"})
                    if ev is not None
                    else FieldEvidence(
                        method="ocr_vlm_fusion",
                        source_type=source,  # type: ignore[arg-type]
                        evidence_found=None,
                        review_reason="invalid_value",
                    ),
                ),
                FusionDecision(
                    field=field_name,
                    outcome="invalid",
                    reason=f"{source}_invalid",
                ),
                issues,
            )
    return (
        FieldValue.missing(),
        FusionDecision(field=field_name, outcome="missing"),
        issues,
    )


class OcrVlmFusionExtractor(ExtractionBackend):
    """Fuse OCR selected from preprocessing candidates with image-native VLM output."""

    name = "ocr_vlm_fusion"
    version = "0.1.0"
    requires_ocr = True

    def __init__(
        self,
        vlm_extractor: ExtractionBackend,
        ocr_extractor: ExtractionBackend | None = None,
        config: FusionConfig | None = None,
    ) -> None:
        if vlm_extractor is None:
            raise ValueError(
                "ocr_vlm_fusion requires a vlm_extractor (for example "
                "VlmJsonExtractor with a preset config)"
            )
        self.vlm_extractor = vlm_extractor
        self.ocr_extractor = ocr_extractor or DeterministicFinancialExtractor()
        self.config = config or FusionConfig()

    def prompt_info(self) -> dict[str, str]:
        if hasattr(self.vlm_extractor, "prompt_info"):
            return self.vlm_extractor.prompt_info()  # type: ignore[no-any-return]
        return {}

    def extract(
        self, ingested: IngestedDocument, ocr: OcrDocument | None
    ) -> ExtractionOutput:
        if ocr is None:
            raise ValueError(f"{self.name} requires an OCR document")
        t0 = time.perf_counter()
        ocr_output = self.ocr_extractor.extract(ingested, ocr)
        original_ocr = (
            ocr.model_copy(update={"pages": ocr.original_pages, "original_pages": None})
            if ocr.original_pages is not None
            else None
        )
        original_ocr_output = (
            self.ocr_extractor.extract(ingested, original_ocr)
            if original_ocr is not None
            else None
        )
        vlm_output = self.vlm_extractor.extract(ingested, ocr)
        ocr_doc = ocr_output.document
        vlm_doc = vlm_output.document
        refs = _refs(ocr)
        original_refs = _refs(original_ocr) if original_ocr is not None else []

        issues: list[ValidationIssue] = []
        if self.config.carry_ocr_issues:
            issues.extend(ocr_doc.validation_issues)
        if self.config.carry_vlm_issues:
            issues.extend(vlm_doc.validation_issues)
        # Deduplicate carried issues (same field/code/message).
        seen = {(i.field, i.code, i.message) for i in issues}

        def add_issue(issue: ValidationIssue) -> None:
            key = (issue.field, issue.code, issue.message)
            if key not in seen:
                seen.add(key)
                issues.append(issue)

        fields: dict[str, FieldValue[Any]] = {}
        decisions: dict[str, dict[str, Any]] = {}
        conflicts = 0
        unsupported = 0
        unverified_only = 0
        preprocess_comparison: dict[str, dict[str, Any]] = {}
        original_ocr_evidence: dict[str, dict[str, Any]] = {}
        for name in FIELD_NAMES:
            if name == "line_items":
                fields[name] = getattr(ocr_doc, name)
                continue
            ocr_fv: FieldValue[Any] = getattr(ocr_doc, name)
            vlm_fv: FieldValue[Any] = getattr(vlm_doc, name)
            fused, decision, new_issues = fuse_values(
                name, ocr_fv, vlm_fv, refs, config=self.config
            )
            if original_ocr_output is not None:
                original_fv: FieldValue[Any] = getattr(
                    original_ocr_output.document, name
                )
                original_support = (
                    _vlm_support(original_refs, name, ocr_fv)
                    if _has_value(ocr_fv)
                    else None
                )
                if original_support is not None:
                    original_ocr_evidence[name] = _support_diagnostics(original_support)
                same_value = (
                    _has_value(original_fv)
                    and _has_value(ocr_fv)
                    and _values_equal(name, ocr_fv.value, original_fv.value)
                )
                original_flagged = (
                    original_fv.status is FieldStatus.NEEDS_REVIEW
                    or (
                        original_fv.evidence is not None
                        and bool(original_fv.evidence.review_reason)
                    )
                )
                corroborated = (
                    same_value and not original_flagged and original_support is not None
                )
                preprocess_comparison[name] = {
                    "preprocessed_value": (
                        str(ocr_fv.value) if _has_value(ocr_fv) else None
                    ),
                    "original_value": (
                        str(original_fv.value) if _has_value(original_fv) else None
                    ),
                    "original_ocr_support": original_support is not None,
                    "original_candidate_flagged": original_flagged,
                    "corroborated": corroborated,
                }
                if _has_value(ocr_fv) and not corroborated:
                    reason = "preprocessed_ocr_unconfirmed"
                    original_value = (
                        str(original_fv.value) if _has_value(original_fv) else None
                    )
                    if original_value is None:
                        reason_detail = "has no confirming original OCR candidate"
                    elif not same_value:
                        reason_detail = (
                            f"differs from original OCR candidate {original_value!r}"
                        )
                    elif original_flagged:
                        reason_detail = (
                            "matches the original OCR value, but that candidate is "
                            "already flagged for review"
                        )
                    else:
                        reason_detail = (
                            "matches the original OCR value but lacks strict original "
                            "OCR evidence"
                        )
                    new_issues.append(
                        ValidationIssue(
                            field=name,
                            code=IssueCodes.OCR_PREPROCESS_UNCONFIRMED,
                            message=(
                                f"Preprocessed OCR candidate {ocr_fv.value!r} for {name} "
                                + reason_detail
                                + "; kept for human review"
                            ),
                            severity=IssueSeverity.WARNING,
                        )
                    )
                    evidence = fused.evidence or FieldEvidence(
                        method="ocr_vlm_fusion",
                        source_type="deterministic",
                        evidence_found=True,
                    )
                    candidate_alternatives = [
                        _alt(
                            ocr_fv.value,
                            ocr_fv.raw_value,
                            "ocr_preprocessed",
                            ocr_fv.evidence.locator if ocr_fv.evidence else None,
                        )
                    ]
                    if _has_value(original_fv):
                        candidate_alternatives.append(
                            _alt(
                                original_fv.value,
                                original_fv.raw_value,
                                "ocr_original",
                                (
                                    original_fv.evidence.locator
                                    if original_fv.evidence
                                    else None
                                ),
                            )
                        )
                    existing_reason = evidence.review_reason or decision.reason
                    ambiguous_outcome = decision.outcome in (
                        "agree_but_ocr_ambiguous",
                        "ocr_only_ambiguous",
                    )
                    fused = FieldValue.needs_review(
                        value=fused.value,
                        raw_value=fused.raw_value,
                        evidence=evidence.model_copy(
                            update={
                                "alternatives": _merge_alternatives(
                                    candidate_alternatives,
                                    list(evidence.alternatives),
                                    limit=self.config.max_alternatives,
                                ),
                                "review_reason": existing_reason or reason,
                            }
                        ),
                    )
                    if (
                        decision.outcome != "conflict"
                        and not ambiguous_outcome
                        and existing_reason is None
                    ):
                        decision.outcome = reason
                        decision.reason = reason
            for issue in new_issues:
                add_issue(issue)
            fields[name] = fused
            decisions[name] = {
                "outcome": decision.outcome,
                "ocr_value": decision.ocr_value,
                "vlm_value": decision.vlm_value,
                "vlm_ocr_support": decision.vlm_ocr_support,
                "reason": decision.reason,
            }
            if decision.outcome == "conflict":
                conflicts += 1
            if decision.outcome in ("vlm_only_unsupported", "vlm_only_unverified"):
                unverified_only += 1
            if decision.outcome == "vlm_only_unsupported":
                unsupported += 1

        duration_ms = (time.perf_counter() - t0) * 1000
        vlm_meta = vlm_doc.metadata.extra
        doc = ExtractedDocument(
            document_id=ingested.document_id,
            document_type=ocr_doc.document_type,
            validation_issues=issues,
            metadata=ExtractionMetadata(
                backend=self.name,
                backend_version=self.version,
                is_ground_truth=False,
                source_uris=[
                    str(ingested.source_path),
                    *map(str, ingested.page_image_paths),
                ],
                duration_ms=duration_ms,
                extra={
                    "ocr_backend": ocr_doc.metadata.backend,
                    "ocr_backend_version": ocr_doc.metadata.backend_version,
                    "vlm_backend": vlm_doc.metadata.backend,
                    "vlm_backend_version": vlm_doc.metadata.backend_version,
                    "model": vlm_meta.get("model"),
                    "prompt_version": vlm_meta.get("prompt_version"),
                    "prompt_sha256": vlm_meta.get("prompt_sha256"),
                    "generation": vlm_meta.get("generation"),
                    "fusion": decisions,
                    "fusion_counts": {
                        "conflicts": conflicts,
                        "vlm_only_unverified": unverified_only,
                        "vlm_only_unsupported": unsupported,
                    },
                    "ocr_preprocess_comparison": preprocess_comparison,
                    "ocr_engine": ocr.engine,
                    "ocr_engine_version": ocr.engine_version,
                    "ocr_line_count": ocr.line_count,
                    "ocr_original_line_count": (
                        original_ocr.line_count if original_ocr is not None else None
                    ),
                    "ocr_selected_candidates": [
                        page.preprocess.get("candidate") for page in ocr.pages
                    ],
                    "extraction_duration_ms": round(duration_ms, 1),
                    "document_type_note": (
                        "document_type is inherited from the OCR extractor, not a classification"
                    ),
                },
            ),
            **fields,
        )
        diagnostics = {
            "fusion": decisions,
            "fusion_counts": {
                "conflicts": conflicts,
                "vlm_only_unverified": unverified_only,
                "vlm_only_unsupported": unsupported,
            },
            "ocr_candidates": ocr_output.diagnostics.get("candidates"),
            "original_ocr_candidates": (
                original_ocr_output.diagnostics.get("candidates")
                if original_ocr_output is not None
                else None
            ),
            "original_ocr_evidence": original_ocr_evidence,
            "ocr_preprocess_comparison": preprocess_comparison,
            "vlm_parse": vlm_output.diagnostics.get("parse"),
            "vlm_raw_output": vlm_output.diagnostics.get("raw_output"),
            "extraction_duration_ms": round(duration_ms, 1),
        }
        return ExtractionOutput(document=doc, diagnostics=diagnostics)

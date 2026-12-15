"""OCR-assisted VLM extraction with field-level evidence grounding.

Approach C combines the two baselines instead of replacing one with the other:

1. OCR runs first (the pipeline's normal OCR stage).
2. A small, field-relevant subset of OCR lines is selected (per-field keyword
   and structure rules) and passed to the VLM together with the original
   document image. The whole OCR output is never pasted into the prompt.
3. The VLM must return ``{"value": ..., "evidence": ...}`` for every schema
   field and is told to use ``null`` when a field is not printed.
4. Every returned value is grounded independently: the claimed evidence (or
   the value itself) must be found in the actual OCR lines. A value that the
   model asserts without OCR support is kept as an UNCERTAIN candidate
   (``NEEDS_REVIEW``) with ``evidence_found=False``; it is never silently
   presented as a verified extraction and never replaced by a fabricated
   value.
5. Field-assignment guards reject known failure modes (line-item text in
   supplier_name/address, dates or product descriptions as receipt number,
   copied total used as subtotal/tax, guessed currency).
6. A deterministic OCR baseline (rule_based) is run on the same OCR. When
   OCR and the VLM both produce a value for a field and they disagree, the
   field is marked ``NEEDS_REVIEW`` with an ``ocr_vlm_conflict`` issue.

The model confidence signal (``mean_token_logprob``) is still recorded only
as a raw generation signal. It is never treated as a calibrated correctness
probability.
"""

from __future__ import annotations

import json
import re
import time
import unicodedata
from dataclasses import dataclass
from decimal import Decimal
from typing import Any

from app.common.contracts import (
    BoundingBox,
    ExtractedDocument,
    ExtractionMetadata,
    FieldEvidence,
    FieldStatus,
    FieldValue,
    IssueCodes,
    IssueSeverity,
    ValidationIssue,
)
from app.common.normalization import (
    MoneyParsePolicy,
    normalize_currency,
    normalize_whitespace,
    parse_date,
    parse_money,
)
from app.evaluation.normalizers import values_match
from app.extraction.base import ExtractionBackend, ExtractionOutput
from app.extraction.rule_based import (
    _ADDRESS_HINT_RE,
    _AMOUNT_TOKEN_RE,
    _CURRENCY_LINE_RE,
    _DATE_KEYWORD_RE,
    _DATE_SHAPE_RE,
    _HASH_NO_RE,
    _POSTCODE_RE,
    _RECEIPT_NO_RE,
    _SUBTOTAL_RE,
    _TAX_RE,
    _TOTAL_PLAIN_RE,
    _TOTAL_STRONG_RE,
    RuleBasedExtractor,
)
from app.extraction.vlm.backend import HuggingFaceVlm, VlmConfig, VlmModel
from app.extraction.vlm.parsing import (
    VlmOutputParseError,
    extract_json_object,
    parse_field,
)
from app.extraction.vlm.prompts import (
    EXTRACTION_FIELDS,
    OCR_ASSISTED_PROMPT_VERSION,
    build_ocr_assisted_prompt,
    prompt_sha256,
)
from app.ingestion.documents import IngestedDocument
from app.ingestion.ocr.base import OcrDocument

__all__ = [
    "OcrLineRef",
    "VlmOcrAssistedExtractor",
    "check_field_assignment",
    "locate_evidence",
    "normalize_evidence",
]

_LINE_ITEM_RE = re.compile(r"^\s*\d+\s*(?:[x*×])\s+\S", re.IGNORECASE)
_LINE_ITEM_VALUE_RE = re.compile(r"\b\d+\s*[x*×]\s+[A-Za-z]", re.IGNORECASE)
_MAX_EVIDENCE_LINES = 24


@dataclass(frozen=True)
class OcrLineRef:
    """One OCR line with a stable locator, for evidence lookup."""

    locator: str
    page: int
    idx: int
    text: str
    lowered: str
    confidence: float | None
    box: BoundingBox | None


def normalize_evidence(text: str | None) -> str:
    """Casefold + NFKC + whitespace collapse for substring evidence checks."""
    if not text:
        return ""
    norm = unicodedata.normalize("NFKC", str(text)).casefold()
    return re.sub(r"\s+", " ", norm).strip()


def _has_digit(text: str) -> bool:
    return any(ch.isdigit() for ch in text)


def _collect_ocr_refs(ocr: OcrDocument) -> list[OcrLineRef]:
    refs: list[OcrLineRef] = []
    for page_number, idx, line in ocr.iter_lines():
        text = normalize_whitespace(line.text)
        if not text:
            continue
        refs.append(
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
    return refs


def _amounts_on_line(ref: OcrLineRef) -> list[Decimal]:
    out: list[Decimal] = []
    for m in _AMOUNT_TOKEN_RE.finditer(ref.lowered):
        end = m.end()
        if end < len(ref.lowered) and ref.lowered[end] == "%":
            continue
        raw = ref.text[m.start() : end]
        res = parse_money(raw, policy=MoneyParsePolicy())
        if res.ok:
            out.append(res.amount)
    return out


def _keyword_ok(field: str, line: str) -> bool:
    if field == "total":
        return bool(
            (_TOTAL_STRONG_RE.search(line) or _TOTAL_PLAIN_RE.search(line))
            and not _SUBTOTAL_RE.search(line)
        )
    if field == "subtotal":
        return bool(_SUBTOTAL_RE.search(line))
    if field == "tax":
        return bool(_TAX_RE.search(line))
    return False


def check_field_assignment(
    field: str, value: Any, ref: OcrLineRef
) -> str | None:
    """Return a reason when ``value`` is not plausibly assigned to ``field``.

    These are deterministic structural guards for the failure modes seen in
    the image-only VLM baseline. They never edit the value.
    """
    line = ref.lowered
    text = "" if value is None else str(value)

    if field in ("supplier_name", "supplier_address"):
        if _LINE_ITEM_RE.match(line) or _LINE_ITEM_VALUE_RE.search(text):
            return "line_item_text_assigned_to_text_field"
        if not any(ch.isalpha() for ch in text):
            return "value_has_no_letters"
        if field == "supplier_address":
            if (
                _DATE_KEYWORD_RE.search(line)
                or _DATE_SHAPE_RE.search(line)
                or _RECEIPT_NO_RE.search(line)
                or _HASH_NO_RE.search(line)
            ):
                return "non_address_line_matched"
            has_address_hint = bool(_ADDRESS_HINT_RE.search(line)) or (
                bool(_POSTCODE_RE.search(ref.text))
                and ("," in ref.text or len(ref.text) >= 12)
            )
            if not has_address_hint:
                return "text_has_no_address_hint"
        return None

    if field == "invoice_or_receipt_number":
        if not _has_digit(text):
            return "number_has_no_digit"
        if _DATE_SHAPE_RE.search(text) or parse_date(text).ok:
            return "value_is_a_date"
        if _LINE_ITEM_RE.match(line) or _LINE_ITEM_VALUE_RE.search(text):
            return "line_item_text_assigned_to_number"
        has_number_label = bool(
            _RECEIPT_NO_RE.search(line)
            or _HASH_NO_RE.search(line)
            or re.search(r"\b(?:no\.?|number|num)\b", line)
        )
        if not has_number_label:
            return "matched_line_has_no_number_label"
        return None

    if field == "document_date":
        if not _DATE_SHAPE_RE.search(line):
            return "matched_line_has_no_date"
        return None

    if field == "currency":
        code = str(value).upper()
        for m in _CURRENCY_LINE_RE.finditer(line):
            token = ref.text[m.start() : m.end()]
            res = normalize_currency(token)
            if res.ok and not res.ambiguous and res.code == code:
                return None
        return "currency_token_not_matched"

    if field in ("subtotal", "tax", "total"):
        if not _keyword_ok(field, line):
            return "matched_line_has_no_field_label"
        if isinstance(value, Decimal) and value not in _amounts_on_line(ref):
            return "value_not_on_matched_line"
        return None

    return None


@dataclass
class _Match:
    ref: OcrLineRef
    basis: str  # "model_evidence" | "value_located_in_ocr"
    evidence_text: str


def locate_evidence(
    refs: list[OcrLineRef],
    field: str,
    value: Any,
    raw_value: str | None,
    claimed_evidence: str | None,
) -> tuple[_Match | None, str | None]:
    """Find which OCR line supports ``value``.

    First the model-claimed evidence is searched for as a real substring of
    OCR lines. If that fails, the value itself is searched. A line that passes
    the field-assignment guard is preferred. Returns ``(match, problem)``:
    ``match`` is the OCR line that contains the evidence/value (even when the
    assignment guard rejects it), and ``problem`` is the rejection reason when
    no candidate line passed the guard.
    """
    norm_evidence = normalize_evidence(claimed_evidence)
    candidates: list[tuple[str, list[OcrLineRef], str]] = []
    if norm_evidence:
        hits = [r for r in refs if norm_evidence in normalize_evidence(r.text)]
        candidates.append(("model_evidence", hits, claimed_evidence or ""))
    value_forms: list[str] = []
    for form in (raw_value, str(value) if value is not None else None):
        if form and form not in value_forms:
            value_forms.append(form)
    for form in value_forms:
        norm_value = normalize_evidence(form)
        if not norm_value:
            continue
        hits = [r for r in refs if norm_value in normalize_evidence(r.text)]
        candidates.append(("value_located_in_ocr", hits, form))

    fallback: _Match | None = None
    first_problem: str | None = None
    for basis, hits, evidence_text in candidates:
        for ref in hits:
            problem = check_field_assignment(field, value, ref)
            if problem is None:
                return _Match(ref=ref, basis=basis, evidence_text=evidence_text), None
            if fallback is None:
                fallback = _Match(ref=ref, basis=basis, evidence_text=evidence_text)
            if first_problem is None:
                first_problem = problem
    if fallback is not None:
        return fallback, first_problem
    return None, None


def _select_evidence_lines(
    refs: list[OcrLineRef],
) -> tuple[list[tuple[str, str]], dict[str, list[str]], dict[str, OcrLineRef]]:
    """Pick field-relevant OCR lines (never the whole document dump)."""
    page0 = [r for r in refs if r.page == 0]

    def pick(candidates: list[OcrLineRef], limit: int) -> list[OcrLineRef]:
        out: list[OcrLineRef] = []
        for ref in candidates:
            if ref not in out:
                out.append(ref)
            if len(out) >= limit:
                break
        return out

    def excluded_text_line(ref: OcrLineRef) -> bool:
        line = ref.lowered
        if _RECEIPT_NO_RE.search(line) or _HASH_NO_RE.search(line):
            return True
        if _DATE_KEYWORD_RE.search(line) or _DATE_SHAPE_RE.search(line):
            return True
        if _keyword_ok("total", line) or _keyword_ok("subtotal", line) or _keyword_ok("tax", line):
            return True
        if _LINE_ITEM_RE.match(line):
            return True
        return False

    top_text = [r for r in page0[:8] if not excluded_text_line(r)]
    supplier = pick(top_text[:5], 5)
    address = pick(top_text[1:7], 5)

    number = pick(
        [
            r for r in refs
            if (_RECEIPT_NO_RE.search(r.lowered) or _HASH_NO_RE.search(r.lowered))
            and _has_digit(r.text)
        ],
        4,
    )
    dates = pick(
        [
            r for r in refs
            if _DATE_KEYWORD_RE.search(r.lowered) or _DATE_SHAPE_RE.search(r.lowered)
        ],
        4,
    )
    currency = pick([r for r in refs if _CURRENCY_LINE_RE.search(r.lowered)], 4)
    subtotal = pick([r for r in refs if _keyword_ok("subtotal", r.lowered)], 3)
    tax = pick(
        [r for r in refs if _keyword_ok("tax", r.lowered) and not _SUBTOTAL_RE.search(r.lowered)],
        3,
    )
    total = pick([r for r in refs if _keyword_ok("total", r.lowered)], 3)

    per_field: dict[str, list[OcrLineRef]] = {
        "supplier_name": supplier,
        "supplier_address": address,
        "invoice_or_receipt_number": number,
        "document_date": dates,
        "currency": currency,
        "subtotal": subtotal,
        "tax": tax,
        "total": total,
    }
    selected: list[OcrLineRef] = []
    for field in EXTRACTION_FIELDS:
        for ref in per_field.get(field, []):
            if ref not in selected:
                selected.append(ref)
    # Preserve document reading order, then cap.
    selected = [r for r in refs if r in selected][:_MAX_EVIDENCE_LINES]

    line_ids = {ref.locator: f"L{i}" for i, ref in enumerate(selected)}
    evidence_lines = [(line_ids[r.locator], r.text) for r in selected]
    field_hints = {
        field: [line_ids[r.locator] for r in per_field.get(field, []) if r.locator in line_ids]
        for field in EXTRACTION_FIELDS
    }
    selected_refs = {line_ids[r.locator]: r for r in selected}
    return evidence_lines, field_hints, selected_refs


def _parse_ocr_assisted_output(
    text: str,
    *,
    model_id: str,
    money_policy: MoneyParsePolicy,
    date_formats: tuple[str, ...],
) -> tuple[dict[str, Any], dict[str, dict[str, Any]], dict[str, Any]]:
    """Return (raw per-field entry, parsed raw value/evidence, diagnostics)."""
    json_text, fenced = extract_json_object(text)
    try:
        data = json.loads(json_text)
    except json.JSONDecodeError as e:
        raise VlmOutputParseError(f"invalid_json:{e.msg}", json_text) from e
    if not isinstance(data, dict):
        raise VlmOutputParseError("json_not_object", json_text)

    entries: dict[str, Any] = {}
    for field in EXTRACTION_FIELDS:
        raw_entry = data.get(field)
        if isinstance(raw_entry, dict):
            value_raw = raw_entry.get("value")
            evidence_raw = raw_entry.get("evidence")
            if not isinstance(evidence_raw, str) or not evidence_raw.strip():
                evidence_raw = None
        else:
            # Leniency: a plain value is treated as a value with no evidence.
            value_raw = raw_entry
            evidence_raw = None
        entries[field] = {"value": value_raw, "evidence": evidence_raw}
    ignored_keys = sorted(set(data) - set(EXTRACTION_FIELDS))
    diagnostics = {
        "fenced": fenced,
        "json_chars": len(json_text),
        "raw_output_chars": len(text),
        "ignored_keys": ignored_keys,
    }
    return data, entries, diagnostics


class VlmOcrAssistedExtractor(ExtractionBackend):
    """OCR-assisted VLM extraction with evidence grounding (approach C)."""

    name = "vlm_ocr_assisted"
    version = "0.1.0"
    requires_ocr = True

    def __init__(
        self,
        config: VlmConfig | None = None,
        model: VlmModel | None = None,
        rule_based: RuleBasedExtractor | None = None,
    ):
        self.config = config or VlmConfig()
        self.config.validate()
        self.model: VlmModel = model if model is not None else HuggingFaceVlm(self.config)
        self._rule_based = rule_based or RuleBasedExtractor()
        self._field_names = EXTRACTION_FIELDS

    def prompt_info(self) -> dict[str, str]:
        return {"prompt_version": OCR_ASSISTED_PROMPT_VERSION}

    def extract(
        self, ingested: IngestedDocument, ocr: OcrDocument | None
    ) -> ExtractionOutput:
        if ocr is None:
            raise ValueError(f"{self.name} requires an OCR document")
        t0 = time.perf_counter()
        cfg = self.config
        refs = _collect_ocr_refs(ocr)
        evidence_lines, field_hints, selected_refs = _select_evidence_lines(refs)
        prompt = build_ocr_assisted_prompt([text for _line_id, text in evidence_lines])
        prompt_hash = prompt_sha256(prompt)

        page_paths = list(ingested.page_image_paths[: cfg.pages])
        if not page_paths:
            raise VlmOutputParseError("no_page_images", "")
        generation = self.model.generate(page_paths, prompt)

        _, entries, parse_diag = _parse_ocr_assisted_output(
            generation.text,
            model_id=cfg.model_id,
            money_policy=cfg.money_policy,
            date_formats=cfg.date_formats,
        )

        # Deterministic OCR baseline on the SAME OCR (used only for conflict
        # detection; its value is never substituted silently).
        baseline_doc: ExtractedDocument | None = None
        try:
            baseline_doc = self._rule_based.extract(ingested, ocr).document
        except Exception:  # pragma: no cover - defensive; baseline is optional
            baseline_doc = None

        fields: dict[str, FieldValue[Any]] = {}
        issues: list[ValidationIssue] = []
        grounding_diag: dict[str, dict[str, Any]] = {}
        conflicts: list[dict[str, Any]] = []

        for field in self._field_names:
            entry = entries[field]
            raw_value = entry["value"]
            claimed_evidence = entry["evidence"]
            fv, parse_issues = parse_field(
                field,
                raw_value,
                model_id=cfg.model_id,
                money_policy=cfg.money_policy,
                date_formats=cfg.date_formats,
            )
            issues.extend(parse_issues)

            method = f"{self.name}:{cfg.model_id}"
            if fv.status is FieldStatus.MISSING:
                evidence = FieldEvidence(
                    method=method,
                    locator=f"json:{field}",
                    source_type="ocr_assisted_vlm",
                    evidence_found=None,
                )
                fields[field] = FieldValue.missing(
                    raw_value=fv.raw_value, evidence=evidence
                )
                grounding_diag[field] = {"status": "missing", "evidence_found": None}
                continue

            if fv.status is FieldStatus.EXTRACTED_INVALID:
                evidence = FieldEvidence(
                    method=method,
                    locator=f"json:{field}",
                    source_text=claimed_evidence,
                    source_type="ocr_assisted_vlm",
                    evidence_found=None,
                )
                fields[field] = FieldValue.invalid(fv.raw_value or "", evidence=evidence)
                grounding_diag[field] = {
                    "status": "extracted_invalid",
                    "evidence_found": None,
                }
                continue

            value = fv.value
            match, _problem = locate_evidence(
                refs, field, value, fv.raw_value, claimed_evidence
            )
            evidence_found = match is not None
            evidence = FieldEvidence(
                method=method,
                source_text=match.ref.text if match else claimed_evidence,
                locator=match.ref.locator if match else f"json:{field}",
                source_type="ocr_assisted_vlm",
                evidence_found=evidence_found,
                ocr_confidence=match.ref.confidence if match else None,
                bounding_boxes=[match.ref.box] if match and match.ref.box else [],
            )

            conflict_value = None
            if baseline_doc is not None and match is not None:
                base_fv: FieldValue[Any] = getattr(baseline_doc, field)
                if (
                    base_fv.status in (FieldStatus.EXTRACTED, FieldStatus.VALIDATED)
                    and base_fv.value is not None
                ):
                    try:
                        same = bool(values_match(field, value, base_fv.value))
                    except Exception:
                        same = str(value) == str(base_fv.value)
                    if not same:
                        conflict_value = str(base_fv.value)
                        conflicts.append(
                            {
                                "field": field,
                                "vlm_value": str(value),
                                "ocr_value": str(base_fv.value),
                            }
                        )

            reason: str | None = None
            issue_code: str | None = None
            if match is None:
                reason = "evidence_not_found"
                issue_code = IssueCodes.EVIDENCE_NOT_FOUND
                issues.append(
                    ValidationIssue(
                        field=field,
                        code=issue_code,
                        message=(
                            f"value {str(value)!r} for {field} was not found in OCR "
                            "text (claimed evidence was not found either); kept "
                            "as uncertain for human review"
                        ),
                        severity=IssueSeverity.WARNING,
                    )
                )
            else:
                assignment_problem = check_field_assignment(field, value, match.ref)
                if assignment_problem is not None:
                    reason = assignment_problem
                    issue_code = IssueCodes.FIELD_ASSIGNMENT_MISMATCH
                    issues.append(
                        ValidationIssue(
                            field=field,
                            code=issue_code,
                            message=(
                                f"value {str(value)!r} for {field} is not supported "
                                f"by OCR line {match.ref.locator!r} "
                                f"({assignment_problem})"
                            ),
                            severity=IssueSeverity.WARNING,
                        )
                    )
                elif conflict_value is not None:
                    reason = "ocr_vlm_conflict"
                    issue_code = IssueCodes.OCR_VLM_CONFLICT
                    issues.append(
                        ValidationIssue(
                            field=field,
                            code=issue_code,
                            message=(
                                f"OCR baseline gives {conflict_value!r} but the "
                                f"OCR-assisted VLM gives {str(value)!r} for {field}; "
                                "kept as uncertain for human review"
                            ),
                            severity=IssueSeverity.WARNING,
                        )
                    )

            status_label = "grounded" if reason is None else "needs_review"
            grounding_diag[field] = {
                "status": status_label,
                "evidence_found": evidence_found,
                "evidence_basis": match.basis if match else None,
                "evidence_locator": match.ref.locator if match else None,
                "reason": reason,
                "issue_code": issue_code,
            }
            if reason is None:
                fields[field] = FieldValue.extracted(
                    value, raw_value=fv.raw_value, evidence=evidence
                )
            else:
                fields[field] = FieldValue.needs_review(
                    value=value, raw_value=fv.raw_value, evidence=evidence
                )

        duration_ms = (time.perf_counter() - t0) * 1000
        model_desc = self.model.describe() if hasattr(self.model, "describe") else {}
        doc = ExtractedDocument(
            document_id=ingested.document_id,
            document_type=cfg.document_type,
            validation_issues=issues,
            metadata=ExtractionMetadata(
                backend=self.name,
                backend_version=self.version,
                is_ground_truth=False,
                source_uris=[str(ingested.source_path), *map(str, page_paths)],
                duration_ms=generation.duration_ms,
                extra={
                    "prompt_version": OCR_ASSISTED_PROMPT_VERSION,
                    "prompt_sha256": prompt_hash,
                    "model": model_desc,
                    "generation": {
                        "new_tokens": generation.new_tokens,
                        "mean_token_logprob": generation.mean_token_logprob,
                        "generate_kwargs": generation.generate_kwargs,
                        "device": generation.device,
                        "dtype": generation.dtype,
                    },
                    "ocr_engine": ocr.engine,
                    "ocr_engine_version": ocr.engine_version,
                    "ocr_line_count": ocr.line_count,
                    "evidence_line_count": len(evidence_lines),
                    "grounding": grounding_diag,
                    "conflicts": conflicts,
                    "extraction_duration_ms": round(duration_ms, 1),
                    "document_type_note": (
                        "document_type is a backend assumption, not a classification"
                    ),
                },
            ),
            **fields,
        )
        diagnostics = {
            "parse": parse_diag,
            "raw_output": generation.text,
            "evidence_lines": [
                {"id": line_id, "locator": selected_refs[line_id].locator, "text": text}
                for line_id, text in evidence_lines
            ],
            "field_hints": field_hints,
            "grounding": grounding_diag,
            "conflicts": conflicts,
            "generation_duration_ms": round(generation.duration_ms, 1),
            "extraction_duration_ms": round(duration_ms, 1),
        }
        return ExtractionOutput(document=doc, diagnostics=diagnostics)

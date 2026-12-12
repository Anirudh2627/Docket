"""Explainable candidate-scoring extractor (second baseline).

Difference from ``rule_based``: that backend walks lines in reading order and
takes the LAST line matching a keyword. This backend builds *all* plausible
candidates for a field, gives each one a small set of interpretable features,
and picks the highest weighted score. Selection is therefore global (an
amount that looks right but has no keyword can never win a keyword field), and
every candidate's score is recorded in diagnostics.

Candidate features (weights are constants in ``SCORING``):

- keyword strength: strong / weak / none for the field's keyword pattern;
- vertical position: normalized y (receipts put totals lower on the page);
- right alignment: amount extends into the right part of the page;
- OCR line confidence (None treated as 0.5, never invented);
- format validity from the shared money/date parsers;
- for text fields: company hint, alphabetic ratio, address hint, postcode,
  and early-line position.

A field is set only when a candidate clears ``MIN_SCORE``. Nothing found ->
MISSING; keyword found but unparseable -> EXTRACTED_INVALID (never a guess).
"""

from __future__ import annotations

import re
import time
from dataclasses import dataclass
from typing import Any

from app.common.contracts import (
    DocumentType,
    ExtractedDocument,
    ExtractionMetadata,
    FieldEvidence,
    FieldValue,
    IssueCodes,
    IssueSeverity,
    ValidationIssue,
)
from app.common.normalization import (
    DEFAULT_DATE_FORMATS,
    MoneyParsePolicy,
    normalize_currency,
    normalize_whitespace,
    parse_date,
    parse_money,
)
from app.extraction.base import ExtractionBackend, ExtractionOutput
from app.ingestion.documents import IngestedDocument
from app.ingestion.ocr.base import OcrDocument, OcrLine

__all__ = ["CandidateExtractor"]

_AMOUNT_RE = re.compile(r"(?:[$¥€£₹]\s*)?\d[\d.,]*\d|\b\d+\b")
_DATE_RE = re.compile(
    r"\d{4}[./-]\d{1,2}[./-]\d{1,2}"
    r"|\d{1,2}[./-]\d{1,2}[./-]\d{2,4}"
    r"|\d{1,2}\s+[a-z]{3,9}\.?,?\s+\d{2,4}"
    r"|[a-z]{3,9}\.?\s+\d{1,2},?\s+\d{4}"
    r"|\d{4}年\d{1,2}月\d{1,2}日"
    r"|(?<!\d)\d{8}(?!\d)"
)
_NUMBER_RE = re.compile(
    r"(invoice|receipt|bill|check|folio|factura|inv)\b\s*"
    r"(?:no|number|num|#)?\s*[:#]?\s*([a-z0-9][a-z0-9\-/.]{2,})|#\s*([a-z0-9][a-z0-9\-/.]{2,})"
)
_CURRENCY_RE = re.compile(
    r"(?<![a-z0-9])(rm|rp|usd|myr|idr|eur|gbp|sgd|aud|cad|jpy|cny|thb|php|inr|"
    r"vnd|krw|brl|chf|zar|mxn|pln|sek|nzd|hkd|twd|aed|sar|rub)(?![a-z0-9])"
    r"|[$¥€£₹₫₩₱₺₽]"
)
_STRONG_TOTAL_RE = re.compile(
    r"(grand\s+total|total\s+amount|amount\s+due|net\s+total|final\s+total|"
    r"total\s+due|balance\s+due|合计|应付|jumlah\s+bersih)"
)
_TOTAL_RE = re.compile(r"(total|jumlah|总额)")
_SUBTOTAL_RE = re.compile(r"sub\s*-?\s*total")
_TAX_RE = re.compile(r"\b(tax|vat|gst|sst|sales\s+tax|service\s+tax|impuesto|tva|mwst|税)\b")
_SERVICE_RE = re.compile(r"\bservice\b|\bsrv\s*charge\b|service\s*charge")
_DISCOUNT_RE = re.compile(r"\b(discount|disc|deduction|potongan|rabatt|less\s+amount)\b")
_DATE_KEYWORD_RE = re.compile(r"\b(date|tarikh|tanggal|日期|日付|tgl)\b")
_COMPANY_RE = re.compile(
    r"\b(sdn\.?\s*bhd|bhd|llc|ltd|limited|inc|gmbh|pte|pty|corp|corporation|company|co)\b"
    r"|(enterprise|trading|store|mart|market|supermarket|hypermarket|grocery|"
    r"restaurant|cafe|coffee|hotel|pharmacy|bookstore|hardware|electric|electrical|"
    r"furniture|stationery|bakery|kiosk|kedai|warung|butik|shop)"
)
_ADDRESS_RE = re.compile(
    r"\b(jalan|jln|road|rd|street|st|ave|avenue|blvd|boulevard|drive|lane|taman|"
    r"bandar|kota|square|plaza|mall|building|blk|lot|tingkat|level|floor|"
    r"postcode|postal)\b"
)
_POSTCODE_RE = re.compile(r"\b\d{4,6}\b")
_CONTACT_RE = re.compile(
    r"\b(tel|telephone|phone|fon|fax|email|e-mail|mobile|hp|whatsapp)\b|www\.|https?:"
)
_AMOUNT_WORD_RE = re.compile(r"(total|tax|vat|gst|sst|discount|service|cash|change|amount|balance)")

#: Feature weights. Kept explicit so a selection can be explained.
SCORING = {
    "keyword_strong": 2.0,
    "keyword_weak": 1.0,
    "keyword_none": 0.0,
    "bottom": 1.0,
    "right_aligned": 0.5,
    "confidence": 0.5,
    "company_hint": 2.0,
    "alpha_ratio": 0.6,
    "early_line": 0.6,
    "address_hint": 1.5,
    "postcode": 0.8,
    "comma": 0.3,
    "number_keyword": 1.5,
    "has_digit": 1.0,
}

MIN_SCORE = 1.2


@dataclass
class _Line:
    page: int
    idx: int
    text: str
    lowered: str
    line: OcrLine
    norm_y: float  # 0 = top of page, 1 = bottom
    norm_right: float  # 0 = left, 1 = right edge

    @property
    def locator(self) -> str:
        return f"p{self.page}:l{self.idx}"

    @property
    def confidence(self) -> float:
        return self.line.confidence if self.line.confidence is not None else 0.5


@dataclass
class _Scored:
    line: _Line
    raw: str
    span: tuple[int, int]
    value: Any
    score: float
    features: dict[str, float]


class CandidateExtractor(ExtractionBackend):
    name = "candidate"
    version = "0.1.0"
    requires_ocr = True

    def __init__(self, money_policy: MoneyParsePolicy | None = None) -> None:
        self.money_policy = money_policy or MoneyParsePolicy()

    # -- public API ----------------------------------------------------------
    def extract(
        self, ingested: IngestedDocument, ocr: OcrDocument | None
    ) -> ExtractionOutput:
        if ocr is None:
            raise ValueError(f"{self.name} requires an OCR document")
        t0 = time.perf_counter()
        lines = self._lines(ocr)
        issues: list[ValidationIssue] = []
        diagnostics: dict[str, Any] = {"candidates": {}, "line_count": len(lines)}

        total_fv, total_diag, total_line = self._amount(lines, "total", issues)
        subtotal_fv, subtotal_diag, _ = self._amount(lines, "subtotal", issues)
        tax_fv, tax_diag, _ = self._amount(lines, "tax", issues)
        service_fv, service_diag, _ = self._amount(lines, "service_charge", issues)
        discount_fv, discount_diag, _ = self._amount(lines, "discount_total", issues)
        number_fv, number_diag = self._number(lines)
        date_fv, date_diag = self._date(lines, issues)
        supplier_fv, address_fv, text_diag = self._text_lines(lines)
        currency_fv = self._currency(total_line, issues)

        diagnostics["candidates"] = {
            "total": total_diag,
            "subtotal": subtotal_diag,
            "tax": tax_diag,
            "service_charge": service_diag,
            "discount_total": discount_diag,
            "invoice_or_receipt_number": number_diag,
            "document_date": date_diag,
            "text": text_diag,
        }
        if not lines:
            issues.append(
                ValidationIssue(
                    code=IssueCodes.EMPTY_OCR_OUTPUT,
                    message="OCR produced no text lines; all fields left MISSING",
                    severity=IssueSeverity.WARNING,
                )
            )

        duration_ms = (time.perf_counter() - t0) * 1000
        doc = ExtractedDocument(
            document_id=ingested.document_id,
            document_type=DocumentType.RECEIPT,
            supplier_name=supplier_fv,
            supplier_address=address_fv,
            invoice_or_receipt_number=number_fv,
            document_date=date_fv,
            subtotal=subtotal_fv,
            tax=tax_fv,
            service_charge=service_fv,
            discount_total=discount_fv,
            total=total_fv,
            currency=currency_fv,
            validation_issues=issues,
            metadata=ExtractionMetadata(
                backend=self.name,
                backend_version=self.version,
                is_ground_truth=False,
                source_uris=[str(ingested.source_path), *map(str, ingested.page_image_paths)],
                duration_ms=duration_ms,
                extra={
                    "ocr_engine": ocr.engine,
                    "ocr_engine_version": ocr.engine_version,
                    "scoring": SCORING,
                    "min_score": MIN_SCORE,
                    "document_type_note": (
                        "document_type is an extractor assumption, not a classification"
                    ),
                },
            ),
        )
        return ExtractionOutput(document=doc, diagnostics=diagnostics)

    # -- helpers -------------------------------------------------------------
    @staticmethod
    def _lines(ocr: OcrDocument) -> list[_Line]:
        page_sizes = {
            page.page_number: (max(page.width, 1.0), max(page.height, 1.0))
            for page in ocr.pages
        }
        out: list[_Line] = []
        for page_number, idx, line in ocr.iter_lines():
            text = normalize_whitespace(line.text)
            if not text:
                continue
            width, height = page_sizes.get(page_number, (1.0, 1.0))
            out.append(
                _Line(
                    page=page_number,
                    idx=idx,
                    text=text,
                    lowered=text.casefold(),
                    line=line,
                    norm_y=min(max(line.box.top / height, 0.0), 1.0),
                    norm_right=min(max(line.box.right / width, 0.0), 1.0),
                )
            )
        return out

    def _evidence(self, line: _Line, span: tuple[int, int] | None = None) -> FieldEvidence:
        return FieldEvidence(
            method=f"{self.name}:v{self.version}",
            source_text=line.text[span[0] : span[1]] if span else line.text,
            locator=line.locator,
            ocr_confidence=line.line.confidence,
            bounding_boxes=[line.line.box],
        )

    # -- amounts -------------------------------------------------------------
    @staticmethod
    def _keyword_strength(kind: str, lowered: str) -> float:
        if kind == "total":
            if _SUBTOTAL_RE.search(lowered):
                return 0.0
            if _STRONG_TOTAL_RE.search(lowered):
                return SCORING["keyword_strong"]
            if _TOTAL_RE.search(lowered):
                return SCORING["keyword_weak"]
            return 0.0
        patterns = {
            "subtotal": _SUBTOTAL_RE,
            "tax": _TAX_RE,
            "service_charge": _SERVICE_RE,
            "discount_total": _DISCOUNT_RE,
        }
        return SCORING["keyword_strong"] if patterns[kind].search(lowered) else 0.0

    @staticmethod
    def _is_number_line(lowered: str) -> bool:
        return bool(_NUMBER_RE.search(lowered))

    def _amount(
        self, lines: list[_Line], kind: str, issues: list[ValidationIssue]
    ) -> tuple[FieldValue[Any], list[dict[str, Any]], _Line | None]:
        candidates: list[_Scored] = []
        rejected: list[dict[str, Any]] = []
        for line in lines:
            if kind == "total" and _SUBTOTAL_RE.search(line.lowered):
                continue
            if self._is_number_line(line.lowered) and not _STRONG_TOTAL_RE.search(line.lowered):
                continue  # "TAX INVOICE #123" is not an amount line
            kw = self._keyword_strength(kind, line.lowered)
            for m in _AMOUNT_RE.finditer(line.lowered):
                end = m.end()
                if end < len(line.lowered) and line.lowered[end] == "%":
                    continue
                raw = line.text[m.start() : end]
                result = parse_money(raw, policy=self.money_policy)
                if not result.ok:
                    if kw:
                        rejected.append(
                            {"locator": line.locator, "raw": raw, "reason": "unparseable"}
                        )
                    continue
                features = {
                    "keyword": kw,
                    "bottom": SCORING["bottom"] * line.norm_y,
                    "right_aligned": SCORING["right_aligned"] * line.norm_right,
                    "confidence": SCORING["confidence"] * line.confidence,
                }
                score = sum(features.values())
                candidates.append(
                    _Scored(line, raw, (m.start(), end), result.amount, round(score, 4), features)
                )
        diag = [
            {
                "locator": c.line.locator,
                "raw": c.raw,
                "score": c.score,
                "features": c.features,
            }
            for c in sorted(candidates, key=lambda c: c.score, reverse=True)[:10]
        ]
        if rejected:
            diag.append({"rejected": rejected[:5]})
        if not candidates:
            if rejected:
                issues.append(
                    ValidationIssue(
                        field=kind,
                        code=IssueCodes.UNPARSEABLE_AMOUNT,
                        message=f"keyword amount candidate(s) for {kind} were unparseable",
                    )
                )
                last = rejected[-1]
                return FieldValue.invalid(last["raw"]), diag, None
            return FieldValue.missing(), diag, None
        best = max(candidates, key=lambda c: c.score)
        # Keyword fields require a keyword: a bare amount is never evidence
        # for a labelled field such as tax or subtotal.
        if kind != "total" and best.features["keyword"] == 0.0:
            return FieldValue.missing(), diag, None
        if best.score < MIN_SCORE:
            return FieldValue.missing(), diag, None
        return (
            FieldValue.extracted(
                best.value, raw_value=best.raw, evidence=self._evidence(best.line, best.span)
            ),
            diag,
            best.line,
        )

    # -- date ----------------------------------------------------------------
    def _date(
        self, lines: list[_Line], issues: list[ValidationIssue]
    ) -> tuple[FieldValue[Any], list[dict[str, Any]]]:
        candidates: list[_Scored] = []
        for line in lines:
            kw = SCORING["keyword_strong"] if _DATE_KEYWORD_RE.search(line.lowered) else 0.0
            for m in _DATE_RE.finditer(line.lowered):
                raw = line.text[m.start() : m.end()]
                result = parse_date(raw, preferred_formats=DEFAULT_DATE_FORMATS)
                if not result.ok:
                    continue
                features = {
                    "keyword": kw,
                    "early": SCORING["early_line"] * (1.0 - line.norm_y),
                    "confidence": SCORING["confidence"] * line.confidence,
                }
                candidates.append(
                    _Scored(
                        line, raw, (m.start(), m.end()), result.value,
                        round(sum(features.values()), 4), features,
                    )
                )
        diag = [
            {"locator": c.line.locator, "raw": c.raw, "score": c.score, "features": c.features}
            for c in sorted(candidates, key=lambda c: c.score, reverse=True)[:10]
        ]
        if not candidates:
            return FieldValue.missing(), diag
        best = max(candidates, key=lambda c: c.score)
        distinct = {c.value for c in candidates}
        if len(distinct) > 1:
            issues.append(
                ValidationIssue(
                    field="document_date",
                    code=IssueCodes.AMBIGUOUS_DATE,
                    message=f"multiple distinct dates on document: {sorted(map(str, distinct))}",
                    severity=IssueSeverity.WARNING,
                )
            )
        return (
            FieldValue.extracted(
                best.value, raw_value=best.raw, evidence=self._evidence(best.line, best.span)
            ),
            diag,
        )

    # -- receipt number ------------------------------------------------------
    def _number(
        self, lines: list[_Line]
    ) -> tuple[FieldValue[Any], list[dict[str, Any]]]:
        candidates: list[_Scored] = []
        for line in lines:
            for m in _NUMBER_RE.finditer(line.lowered):
                group = 2 if m.group(2) else 3
                start, end = m.span(group)
                raw = line.text[start:end]
                digit = any(ch.isdigit() for ch in raw)
                kw = SCORING["number_keyword"] if _NUMBER_RE.match(line.lowered) else 0.0
                features = {
                    "keyword": kw,
                    "has_digit": SCORING["has_digit"] if digit else 0.0,
                    "early": SCORING["early_line"] * (1.0 - line.norm_y),
                }
                candidates.append(
                    _Scored(line, raw, (start, end), normalize_whitespace(raw),
                            round(sum(features.values()), 4), features)
                )
        diag = [
            {"locator": c.line.locator, "raw": c.raw, "score": c.score, "features": c.features}
            for c in sorted(candidates, key=lambda c: c.score, reverse=True)[:10]
        ]
        if not candidates:
            return FieldValue.missing(), diag
        best = max(candidates, key=lambda c: c.score)
        if "has_digit" not in best.features or best.features["has_digit"] == 0.0:
            return FieldValue.missing(), diag
        return (
            FieldValue.extracted(
                best.value, raw_value=best.raw, evidence=self._evidence(best.line, best.span)
            ),
            diag,
        )

    # -- supplier / address --------------------------------------------------
    @staticmethod
    def _excluded(line: _Line) -> bool:
        if _CONTACT_RE.search(line.lowered) or _NUMBER_RE.search(line.lowered):
            return True
        if _DATE_KEYWORD_RE.search(line.lowered) or _DATE_RE.search(line.lowered):
            return True
        return bool(_AMOUNT_WORD_RE.search(line.lowered) and _AMOUNT_RE.search(line.lowered))

    def _text_lines(
        self, lines: list[_Line]
    ) -> tuple[FieldValue[Any], FieldValue[Any], dict[str, Any]]:
        page0 = [ln for ln in lines if ln.page == 0]
        top = page0[:8]
        supplier_cands: list[_Scored] = []
        for i, line in enumerate(top):
            if self._excluded(line):
                continue
            alpha = sum(ch.isalpha() for ch in line.text) / len(line.text)
            features = {
                "company": SCORING["company_hint"] if _COMPANY_RE.search(line.lowered) else 0.0,
                "alpha": SCORING["alpha_ratio"] * alpha,
                "early": SCORING["early_line"] * (1.0 - i / max(len(top), 1)),
                "confidence": SCORING["confidence"] * line.confidence,
            }
            score = sum(features.values())
            if len(line.text) >= 4:
                supplier_cands.append(
                    _Scored(
                        line, line.text, (0, len(line.text)), line.text,
                        round(score, 4), features,
                    )
                )
        supplier_fv: FieldValue[Any] = FieldValue.missing()
        supplier_line: _Line | None = None
        if supplier_cands:
            best = max(supplier_cands, key=lambda c: c.score)
            if best.score >= MIN_SCORE:
                supplier_line = best.line
                supplier_fv = FieldValue.extracted(
                    best.value, evidence=self._evidence(best.line)
                )

        address_fv: FieldValue[Any] = FieldValue.missing()
        address_ids: list[str] = []
        address_cands: list[_Scored] = []
        if supplier_line is not None:
            start = page0.index(supplier_line) + 1
            for line in page0[start : start + 8]:
                if self._excluded(line):
                    break
                hint = _ADDRESS_RE.search(line.lowered)
                postcode = _POSTCODE_RE.search(line.text)
                features = {
                    "address_hint": SCORING["address_hint"] if hint else 0.0,
                    "postcode": SCORING["postcode"]
                    if postcode and ("," in line.text or len(line.text) >= 12)
                    else 0.0,
                    "comma": SCORING["comma"] if "," in line.text else 0.0,
                    "confidence": SCORING["confidence"] * line.confidence,
                }
                score = sum(features.values())
                if score >= 0.8:
                    address_cands.append(
                        _Scored(
                            line, line.text, (0, len(line.text)), line.text,
                            round(score, 4), features,
                        )
                    )
                elif address_cands:
                    break
                if len(address_cands) == 3:
                    break
        if address_cands:
            joined = " ".join(c.raw for c in address_cands)
            address_ids = [c.line.locator for c in address_cands]
            confs = [
                c.line.line.confidence
                for c in address_cands
                if c.line.line.confidence is not None
            ]
            address_fv = FieldValue.extracted(
                joined,
                raw_value=joined,
                evidence=FieldEvidence(
                    method=f"{self.name}:v{self.version}",
                    source_text=joined[:120],
                    locator=",".join(address_ids),
                    ocr_confidence=(sum(confs) / len(confs)) if confs else None,
                    bounding_boxes=[c.line.line.box for c in address_cands],
                ),
            )
        diag = {
            "supplier": [
                {"locator": c.line.locator, "text": c.raw, "score": c.score, "features": c.features}
                for c in sorted(supplier_cands, key=lambda c: c.score, reverse=True)[:5]
            ],
            "address": [
                {"locator": c.line.locator, "text": c.raw, "score": c.score, "features": c.features}
                for c in address_cands
            ],
            "address_locators": address_ids,
        }
        return supplier_fv, address_fv, diag

    # -- currency ------------------------------------------------------------
    def _currency(self, total_line: _Line | None, issues: list[ValidationIssue]) -> FieldValue[Any]:
        if total_line is None:
            return FieldValue.missing()
        text = total_line.text
        m = _CURRENCY_RE.search(text.casefold())
        if m is None:
            return FieldValue.missing()
        token = text[m.start() : m.end()]
        result = normalize_currency(token)
        if result.ok and not result.ambiguous:
            return FieldValue.extracted(
                result.code,
                raw_value=token,
                evidence=FieldEvidence(
                    method=f"{self.name}:v{self.version}",
                    source_text=token,
                    locator=f"currency_token_on:{total_line.locator}",
                ),
            )
        issues.append(
            ValidationIssue(
                field="currency",
                code=IssueCodes.AMBIGUOUS_CURRENCY,
                message=f"currency token {token!r} is ambiguous; left MISSING",
                severity=IssueSeverity.WARNING,
            )
        )
        return FieldValue.missing()

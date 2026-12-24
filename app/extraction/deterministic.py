"""Deterministic, evidence-first financial extraction over OCR lines.

This is a separate backend (``deterministic``) built for Sprint 7. It does not
replace ``rule_based`` or ``candidate``. The goal is to recover receipt fields
with explicit context and provenance:

- labels in English and Indonesian are recognised with near-line context
  (a label on one line may be followed by an amount on the next line);
- total, subtotal and tax are kept separate from cash, change, discounts,
  service charge and item prices;
- every chosen field keeps its raw OCR span, source line, bounding box, OCR
  confidence and alternative candidates;
- ambiguous amounts/dates/currencies stay visible and go to ``NEEDS_REVIEW``
  or ``MISSING`` rather than being silently guessed;
- currency is never inferred from a country or dataset; only an explicit
  printed token counts;
- nothing is invented when no line supports a field.
"""

from __future__ import annotations

import re
import time
from dataclasses import dataclass, field
from decimal import Decimal
from typing import Any

from app.common.contracts import (
    BoundingBox,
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

__all__ = ["DeterministicConfig", "DeterministicFinancialExtractor"]

_AMOUNT_RE = re.compile(r"(?:[$¥€£₹₫₩₱₺₽]\s*)?-?\(?\d[\d.,]*\d\)?|(?<![\d.])-?\b\d+\b")
_DATE_SHAPE_RE = re.compile(
    r"\d{4}[./-]\d{1,2}[./-]\d{1,2}"
    r"|\d{1,2}[./-]\d{1,2}[./-]\d{2,4}"
    r"|\d{1,2}\s+[a-z]{3,9}\.?[,]?\s+\d{2,4}"
    r"|[a-z]{3,9}\.?\s+\d{1,2},?\s+\d{4}"
    r"|\d{4}年\d{1,2}月\d{1,2}日"
    r"|(?<!\d)\d{8}(?!\d)",
    re.IGNORECASE,
)
_DATE_KEYWORD_RE = re.compile(r"\b(date|tarikh|tanggal|tgl|日期|日付)\b", re.IGNORECASE)
_CURRENCY_RE = re.compile(
    r"(?<![a-z0-9])(rm|rp\.?|usd|myr|idr|eur|gbp|sgd|aud|cad|jpy|cny|thb|php|inr|"
    r"vnd|krw|brl|chf|zar|mxn|pln|sek|nzd|hkd|twd|aed|sar|rub)(?![a-z0-9])"
    r"|[$¥€£₹₫₩₱₺₽]",
    re.IGNORECASE,
)
_RECEIPT_NO_RE = re.compile(
    r"(?:invoice|receipt|bill|check|folio|factura|nota|struk|bon|inv)\b\s*"
    r"(?:no\.?|number|num|#)?\s*[:#]?\s*([a-z0-9][a-z0-9\-/.]{2,})",
    re.IGNORECASE,
)
_HASH_NO_RE = re.compile(r"#\s*([a-z0-9][a-z0-9\-/.]{2,})", re.IGNORECASE)
_NUMBER_LABEL_RE = re.compile(
    r"\b(?:no\.?|number|num|receipt|invoice|bill|nota|struk)\b", re.IGNORECASE
)
_CONTACT_RE = re.compile(
    r"\b(tel|telephone|phone|fon|fax|email|e-mail|mobile|hp|whatsapp|npwp)\b|www\.|https?",
    re.IGNORECASE,
)
_COMPANY_RE = re.compile(
    r"\b(sdn\.? ?bhd|bhd|llc|ltd|limited|inc|gmbh|pte|pty|corp|corporation|company|co|"
    r"tbk|cv|ud|pd|toko|kedai|warung|restoran|restaurant|cafe|coffee|store|mart|"
    r"market|supermarket|grocery|pharmacy|apotek|hotel|bakery|shop)\b",
    re.IGNORECASE,
)
_ADDRESS_RE = re.compile(
    r"\b(jalan|jln|jl\.?|road|rd|street|st\.?|ave|avenue|blvd|boulevard|drive|lane|"
    r"taman|bandar|kota|square|plaza|mall|building|gedung|blk|block|lot|no\.?|"
    r"rt|rw|kelurahan|kecamatan|kabupaten|postcode|postal|kode pos)\b",
    re.IGNORECASE,
)
_POSTCODE_RE = re.compile(r"\b\d{5}\b")

# Label families. Longest/most specific labels are checked before "total".
_SUBTOTAL_RE = re.compile(
    r"\b(sub\s*-?\s*total|subtotal|jumlah\s+sebelum|total\s+sebelum|"
    r"sub\s+jumlah)\b",
    re.IGNORECASE,
)
_TAX_RE = re.compile(
    r"\b(tax|vat|gst|sst|ppn|pajak|sales\s+tax|service\s+tax|pb1|pb\s*1)\b",
    re.IGNORECASE,
)
_SERVICE_RE = re.compile(
    r"\b(service\s*charge|service|servis|biaya\s+layanan|charge)\b", re.IGNORECASE
)
_DISCOUNT_RE = re.compile(
    r"\b(discount|disc\.?|deduction|potongan|diskon|rabat|less\s+amount)\b",
    re.IGNORECASE,
)
_CASH_RE = re.compile(
    r"\b(cash|tunai|cash\s+received|cash\s+paid|amount\s+tendered|tendered|"
    r"bayar|dibayar|pembayaran|payment)\b",
    re.IGNORECASE,
)
_CHANGE_RE = re.compile(
    r"\b(change|kembali|kembalian|change\s+due|kembalian\s+uang)\b", re.IGNORECASE
)
_TOTAL_STRONG_RE = re.compile(
    r"\b(grand\s+total|total\s+amount|amount\s+due|net\s+total|final\s+total|"
    r"total\s+due|balance\s+due|net\s+amount|jumlah\s+bayar|jumlah\s+bersih|"
    r"total\s+bayar|total\s+harga|jumlah\s+total)\b|合计|应付",
    re.IGNORECASE,
)
_TOTAL_PLAIN_RE = re.compile(r"\b(total|jumlah|总额)\b", re.IGNORECASE)
_AMOUNT_WORD_RE = re.compile(
    r"\b(total|tax|vat|gst|sst|discount|service|cash|change|amount|balance|"
    r"subtotal|tunai|kembali|pajak|jumlah|bayar)\b",
    re.IGNORECASE,
)
_NON_AMOUNT_LINE_RE = re.compile(
    r"\b(qty|quantity|table|meja|order|struk|receipt|invoice|telp|phone|"
    r"kasir|cashier|pos|terminal|ref|trx|transaction|date|tanggal)\b",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class DeterministicConfig:
    money_policy: MoneyParsePolicy = field(default_factory=MoneyParsePolicy)
    date_formats: tuple[str, ...] = DEFAULT_DATE_FORMATS
    languages: tuple[str, ...] = ("en", "id")
    supplier_top_lines: int = 7
    address_window: int = 8

    def validate(self) -> None:
        if self.supplier_top_lines < 1:
            raise ValueError("supplier_top_lines must be >= 1")
        if self.address_window < 0:
            raise ValueError("address_window must be >= 0")


@dataclass
class _Line:
    page: int
    idx: int
    text: str
    lowered: str
    line: OcrLine
    norm_y: float
    norm_right: float

    @property
    def locator(self) -> str:
        return f"p{self.page}:l{self.idx}"

    @property
    def confidence(self) -> float | None:
        return self.line.confidence

    @property
    def conf_value(self) -> float:
        return self.line.confidence if self.line.confidence is not None else 0.5


@dataclass
class _AmountCandidate:
    field: str
    raw: str
    value: Decimal
    line: _Line
    label_line: _Line
    span: tuple[int, int]
    score: float
    features: dict[str, float]
    label_kind: str
    currency_code: str | None = None
    ambiguous: bool = False
    boxes: list[BoundingBox] = field(default_factory=list)

    def to_alternative(self) -> dict[str, Any]:
        return {
            "value": str(self.value),
            "raw": self.raw,
            "locator": self.line.locator,
            "label_locator": self.label_line.locator,
            "score": round(self.score, 4),
            "source": "deterministic",
        }


class DeterministicFinancialExtractor(ExtractionBackend):
    name = "deterministic"
    version = "0.1.0"
    requires_ocr = True

    def __init__(self, config: DeterministicConfig | None = None) -> None:
        self.config = config or DeterministicConfig()
        self.config.validate()

    def extract(
        self, ingested: IngestedDocument, ocr: OcrDocument | None
    ) -> ExtractionOutput:
        if ocr is None:
            raise ValueError(f"{self.name} requires an OCR document")
        t0 = time.perf_counter()
        cfg = self.config
        lines = self._lines(ocr)
        issues: list[ValidationIssue] = []
        diagnostics: dict[str, Any] = {
            "candidates": {},
            "excluded_amount_lines": [],
            "rejected_amounts": [],
            "line_count": len(lines),
            "languages": list(cfg.languages),
        }
        if not lines:
            issues.append(
                ValidationIssue(
                    code=IssueCodes.EMPTY_OCR_OUTPUT,
                    message="OCR produced no text lines; all fields left MISSING",
                    severity=IssueSeverity.WARNING,
                )
            )

        amount_candidates, excluded, rejected = self._amount_candidates(lines)
        if excluded:
            diagnostics["excluded_amount_lines"] = excluded
        if rejected:
            diagnostics["rejected_amounts"] = rejected
            for item in rejected:
                issues.append(
                    ValidationIssue(
                        field=item["field"],
                        code=IssueCodes.UNPARSEABLE_AMOUNT,
                        message=(
                            f"keyword amount candidate for {item['field']} was "
                            f"unparseable on {item['locator']}: {item['raw']!r}"
                        ),
                    )
                )

        money_fields = ("total", "subtotal", "tax", "service_charge", "discount_total")
        field_values: dict[str, FieldValue[Any]] = {}
        for name in money_fields:
            fv, diag = self._select_amount(name, amount_candidates, issues)
            field_values[name] = fv
            diagnostics["candidates"][name] = diag

        currency_fv, currency_diag = self._currency(lines, issues)
        field_values["currency"] = currency_fv
        diagnostics["candidates"]["currency"] = currency_diag

        number_fv, number_diag = self._receipt_number(lines)
        field_values["invoice_or_receipt_number"] = number_fv
        diagnostics["candidates"]["invoice_or_receipt_number"] = number_diag

        date_fv, date_diag = self._date(lines, issues)
        field_values["document_date"] = date_fv
        diagnostics["candidates"]["document_date"] = date_diag

        supplier_fv, address_fv, text_diag = self._text_fields(lines)
        field_values["supplier_name"] = supplier_fv
        field_values["supplier_address"] = address_fv
        diagnostics["candidates"]["text"] = text_diag

        duration_ms = (time.perf_counter() - t0) * 1000
        doc = ExtractedDocument(
            document_id=ingested.document_id,
            document_type=DocumentType.RECEIPT,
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
                    "ocr_engine": ocr.engine,
                    "ocr_engine_version": ocr.engine_version,
                    "ocr_line_count": ocr.line_count,
                    # Runtime-selected OCR candidate per page (serving metadata;
                    # no extraction decision depends on it).
                    "ocr_selected_candidates": [
                        page.preprocess.get("candidate") for page in ocr.pages
                    ],
                    "extraction_duration_ms": round(duration_ms, 2),
                    "languages": list(cfg.languages),
                    "money_policy": {
                        "decimal_separator": cfg.money_policy.decimal_separator,
                        "thousands_separator": cfg.money_policy.thousands_separator,
                        "currency_hint": cfg.money_policy.currency_hint,
                    },
                    "document_type_note": (
                        "document_type is an extractor assumption, not a classification"
                    ),
                },
            ),
            **field_values,
        )
        return ExtractionOutput(document=doc, diagnostics=diagnostics)

    # -- line collection -----------------------------------------------------
    @staticmethod
    def _lines(ocr: OcrDocument) -> list[_Line]:
        sizes = {
            p.page_number: (max(p.width, 1.0), max(p.height, 1.0)) for p in ocr.pages
        }
        out: list[_Line] = []
        for page_number, idx, line in ocr.iter_lines():
            text = normalize_whitespace(line.text)
            if not text:
                continue
            width, height = sizes.get(page_number, (1.0, 1.0))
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

    def _evidence(
        self,
        line: _Line,
        *,
        label_line: _Line | None = None,
        span: tuple[int, int] | None = None,
        alternatives: list[dict[str, Any]] | None = None,
        review_reason: str | None = None,
        boxes: list[BoundingBox] | None = None,
    ) -> FieldEvidence:
        source_text = line.text[span[0] : span[1]] if span else line.text
        if label_line is not None and label_line is not line:
            source_text = f"{label_line.text} -> {source_text}"
        locator = line.locator
        if label_line is not None and label_line is not line:
            locator = f"{label_line.locator}->{line.locator}"
        return FieldEvidence(
            method=f"{self.name}:v{self.version}",
            source_text=source_text,
            locator=locator,
            source_type="deterministic",
            evidence_found=True,
            ocr_confidence=line.confidence,
            bounding_boxes=boxes
            if boxes is not None
            else ([line.line.box] if line.line.box else []),
            alternatives=alternatives or [],
            review_reason=review_reason,
        )

    # -- amount context ------------------------------------------------------
    def _label_kind(self, lowered: str) -> tuple[str | None, str]:
        """Return ``(field, strength)`` for a line's label context."""
        if _CASH_RE.search(lowered):
            return "cash", "excluded"
        if _CHANGE_RE.search(lowered):
            return "change", "excluded"
        if _SUBTOTAL_RE.search(lowered):
            return "subtotal", "strong"
        if _TAX_RE.search(lowered):
            return "tax", "strong"
        if _SERVICE_RE.search(lowered):
            return "service_charge", "strong"
        if _DISCOUNT_RE.search(lowered):
            return "discount_total", "strong"
        if _TOTAL_STRONG_RE.search(lowered):
            return "total", "strong"
        if _TOTAL_PLAIN_RE.search(lowered):
            return "total", "plain"
        return None, "none"

    def _amount_tokens(self, line: _Line) -> list[tuple[int, int, str]]:
        out: list[tuple[int, int, str]] = []
        for m in _AMOUNT_RE.finditer(line.text):
            end = m.end()
            if end < len(line.text) and line.text[end] == "%":
                continue
            raw = m.group(0).strip()
            if not raw:
                continue
            # Skip label digits such as "TOTAL 2 ITEMS"; label-only digits are
            # not amounts unless the token has separators or a currency symbol.
            if (
                raw.isdigit()
                and len(raw) <= 2
                and re.search(r"\b(items?|pcs|qty|x)\b", line.lowered)
            ):
                continue
            out.append((m.start(), end, raw))
        return out

    def _amount_candidates(
        self, lines: list[_Line]
    ) -> tuple[list[_AmountCandidate], list[dict[str, Any]], list[dict[str, Any]]]:
        candidates: list[_AmountCandidate] = []
        excluded: list[dict[str, Any]] = []
        rejected: list[dict[str, Any]] = []
        policy = self.config.money_policy

        for i, line in enumerate(lines):
            label_kind, strength = self._label_kind(line.lowered)
            tokens = self._amount_tokens(line)
            if label_kind in ("cash", "change"):
                if tokens:
                    for _s, _e, raw in tokens:
                        excluded.append(
                            {
                                "kind": label_kind,
                                "locator": line.locator,
                                "raw": raw,
                                "text": line.text,
                            }
                        )
                continue
            if label_kind is None:
                continue

            # A label line with no amount may be followed by a pure amount line
            # (common on photographed receipts with wrapped layout).
            target_line = line
            token_list = tokens
            if not token_list:
                for nxt in lines[i + 1 : i + 3]:
                    if nxt.page != line.page:
                        break
                    other_kind, _ = self._label_kind(nxt.lowered)
                    if other_kind is not None:
                        break
                    next_tokens = self._amount_tokens(nxt)
                    if next_tokens and not _DATE_SHAPE_RE.search(nxt.text):
                        target_line = nxt
                        token_list = [next_tokens[-1]]
                        break
            if not token_list:
                continue
            # Receipt-number/date lines are never amount sources unless they are
            # explicit total lines ("TOTAL INVOICE #..." still needs a total).
            if (
                _NON_AMOUNT_LINE_RE.search(line.lowered)
                and not _AMOUNT_WORD_RE.search(line.lowered)
            ):
                continue

            for start, end, raw in token_list:
                parsed = parse_money(raw, policy=policy)
                if not parsed.ok:
                    rejected.append(
                        {
                            "field": label_kind or "total",
                            "locator": target_line.locator,
                            "raw": raw,
                            "reason": parsed.error,
                            "text": target_line.text,
                        }
                    )
                    continue
                strength_score = 3.0 if strength == "strong" else 2.2
                if label_kind == "total" and strength == "strong":
                    strength_score = 3.4
                features = {
                    "keyword": strength_score,
                    "same_line": 1.0 if target_line is line else 0.5,
                    "confidence": 0.4 * target_line.conf_value,
                    "bottom": 0.6 * target_line.norm_y,
                    "right": 0.3 * target_line.norm_right,
                    "last_token": 0.2
                    if (start, end) == (token_list[-1][0], token_list[-1][1])
                    else 0.0,
                }
                score = sum(features.values())
                boxes = [target_line.line.box]
                if target_line is not line:
                    boxes = [line.line.box, target_line.line.box]
                candidates.append(
                    _AmountCandidate(
                        field=label_kind,
                        raw=raw,
                        value=parsed.amount,  # type: ignore[arg-type]
                        line=target_line,
                        label_line=line,
                        span=(start, end) if target_line is line else (0, len(target_line.text)),
                        score=round(score, 4),
                        features=features,
                        label_kind=strength,
                        currency_code=parsed.currency,
                        ambiguous=parsed.ambiguous,
                        boxes=boxes,
                    )
                )
        return candidates, excluded, rejected

    def _select_amount(
        self,
        name: str,
        candidates: list[_AmountCandidate],
        issues: list[ValidationIssue],
    ) -> tuple[FieldValue[Any], list[dict[str, Any]]]:
        own = [c for c in candidates if c.field == name]
        diag = [
            {
                "locator": c.line.locator,
                "label_locator": c.label_line.locator,
                "raw": c.raw,
                "value": str(c.value),
                "score": c.score,
                "features": c.features,
                "label_kind": c.label_kind,
                "ambiguous_parse": c.ambiguous,
            }
            for c in sorted(own, key=lambda c: c.score, reverse=True)[:10]
        ]
        if not own:
            return FieldValue.missing(), diag
        ranked = sorted(own, key=lambda c: c.score, reverse=True)
        best = ranked[0]
        alternatives = [c.to_alternative() for c in ranked[1:6]]
        near_tied = [
            c for c in ranked[1:] if c.value != best.value and best.score - c.score <= 0.15
        ]
        ambiguous = bool(near_tied) or best.ambiguous
        review_reason = None
        if ambiguous:
            review_reason = "ambiguous_candidates" if near_tied else "ambiguous_amount"
            issues.append(
                ValidationIssue(
                    field=name,
                    code=IssueCodes.AMBIGUOUS_AMOUNT,
                    message=(
                        f"multiple plausible {name} candidates or ambiguous format on "
                        f"{best.line.locator}; kept for human review"
                    ),
                    severity=IssueSeverity.WARNING,
                )
            )
        evidence = self._evidence(
            best.line,
            label_line=best.label_line,
            span=best.span,
            alternatives=alternatives,
            review_reason=review_reason,
            boxes=best.boxes,
        )
        if ambiguous:
            return (
                FieldValue.needs_review(
                    value=best.value, raw_value=best.raw, evidence=evidence
                ),
                diag,
            )
        return (
            FieldValue.extracted(best.value, raw_value=best.raw, evidence=evidence),
            diag,
        )

    # -- currency ------------------------------------------------------------
    def _currency(
        self, lines: list[_Line], issues: list[ValidationIssue]
    ) -> tuple[FieldValue[Any], list[dict[str, Any]]]:
        candidates: list[dict[str, Any]] = []
        for line in lines:
            for m in _CURRENCY_RE.finditer(line.text):
                token = m.group(0).strip()
                if token.upper() in {"RP.", "RP"}:
                    token = "Rp"
                result = normalize_currency(token)
                candidates.append(
                    {
                        "token": token,
                        "code": result.code if result.ok and not result.ambiguous else None,
                        "ambiguous": bool(result.ambiguous or not result.ok),
                        "locator": line.locator,
                        "text": line.text,
                        "box": line.line.box.model_dump(mode="json"),
                        "confidence": line.confidence,
                    }
                )
        if not candidates:
            return FieldValue.missing(), {"candidates": []}
        valid = [c for c in candidates if c["code"]]
        codes = sorted({c["code"] for c in valid})
        if len(codes) > 1:
            issues.append(
                ValidationIssue(
                    field="currency",
                    code=IssueCodes.AMBIGUOUS_CURRENCY,
                    message=f"conflicting printed currency tokens {codes}; left MISSING",
                    severity=IssueSeverity.WARNING,
                )
            )
            return FieldValue.missing(), {"candidates": candidates}
        if not valid:
            token = candidates[0]["token"]
            issues.append(
                ValidationIssue(
                    field="currency",
                    code=IssueCodes.AMBIGUOUS_CURRENCY,
                    message=f"currency token {token!r} is ambiguous; left MISSING",
                    severity=IssueSeverity.WARNING,
                )
            )
            return FieldValue.missing(), {"candidates": candidates}
        chosen = valid[0]
        line_match = next(c for c in valid if c is chosen)
        alt = [
            {
                "value": c["code"] or c["token"],
                "raw": c["token"],
                "locator": c["locator"],
                "source": "deterministic",
            }
            for c in candidates
            if c is not chosen
        ][:6]
        line = next(ln for ln in lines if ln.locator == line_match["locator"])
        evidence = FieldEvidence(
            method=f"{self.name}:v{self.version}",
            source_text=line.text,
            locator=line.locator,
            source_type="deterministic",
            evidence_found=True,
            ocr_confidence=line.confidence,
            bounding_boxes=[line.line.box],
            alternatives=alt,
        )
        return (
            FieldValue.extracted(
                chosen["code"], raw_value=chosen["token"], evidence=evidence
            ),
            {"candidates": candidates},
        )

    # -- date ----------------------------------------------------------------
    def _date(
        self, lines: list[_Line], issues: list[ValidationIssue]
    ) -> tuple[FieldValue[Any], list[dict[str, Any]]]:
        candidates: list[dict[str, Any]] = []
        for line in lines:
            has_date_kw = bool(_DATE_KEYWORD_RE.search(line.lowered))
            for m in _DATE_SHAPE_RE.finditer(line.text):
                raw = m.group(0)
                parsed = parse_date(raw, preferred_formats=self.config.date_formats)
                if not parsed.ok:
                    continue
                score = (
                    (2.0 if has_date_kw else 0.0)
                    + 0.5 * (1.0 - line.norm_y)
                    + 0.4 * line.conf_value
                )
                candidates.append(
                    {
                        "value": parsed.value.isoformat(),
                        "raw": raw,
                        "locator": line.locator,
                        "score": round(score, 4),
                        "ambiguous": parsed.ambiguous,
                        "line": line,
                        "span": (m.start(), m.end()),
                    }
                )
        diag = [
            {k: v for k, v in c.items() if k not in ("line", "span")}
            for c in sorted(candidates, key=lambda c: c["score"], reverse=True)[:10]
        ]
        if not candidates:
            return FieldValue.missing(), diag
        ranked = sorted(candidates, key=lambda c: c["score"], reverse=True)
        best = ranked[0]
        distinct = sorted({c["value"] for c in ranked})
        alternatives = [
            {
                "value": c["value"],
                "raw": c["raw"],
                "locator": c["locator"],
                "score": c["score"],
                "source": "deterministic",
            }
            for c in ranked[1:6]
        ]
        if len(distinct) > 1:
            issues.append(
                ValidationIssue(
                    field="document_date",
                    code=IssueCodes.AMBIGUOUS_DATE,
                    message=f"multiple distinct dates on document: {distinct}",
                    severity=IssueSeverity.WARNING,
                )
            )
        line = best["line"]
        evidence = self._evidence(
            line,
            span=best["span"],
            alternatives=alternatives,
            review_reason="multiple_dates" if len(distinct) > 1 else None,
        )
        value = parse_date(best["raw"], preferred_formats=self.config.date_formats).value
        if len(distinct) > 1:
            return (
                FieldValue.needs_review(
                    value=value, raw_value=best["raw"], evidence=evidence
                ),
                diag,
            )
        return (
            FieldValue.extracted(value, raw_value=best["raw"], evidence=evidence),
            diag,
        )

    # -- receipt number ------------------------------------------------------
    def _receipt_number(
        self, lines: list[_Line]
    ) -> tuple[FieldValue[Any], list[dict[str, Any]]]:
        candidates: list[dict[str, Any]] = []
        for line in lines:
            patterns = [(_RECEIPT_NO_RE, 1), (_HASH_NO_RE, 1)]
            for pattern, group in patterns:
                for m in pattern.finditer(line.text):
                    raw = m.group(group).strip(" .,:;#")
                    if not raw or not any(ch.isdigit() for ch in raw):
                        continue
                    if _DATE_SHAPE_RE.fullmatch(raw) or parse_date(raw).ok:
                        continue
                    score = (
                        2.0
                        + 0.5 * (1.0 - line.norm_y)
                        + 0.4 * line.conf_value
                    )
                    candidates.append(
                        {
                            "value": raw,
                            "raw": m.group(0),
                            "locator": line.locator,
                            "score": round(score, 4),
                            "line": line,
                            "span": m.span(group),
                        }
                    )
        diag = [
            {k: v for k, v in c.items() if k not in ("line", "span")}
            for c in sorted(candidates, key=lambda c: c["score"], reverse=True)[:10]
        ]
        if not candidates:
            return FieldValue.missing(), diag
        ranked = sorted(candidates, key=lambda c: c["score"], reverse=True)
        best = ranked[0]
        alternatives = [
            {
                "value": c["value"],
                "raw": c["raw"],
                "locator": c["locator"],
                "score": c["score"],
                "source": "deterministic",
            }
            for c in ranked[1:6]
        ]
        line = best["line"]
        evidence = self._evidence(
            line, span=best["span"], alternatives=alternatives
        )
        return (
            FieldValue.extracted(
                best["value"], raw_value=best["raw"], evidence=evidence
            ),
            diag,
        )

    # -- text fields ---------------------------------------------------------
    @staticmethod
    def _excluded_text_line(line: _Line) -> bool:
        if _CONTACT_RE.search(line.lowered):
            return True
        if _RECEIPT_NO_RE.search(line.lowered) or _HASH_NO_RE.search(line.lowered):
            return True
        if _DATE_KEYWORD_RE.search(line.lowered) or _DATE_SHAPE_RE.search(line.lowered):
            return True
        if _AMOUNT_WORD_RE.search(line.lowered) and _AMOUNT_RE.search(line.text):
            return True
        if re.fullmatch(r"[\d\s.,:/#-]+", line.text):
            return True
        return False

    def _text_fields(
        self, lines: list[_Line]
    ) -> tuple[FieldValue[Any], FieldValue[Any], dict[str, Any]]:
        page0 = [ln for ln in lines if ln.page == 0]
        top = page0[: self.config.supplier_top_lines]
        supplier_cands: list[dict[str, Any]] = []
        for i, line in enumerate(top):
            if self._excluded_text_line(line):
                continue
            if len(line.text) < 4:
                continue
            alpha = sum(ch.isalpha() for ch in line.text) / len(line.text)
            if alpha < 0.35:
                continue
            score = (
                (2.2 if _COMPANY_RE.search(line.lowered) else 0.0)
                + 0.6 * alpha
                + 0.7 * (1.0 - i / max(len(top), 1))
                + 0.4 * line.conf_value
            )
            if score >= 1.2:
                supplier_cands.append(
                    {
                        "value": line.text,
                        "locator": line.locator,
                        "score": round(score, 4),
                        "line": line,
                    }
                )
        supplier_fv: FieldValue[Any] = FieldValue.missing()
        supplier_line: _Line | None = None
        supplier_alt: list[dict[str, Any]] = []
        if supplier_cands:
            ranked = sorted(supplier_cands, key=lambda c: c["score"], reverse=True)
            best = ranked[0]
            supplier_line = best["line"]
            supplier_alt = [
                {
                    "value": c["value"],
                    "locator": c["locator"],
                    "score": c["score"],
                    "source": "deterministic",
                }
                for c in ranked[1:6]
            ]
            supplier_fv = FieldValue.extracted(
                best["value"],
                raw_value=best["value"],
                evidence=self._evidence(
                    supplier_line, alternatives=supplier_alt
                ),
            )

        address_fv: FieldValue[Any] = FieldValue.missing()
        address_ids: list[str] = []
        address_lines: list[_Line] = []
        if supplier_line is not None:
            start = page0.index(supplier_line) + 1
            for line in page0[start : start + self.config.address_window]:
                if self._excluded_text_line(line):
                    break
                hint = bool(_ADDRESS_RE.search(line.lowered))
                postcode = bool(_POSTCODE_RE.search(line.text))
                if not (hint or (postcode and ("," in line.text or len(line.text) >= 12))):
                    if address_lines:
                        break
                    continue
                address_lines.append(line)
                address_ids.append(line.locator)
                if len(address_lines) == 3:
                    break
        if address_lines:
            joined = " ".join(ln.text for ln in address_lines)
            confs = [
                ln.confidence for ln in address_lines if ln.confidence is not None
            ]
            evidence = FieldEvidence(
                method=f"{self.name}:v{self.version}",
                source_text=joined[:200],
                locator=",".join(address_ids),
                source_type="deterministic",
                evidence_found=True,
                ocr_confidence=(sum(confs) / len(confs)) if confs else None,
                bounding_boxes=[ln.line.box for ln in address_lines],
            )
            address_fv = FieldValue.extracted(
                joined, raw_value=joined, evidence=evidence
            )
        diag = {
            "supplier": [
                {k: v for k, v in c.items() if k != "line"} for c in supplier_cands
            ],
            "address_locators": address_ids,
            "address": [ln.text for ln in address_lines],
        }
        return supplier_fv, address_fv, diag

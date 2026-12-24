"""Deterministic rule-based field extractor (Milestone 2 baseline).

Runs over normalized OCR lines — no generative model involved. Every
heuristic is documented and conservative:

- A field is only populated when a keyword pattern AND a parseable value are
  found on the same line (amounts) or a shape parse succeeds (dates).
- Nothing found -> MISSING. Keyword found but value unparseable ->
  EXTRACTED_INVALID with the raw text preserved. Never a guess.
- Selection rules (all "reading order" = OCR line order):
  * total: last line matching a strong-total keyword ("grand total",
    "amount due", ...) with a parseable amount; else last plain "total"
    line that is not a subtotal line.
  * subtotal / tax / service_charge / discount_total: last keyword line with
    a parseable amount.
  * invoice_or_receipt_number: FIRST match of "<invoice|receipt|bill|...>
    (no|number|#|:)" whose token contains a digit; else first "#<token>".
  * document_date: first parseable date on a date-keyword line; else first
    parseable date anywhere; conflicting extra dates -> ambiguity warning.
  * supplier_name: within the first K text lines of page 0, first line with
    a company-suffix/business-type hint; else first sufficiently alphabetic
    line; keyword lines (date/number/amount) excluded.
  * supplier_address: up to 3 consecutive lines after the supplier line
    matching address hints (street words or a 4-6 digit postcode with
    comma/length context); keyword lines excluded.
  * currency: only from an unambiguous token detected on a selected amount
    line via a guarded word/symbol scan ("RM"->MYR, "Rp"->IDR). A lone
    "$"/"¥" stays MISSING and is flagged ambiguous. Conflicting codes across
    lines -> MISSING + warning.
  * line_items: NOT extracted by this baseline (stays MISSING; documented
    limitation — layout-aware extraction is Milestone 4 scope).
- Amounts: the LAST amount-looking token of a keyword line is used (receipt
  convention "LABEL ... 45.00"); tokens directly followed by '%' are skipped
  ("GST 6% 2.26" -> 2.26); lines matching receipt-number keywords are never
  amount sources ("TAX INVOICE #123" cannot become tax=123).

All raw values, source lines, boxes and OCR line confidences are attached as
field evidence; rejected candidates are listed in diagnostics.
"""

from __future__ import annotations

import re
import time
from dataclasses import dataclass, field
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

__all__ = ["RuleBasedConfig", "RuleBasedExtractor"]

# --- keyword patterns (applied to casefolded line text) --------------------

_TOTAL_STRONG_RE = re.compile(
    r"(grand\s+total|total\s+amount|amount\s+due|net\s+total|final\s+total|"
    r"total\s+due|balance\s+due|net\s+amount|合计|应付|jumlah\s+bersih)"
)
_TOTAL_PLAIN_RE = re.compile(r"(total|jumlah|总额|合计数)")
_SUBTOTAL_RE = re.compile(r"sub\s*-?\s*total")
_TAX_RE = re.compile(r"\b(tax|vat|gst|sst|sales\s+tax|service\s+tax|impuesto|tva|mwst|税)\b")
_SERVICE_RE = re.compile(r"\bservice\b|\bsrv\s*charge\b|service\s*charge")
_DISCOUNT_RE = re.compile(r"\b(discount|disc|deduction|potongan|rabatt|less\s+amount)\b")
_RECEIPT_NO_RE = re.compile(
    r"(invoice|receipt|bill|check|cheque|folio|factura|inv)\s*"
    r"(?:no|number|num|#)?\s*[:#]?\s*([a-z0-9][a-z0-9\-/.]{2,})"
)
_HASH_NO_RE = re.compile(r"#\s*([a-z0-9][a-z0-9\-/.]{2,})")
_DATE_KEYWORD_RE = re.compile(r"\b(date|tarikh|tanggal|日期|日付|tgl)\b")
_COMPANY_HINT_RE = re.compile(
    r"\b(sdn\.?\s*bhd|bhd|llc|ltd|limited|inc|gmbh|pte|pty|corp|corporation|company|co)\b"
    r"|(enterprise|trading|store|mart|market|supermarket|hypermarket|grocery|"
    r"restaurant|cafe|coffee|hotel|pharmacy|bookstore|hardware|electric|electrical|"
    r"furniture|stationery|bakery|kiosk|kedai|warung|butik|shop)"
)
_ADDRESS_HINT_RE = re.compile(
    r"\b(jalan|jln|road|rd|street|st|ave|avenue|blvd|boulevard|drive|lane|taman|"
    r"bandar|kota|square|plaza|mall|building|blk|lot|tingkat|level|floor|"
    r"postcode|postal)\b"
)
_POSTCODE_RE = re.compile(r"\b\d{4,6}\b")
#: Contact lines (phone/fax/email/web) are never part of an address block.
_CONTACT_RE = re.compile(
    r"\b(tel|telephone|phone|fon|fax|email|e-mail|mobile|hp|whatsapp)\b|www\.|https?:"
)

#: Amount-looking token (on casefolded text). Only *symbol* prefixes are part
#: of the amount span; alphabetic currency words (RM, Rp, ...) are detected
#: separately with word-boundary guards so that English word tails can never
#: be swallowed ("SUBTOTAL 37.70" -> "37.70", "TOTAL DUE 10.05" -> "10.05").
_AMOUNT_TOKEN_RE = re.compile(r"(?:[$¥€£₹]\s*)?\d[\d.,]*\d|\b\d+\b")

#: Conservative currency-token scan for keyword lines: known unambiguous
#: words (word-boundary guarded) or currency symbols. "TRY"/"R" are excluded
#: (English-word collisions); ambiguous symbols are reported, never resolved.
_CURRENCY_WORD_ALTERNATIVES = (
    "rm|rp|usd|myr|idr|eur|gbp|sgd|aud|cad|jpy|cny|thb|php|inr|vnd|krw|brl|"
    "chf|zar|mxn|pln|sek|nzd|hkd|twd|aed|sar|rub"
)
_CURRENCY_LINE_RE = re.compile(
    rf"(?<![a-z0-9])(?:{_CURRENCY_WORD_ALTERNATIVES})(?![a-z0-9])|[$¥€£₹₫₩₱₺₽]"
)

_DATE_SHAPE_RE = re.compile(
    r"\d{4}[./-]\d{1,2}[./-]\d{1,2}"
    r"|\d{1,2}[./-]\d{1,2}[./-]\d{2,4}"
    r"|\d{1,2}\s+[a-z]{3,9}\.?,?\s+\d{2,4}"
    r"|[a-z]{3,9}\.?\s+\d{1,2},?\s+\d{4}"
    r"|\d{4}年\d{1,2}月\d{1,2}日"
    r"|(?<!\d)\d{8}(?!\d)"
)

_AMOUNT_KEYWORD_ANY_RE = re.compile(
    r"(total|tax|vat|gst|sst|discount|service|subtotal|cash|change|amount|balance)"
)


@dataclass(frozen=True)
class RuleBasedConfig:
    money_policy: MoneyParsePolicy = field(default_factory=MoneyParsePolicy)
    date_formats: tuple[str, ...] = DEFAULT_DATE_FORMATS
    #: How many leading non-empty lines of page 0 are supplier candidates.
    supplier_top_lines: int = 5
    #: Window (lines after supplier) searched for the address.
    address_window: int = 8
    #: Document type assumption for this baseline (not a classification).
    document_type: DocumentType = DocumentType.RECEIPT


@dataclass
class _LineRef:
    page: int
    idx: int
    text: str  # whitespace-normalized original casing
    lowered: str
    line: OcrLine

    @property
    def locator(self) -> str:
        return f"p{self.page}:l{self.idx}"


@dataclass
class _Candidate:
    ref: _LineRef
    raw: str  # slice of the original line text
    span: tuple[int, int]


class RuleBasedExtractor(ExtractionBackend):
    name = "rule_based"
    version = "0.1.0"
    requires_ocr = True

    def __init__(self, config: RuleBasedConfig | None = None):
        self.config = config or RuleBasedConfig()

    # -- public API ----------------------------------------------------------

    def extract(
        self, ingested: IngestedDocument, ocr: OcrDocument | None
    ) -> ExtractionOutput:
        if ocr is None:
            raise ValueError(f"{self.name} requires an OCR document")
        t0 = time.perf_counter()
        cfg = self.config
        refs = self._collect_lines(ocr)
        issues: list[ValidationIssue] = []
        diagnostics: dict[str, Any] = {"candidates": {}, "line_count": len(refs)}

        if not refs:
            issues.append(
                ValidationIssue(
                    code=IssueCodes.EMPTY_OCR_OUTPUT,
                    message="OCR produced no text lines; all fields left MISSING",
                    severity=IssueSeverity.WARNING,
                )
            )

        receipt_no_idx = {i for i, r in enumerate(refs) if self._is_receipt_no_line(r.lowered)}

        total_fv, total_diag, total_cur = self._extract_amount_field(
            refs, issues, kind="total"
        )
        subtotal_fv, subtotal_diag, subtotal_cur = self._extract_amount_field(
            refs, issues, kind="subtotal"
        )
        tax_fv, tax_diag, tax_cur = self._extract_amount_field(refs, issues, kind="tax")
        service_fv, service_diag, service_cur = self._extract_amount_field(
            refs, issues, kind="service_charge"
        )
        discount_fv, discount_diag, discount_cur = self._extract_amount_field(
            refs, issues, kind="discount_total"
        )
        diagnostics["candidates"].update(
            {
                "total": total_diag,
                "subtotal": subtotal_diag,
                "tax": tax_diag,
                "service_charge": service_diag,
                "discount_total": discount_diag,
            }
        )

        number_fv, number_diag = self._extract_receipt_number(refs, issues)
        date_fv, date_diag = self._extract_date(refs, issues)
        supplier_fv, address_fv, text_diag = self._extract_supplier_and_address(refs)
        currency_fv = self._derive_currency(
            {"total": total_cur, "subtotal": subtotal_cur, "tax": tax_cur,
             "service_charge": service_cur, "discount_total": discount_cur},
            issues,
        )
        diagnostics["candidates"].update(
            {"invoice_or_receipt_number": number_diag, "document_date": date_diag,
             "text_fields": text_diag}
        )
        diagnostics["receipt_number_lines"] = sorted(refs[i].locator for i in receipt_no_idx)

        duration_ms = (time.perf_counter() - t0) * 1000
        doc = ExtractedDocument(
            document_id=ingested.document_id,
            document_type=cfg.document_type,
            supplier_name=supplier_fv,
            supplier_address=address_fv,
            invoice_or_receipt_number=number_fv,
            document_date=date_fv,
            currency=currency_fv,
            subtotal=subtotal_fv,
            tax=tax_fv,
            service_charge=service_fv,
            discount_total=discount_fv,
            total=total_fv,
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
                    "ocr_line_count": ocr.line_count,
                    # Runtime-selected OCR candidate per page (serving metadata;
                    # no extraction decision depends on it).
                    "ocr_selected_candidates": [
                        page.preprocess.get("candidate") for page in ocr.pages
                    ],
                    "page_count": ingested.page_count,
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
        )
        return ExtractionOutput(document=doc, diagnostics=diagnostics)

    # -- helpers -------------------------------------------------------------

    @staticmethod
    def _collect_lines(ocr: OcrDocument) -> list[_LineRef]:
        refs: list[_LineRef] = []
        for page_number, idx, line in ocr.iter_lines():
            text = normalize_whitespace(line.text)
            if text:
                refs.append(_LineRef(page=page_number, idx=idx, text=text,
                                     lowered=text.casefold(), line=line))
        return refs

    @staticmethod
    def _is_receipt_no_line(lowered: str) -> bool:
        return bool(_RECEIPT_NO_RE.search(lowered) or _HASH_NO_RE.search(lowered))

    def _evidence(self, ref: _LineRef, span: tuple[int, int] | None = None) -> FieldEvidence:
        source = ref.text[span[0] : span[1]] if span else ref.text
        return FieldEvidence(
            method=f"{self.name}:v{self.version}",
            source_text=source,
            locator=ref.locator,
            source_type="ocr",
            evidence_found=True,
            ocr_confidence=ref.line.confidence,
            bounding_boxes=[ref.line.box],
        )

    # -- amounts -------------------------------------------------------------

    def _amount_spans(self, ref: _LineRef) -> list[tuple[int, int]]:
        """Spans of amount-like tokens on the line, '%' suffixes excluded."""
        out: list[tuple[int, int]] = []
        for m in _AMOUNT_TOKEN_RE.finditer(ref.lowered):
            end = m.end()
            if end < len(ref.lowered) and ref.lowered[end] == "%":
                continue
            out.append((m.start(), end))
        return out

    def _extract_amount_field(
        self, refs: list[_LineRef], issues: list[ValidationIssue], *, kind: str
    ) -> tuple[FieldValue[Any], list[dict[str, Any]], dict[str, Any] | None]:
        """Keyword-driven amount extraction for one field kind.

        Returns (field_value, candidate_diagnostics, currency_info) where
        currency_info describes the currency token found on the selected line.
        """
        cfg = self.config
        valid: list[tuple[_Candidate, Any, str | None, bool]] = []
        invalid: list[_Candidate] = []
        seen: list[dict[str, Any]] = []
        for ref in refs:
            if not self._keyword_match(kind, ref.lowered):
                continue
            if self._is_receipt_no_line(ref.lowered):
                continue  # "TAX INVOICE #123" is not a tax amount line
            spans = self._amount_spans(ref)
            if not spans:
                continue  # keyword without an amount -> not a candidate
            start, end = spans[-1]  # receipt convention: amount is last
            raw = ref.text[start:end]
            cand = _Candidate(ref=ref, raw=raw, span=(start, end))
            result = parse_money(raw, policy=cfg.money_policy)
            seen.append({"locator": ref.locator, "raw": raw, "ok": result.ok,
                         "ambiguous": result.ambiguous})
            if result.ok:
                if result.ambiguous:
                    issues.append(
                        ValidationIssue(
                            field=kind,
                            code=IssueCodes.AMBIGUOUS_AMOUNT,
                            message=(
                                f"amount {raw!r} at {ref.locator} parsed under the "
                                "configured policy but its shape is ambiguous"
                            ),
                            severity=IssueSeverity.WARNING,
                        )
                    )
                is_strong = bool(kind == "total" and _TOTAL_STRONG_RE.search(ref.lowered))
                valid.append((cand, result.amount, self._line_currency(ref), is_strong))
            else:
                invalid.append(cand)

        if valid:
            # Selection (documented): for totals, the LAST strong-keyword
            # candidate wins; otherwise the last candidate in reading order.
            pool = [v for v in valid if v[3]] if kind == "total" else []
            cand, amount, cur_info, _ = (pool or valid)[-1]
            fv = FieldValue.extracted(
                amount,
                raw_value=cand.raw,
                evidence=self._evidence(cand.ref, cand.span),
            )
            return fv, seen, cur_info
        if invalid:
            # Keyword lines exist but no amount parsed: keep the last raw text
            # as EXTRACTED_INVALID; never fall back to a guess.
            cand = invalid[-1]
            issues.append(
                ValidationIssue(
                    field=kind,
                    code=IssueCodes.UNPARSEABLE_AMOUNT,
                    message=f"{kind} keyword at {cand.ref.locator} but {cand.raw!r} is unparseable",
                )
            )
            return (
                FieldValue.invalid(cand.raw, evidence=self._evidence(cand.ref, cand.span)),
                seen,
                None,
            )
        return FieldValue.missing(), seen, None

    @staticmethod
    def _keyword_match(kind: str, lowered: str) -> bool:
        if kind == "total":
            if _SUBTOTAL_RE.search(lowered):
                # "SUB TOTAL" lines belong to subtotal, even though they
                # contain the token "total".
                return False
            return bool(_TOTAL_STRONG_RE.search(lowered) or _TOTAL_PLAIN_RE.search(lowered))
        if kind == "subtotal":
            return bool(_SUBTOTAL_RE.search(lowered))
        if kind == "tax":
            return bool(_TAX_RE.search(lowered))
        if kind == "service_charge":
            return bool(_SERVICE_RE.search(lowered))
        if kind == "discount_total":
            return bool(_DISCOUNT_RE.search(lowered))
        raise ValueError(f"unknown amount kind {kind!r}")

    @staticmethod
    def _line_currency(ref: _LineRef) -> dict[str, Any] | None:
        """Scan one line for a currency token (guarded words/symbols).

        Matching runs on the casefolded text; the recorded token preserves
        the original casing (evidence honesty).
        """
        m = _CURRENCY_LINE_RE.search(ref.lowered)
        if m is None:
            return None
        token = ref.text[m.start() : m.end()]
        res = normalize_currency(token)
        return {
            "token": token,
            "code": res.code if (res.ok and not res.ambiguous) else None,
            "ambiguous": bool(res.ambiguous),
        }

    # -- receipt number ------------------------------------------------------

    def _extract_receipt_number(
        self, refs: list[_LineRef], issues: list[ValidationIssue]
    ) -> tuple[FieldValue[Any], list[dict[str, Any]]]:
        seen: list[dict[str, Any]] = []
        for ref in refs:
            for regex, group in ((_RECEIPT_NO_RE, 2), (_HASH_NO_RE, 1)):
                m = regex.search(ref.lowered)
                if not m:
                    continue
                start, end = m.span(group)
                token = ref.text[start:end].strip()
                has_digit = any(c.isdigit() for c in token)
                seen.append({"locator": ref.locator, "raw": token, "ok": has_digit})
                if has_digit:
                    return (
                        FieldValue.extracted(
                            normalize_whitespace(token),
                            raw_value=token,
                            evidence=self._evidence(ref, (start, end)),
                        ),
                        seen,
                    )
        if seen:
            issues.append(
                ValidationIssue(
                    field="invoice_or_receipt_number",
                    code=IssueCodes.SCHEMA_VALIDATION,
                    message="number-like tokens found but none contains a digit; left MISSING",
                    severity=IssueSeverity.WARNING,
                )
            )
        return FieldValue.missing(), seen

    # -- date ----------------------------------------------------------------

    def _extract_date(
        self, refs: list[_LineRef], issues: list[ValidationIssue]
    ) -> tuple[FieldValue[Any], list[dict[str, Any]]]:
        cfg = self.config
        seen: list[dict[str, Any]] = []
        keyword_hit = None
        first_hit = None
        for ref in refs:
            for m in _DATE_SHAPE_RE.finditer(ref.lowered):
                raw = ref.text[m.start() : m.end()]
                result = parse_date(raw, preferred_formats=cfg.date_formats)
                seen.append({"locator": ref.locator, "raw": raw, "ok": result.ok,
                             "value": result.value.isoformat() if result.ok else None})
                if not result.ok:
                    continue
                hit = (ref, raw, m.span(), result)
                if _DATE_KEYWORD_RE.search(ref.lowered) and keyword_hit is None:
                    keyword_hit = hit
                if first_hit is None:
                    first_hit = hit
        chosen = keyword_hit or first_hit
        if chosen is None:
            if seen:
                issues.append(
                    ValidationIssue(
                        field="document_date",
                        code=IssueCodes.UNPARSEABLE_DATE,
                        message="date-shaped tokens found but none parsed; left MISSING",
                        severity=IssueSeverity.WARNING,
                    )
                )
            return FieldValue.missing(), seen
        ref, raw, span, result = chosen
        if result.ambiguous:
            issues.append(
                ValidationIssue(
                    field="document_date",
                    code=IssueCodes.AMBIGUOUS_DATE,
                    message=(
                        f"{raw!r} at {ref.locator} resolved via format preference "
                        f"({result.matched_format}); alternatives exist"
                    ),
                    severity=IssueSeverity.WARNING,
                )
            )
        distinct = {e["value"] for e in seen if e["ok"]}
        if len(distinct) > 1:
            issues.append(
                ValidationIssue(
                    field="document_date",
                    code=IssueCodes.AMBIGUOUS_DATE,
                    message=f"multiple distinct dates on document: {sorted(distinct)}",
                    severity=IssueSeverity.WARNING,
                )
            )
        return (
            FieldValue.extracted(result.value, raw_value=raw, evidence=self._evidence(ref, span)),
            seen,
        )

    # -- supplier name / address ----------------------------------------------

    def _extract_supplier_and_address(
        self, refs: list[_LineRef]
    ) -> tuple[FieldValue[Any], FieldValue[Any], dict[str, Any]]:
        cfg = self.config
        diag: dict[str, Any] = {"supplier_candidates": [], "address_lines": []}
        page0 = [r for r in refs if r.page == 0]
        top = page0[: max(cfg.supplier_top_lines, 1)]

        supplier_ref = None
        for ref in top:
            if self._is_excluded_text_line(ref):
                continue
            diag["supplier_candidates"].append({"locator": ref.locator, "text": ref.text})
            if _COMPANY_HINT_RE.search(ref.lowered):
                supplier_ref = ref
                break
        if supplier_ref is None:
            for ref in top:
                if self._is_excluded_text_line(ref):
                    continue
                letters = sum(c.isalpha() for c in ref.text)
                if len(ref.text) >= 4 and letters / len(ref.text) >= 0.6:
                    supplier_ref = ref
                    break

        supplier_fv: FieldValue[Any] = FieldValue.missing()
        if supplier_ref is not None:
            supplier_fv = FieldValue.extracted(
                supplier_ref.text, evidence=self._evidence(supplier_ref)
            )

        # Address: consecutive hint lines following the supplier line.
        address_fv: FieldValue[Any] = FieldValue.missing()
        if supplier_ref is not None and supplier_ref in page0:
            start_idx = page0.index(supplier_ref) + 1
        else:
            start_idx = 0
        window = page0[start_idx : start_idx + max(cfg.address_window, 1)]
        collected: list[_LineRef] = []
        for ref in window:
            if self._is_excluded_text_line(ref):
                break
            is_hint = bool(_ADDRESS_HINT_RE.search(ref.lowered)) or (
                bool(_POSTCODE_RE.search(ref.text))
                and ("," in ref.text or len(ref.text) >= 12)
            )
            if is_hint:
                collected.append(ref)
                if len(collected) == 3:
                    break
            elif collected:
                break  # address block ended
        if collected:
            joined = " ".join(r.text for r in collected)
            diag["address_lines"] = [r.locator for r in collected]
            confs = [r.line.confidence for r in collected if r.line.confidence is not None]
            address_fv = FieldValue.extracted(
                joined,
                raw_value=joined,
                evidence=FieldEvidence(
                    method=f"{self.name}:v{self.version}",
                    source_text=joined[:120],
                    locator=",".join(r.locator for r in collected),
                    source_type="ocr",
                    evidence_found=True,
                    ocr_confidence=(sum(confs) / len(confs)) if confs else None,
                    bounding_boxes=[r.line.box for r in collected],
                ),
            )
        return supplier_fv, address_fv, diag

    def _is_excluded_text_line(self, ref: _LineRef) -> bool:
        lowered = ref.lowered
        if self._is_receipt_no_line(lowered):
            return True
        if _CONTACT_RE.search(lowered):
            return True
        if _DATE_KEYWORD_RE.search(lowered) or _DATE_SHAPE_RE.search(lowered):
            return True
        if _AMOUNT_KEYWORD_ANY_RE.search(lowered) and self._amount_spans(ref):
            return True
        return False

    # -- currency -------------------------------------------------------------

    def _derive_currency(
        self, infos: dict[str, dict[str, Any] | None], issues: list[ValidationIssue]
    ) -> FieldValue[Any]:
        """Derive document currency from tokens found on selected amount lines.

        A single unambiguous code -> EXTRACTED. Ambiguous symbols ("$") or
        conflicting codes -> MISSING + warning. Nothing found -> MISSING.
        """
        found = {kind: info for kind, info in infos.items() if info}
        if not found:
            return FieldValue.missing()
        codes = {
            kind: info["code"] for kind, info in found.items() if info["code"]
        }
        ambiguous_symbol = any(info["ambiguous"] for info in found.values())
        distinct = set(codes.values())
        if len(distinct) == 1 and not ambiguous_symbol:
            code = next(iter(distinct))
            kind = next(k for k, v in codes.items() if v == code)
            token = found[kind]["token"]
            return FieldValue.extracted(
                code,
                raw_value=token,
                evidence=FieldEvidence(
                    method=f"{self.name}:v{self.version}",
                    source_text=token,
                    locator=f"currency_token_on:{kind}",
                    source_type="ocr",
                    evidence_found=True,
                ),
            )
        tokens = sorted({info["token"] for info in found.values()})
        issues.append(
            ValidationIssue(
                field="currency",
                code=IssueCodes.AMBIGUOUS_CURRENCY,
                message=(
                    f"currency tokens {tokens} are ambiguous or conflicting; "
                    "currency left MISSING (never guessed)"
                ),
                severity=IssueSeverity.WARNING,
            )
        )
        return FieldValue.missing()

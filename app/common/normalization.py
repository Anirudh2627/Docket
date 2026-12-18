"""Deterministic normalization and parsing utilities for Docket data contracts.

Design rules (see docs/datasets.md and experiments/NOTES.md):

1. Money is represented exactly with :class:`decimal.Decimal`. Floats are never
   used as an intermediate representation for monetary values.
2. Parsing functions do not raise on bad input; they return typed result
   objects with an ``error`` field so callers can convert failures into
   validation issues instead of crashing or silently guessing.
3. Ambiguous inputs (e.g. "1.234" without a locale/currency hint) are flagged
   with ``ambiguous=True``. Callers decide whether a documented convention
   resolves the ambiguity; the parser itself never hides it.
4. All text normalization is Unicode NFKC based so that full-width characters
   common in CJK receipts fold to their ASCII equivalents.
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass
from datetime import date, datetime
from decimal import Decimal, InvalidOperation

__all__ = [
    "CurrencyParseResult",
    "DateParseResult",
    "MoneyParsePolicy",
    "MoneyParseResult",
    "ZERO_DECIMAL_CURRENCIES",
    "clean_date_string",
    "normalize_currency",
    "normalize_text",
    "normalize_whitespace",
    "parse_date",
    "parse_money",
    "strip_amount_labels",
]

# ---------------------------------------------------------------------------
# Text
# ---------------------------------------------------------------------------

_WHITESPACE_RE = re.compile(r"\s+")


def normalize_whitespace(text: str) -> str:
    """NFKC-normalize, collapse all whitespace runs to one space, and strip."""
    return _WHITESPACE_RE.sub(" ", unicodedata.normalize("NFKC", text)).strip()


_PUNCTUATION_RE = re.compile(r"[^\w\s]", re.UNICODE)


def normalize_text(
    text: str,
    *,
    casefold: bool = True,
    strip_punctuation: bool = False,
) -> str:
    """Normalization used when *comparing* text fields (matching policy).

    Stored values keep their original casing; this function is for evaluation
    and agreement checks, where the comparison policy must be documented.
    """
    out = normalize_whitespace(text)
    if strip_punctuation:
        out = _PUNCTUATION_RE.sub(" ", out)
        out = _WHITESPACE_RE.sub(" ", out).strip()
    if casefold:
        out = out.casefold()
    return out


# ---------------------------------------------------------------------------
# Currency
# ---------------------------------------------------------------------------

#: Currencies that have no minor decimal unit in practice. For these, a single
#: "." or "," inside a number is a thousands separator, never a decimal point.
ZERO_DECIMAL_CURRENCIES = frozenset(
    {"IDR", "VND", "KRW", "JPY", "CLP", "PYG", "ISK", "UGX", "RWF", "DJF", "KMF", "XOF", "XAF"}
)

# Unambiguous symbols / tokens -> ISO 4217 code.
_CURRENCY_TOKENS: dict[str, str] = {
    "RM": "MYR",
    "RP": "IDR",
    "RP.": "IDR",
    "€": "EUR",
    "EUR": "EUR",
    "£": "GBP",
    "GBP": "GBP",
    "₹": "INR",
    "INR": "INR",
    "S$": "SGD",
    "SGD": "SGD",
    "MYR": "MYR",
    "IDR": "IDR",
    "USD": "USD",
    "R$": "BRL",
    "BRL": "BRL",
    "A$": "AUD",
    "AUD": "AUD",
    "NZ$": "NZD",
    "NZD": "NZD",
    "HK$": "HKD",
    "HKD": "HKD",
    "CHF": "CHF",
    "₣": "CHF",
    "CNY": "CNY",
    "元": "CNY",
    "¥": "JPY",  # resolved as ambiguous below (JPY or CNY)
    "₩": "KRW",
    "KRW": "KRW",
    "JPY": "JPY",
    "THB": "THB",
    "฿": "THB",
    "PHP": "PHP",
    "₱": "PHP",
    "₺": "TRY",
    "TRY": "TRY",
    "RUB": "RUB",
    "₽": "RUB",
    "ZAR": "ZAR",
    "R": "ZAR",
    "₫": "VND",
    "VND": "VND",
    "CAD": "CAD",
    "MXN": "MXN",
    "SEK": "SEK",
    "NOK": "NOK",
    "DKK": "DKK",
    "PLN": "PLN",
    "zł": "PLN",
}

# Symbols that map to more than one plausible currency. Never guessed.
_AMBIGUOUS_TOKENS: dict[str, tuple[str, ...]] = {
    "$": ("USD", "SGD", "MYR", "HKD", "AUD", "CAD", "NZD", "BRL"),
    "¥": ("JPY", "CNY"),
}

_KNOWN_CODES = frozenset(
    {
        "AED", "AUD", "BRL", "CAD", "CHF", "CLP", "CNY", "DJF", "DKK", "EUR",
        "GBP", "HKD", "IDR", "INR", "ISK", "JPY", "KMF", "KRW", "MXN", "MYR",
        "NGN", "NOK", "NZD", "PHP", "PLN", "PYG", "RUB", "RWF", "SAR", "SEK",
        "SGD", "THB", "TRY", "TWD", "UGX", "USD", "VND", "XAF", "XOF", "ZAR",
    }
)

_ISO_CODE_RE = re.compile(r"^[A-Z]{3}$")


@dataclass(frozen=True)
class CurrencyParseResult:
    """Outcome of currency normalization. Never a guessed code."""

    code: str | None
    ambiguous: bool = False
    error: str | None = None
    matched_token: str | None = None

    @property
    def ok(self) -> bool:
        return self.code is not None and self.error is None


def normalize_currency(raw: str | None) -> CurrencyParseResult:
    """Normalize a currency symbol or code to ISO 4217.

    - "$" alone is ambiguous (many currencies use it) -> ``code=None,
      ambiguous=True``. Callers may resolve it with a documented
      dataset-level hint via :func:`parse_money`, never silently here.
    - A 3-letter uppercase token that is not in the known-code list is still
      accepted (``ambiguous=True``) because ISO 4217 has more codes than we
      embed; anything else is an error.
    """
    if raw is None:
        return CurrencyParseResult(code=None, error="empty_input")
    text = normalize_whitespace(raw)
    if not text:
        return CurrencyParseResult(code=None, error="empty_input")

    if text in _AMBIGUOUS_TOKENS:
        return CurrencyParseResult(code=None, ambiguous=True, matched_token=text)

    if text in _CURRENCY_TOKENS:
        code = _CURRENCY_TOKENS[text]
        return CurrencyParseResult(code=code, matched_token=text)

    upper = text.upper()
    if upper in _AMBIGUOUS_TOKENS:
        return CurrencyParseResult(code=None, ambiguous=True, matched_token=text)
    if upper in _CURRENCY_TOKENS:
        return CurrencyParseResult(code=_CURRENCY_TOKENS[upper], matched_token=text)
    if _ISO_CODE_RE.match(upper):
        if upper in _KNOWN_CODES:
            return CurrencyParseResult(code=upper, matched_token=text)
        # Well-formed but unverified ISO code: accept, flag.
        return CurrencyParseResult(code=upper, ambiguous=True, matched_token=text)

    return CurrencyParseResult(code=None, error=f"unrecognized_currency:{text!r}")


def _detect_leading_currency(s: str) -> tuple[str | None, bool, str, str | None]:
    """Strip a leading currency token from ``s``.

    Returns ``(remaining, ambiguous, matched_token_or_None, code_or_None)``.
    """
    t = s.strip()
    # Longest token first so "S$" wins over "$".
    for token in sorted((*_CURRENCY_TOKENS, *_AMBIGUOUS_TOKENS), key=len, reverse=True):
        if t.startswith(token):
            rest = t[len(token) :].strip()
            # "Rp. 35.000" / "RM. 9.00": a period after the currency token is
            # punctuation, not a decimal point. Only strip it when whitespace
            # follows, so "$.50" keeps its decimal meaning.
            if rest.startswith(". ") or rest.startswith(".\t"):
                rest = rest[1:].strip()
            if rest and (rest[0].isdigit() or rest[0] in "(.-+"):
                if token in _AMBIGUOUS_TOKENS:
                    return rest, True, token, None
                return rest, False, token, _CURRENCY_TOKENS[token]
    upper = t.upper()
    for token in sorted((*_CURRENCY_TOKENS, *_AMBIGUOUS_TOKENS), key=len, reverse=True):
        if upper.startswith(token) and token.isalpha():
            rest = t[len(token) :].strip()
            if rest.startswith(". ") or rest.startswith(".\t"):
                rest = rest[1:].strip()
            if rest and (rest[0].isdigit() or rest[0] in "(.-+"):
                if token in _AMBIGUOUS_TOKENS:
                    return rest, True, token, None
                return rest, False, token, _CURRENCY_TOKENS[token]
    return t, False, None, None


# ---------------------------------------------------------------------------
# Money
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class MoneyParsePolicy:
    """Documented conventions for turning raw amount strings into Decimal.

    - ``decimal_separator="."`` / ``thousands_separator=","`` (western):
      separators are taken literally, no ambiguity is flagged.
    - Both ``None`` (auto): separator roles are inferred from the shape of the
      number and from ``currency_hint``; genuinely ambiguous shapes are
      flagged with ``ambiguous=True`` in the result.
    """

    decimal_separator: str | None = None
    thousands_separator: str | None = None
    currency_hint: str | None = None

    @staticmethod
    def western(currency_hint: str | None = None) -> MoneyParsePolicy:
        """'.' decimal, ',' thousands — used for SROIE (Malaysian receipts)."""
        return MoneyParsePolicy(
            decimal_separator=".", thousands_separator=",", currency_hint=currency_hint
        )

    @staticmethod
    def zero_decimal(currency: str) -> MoneyParsePolicy:
        """No minor unit (e.g. IDR): '.' and ',' are thousands separators."""
        return MoneyParsePolicy(currency_hint=currency)


@dataclass(frozen=True)
class MoneyParseResult:
    amount: Decimal | None
    currency: str | None = None
    ambiguous: bool = False
    error: str | None = None
    raw: str = ""
    matched_currency_token: str | None = None

    @property
    def ok(self) -> bool:
        return self.amount is not None and self.error is None


_AMOUNT_LABELS = (
    r"GRAND\s*TOTAL", r"NET\s*TOTAL", r"TOTAL\s*AMOUNT", r"SUB\s*-?\s*TOTAL",
    r"TOTAL", r"AMOUNT\s*DUE", r"AMOUNT", r"NET\s*SALES", r"NET", r"BALANCE\s*DUE",
    r"TOTAL\s*HARGA", r"HARGA", r"JUMLAH", r"合计", r"总额", r"金額", r"金额",
)
_AMOUNT_LABEL_RE = re.compile(
    r"(?:(?:" + "|".join(_AMOUNT_LABELS) + r")\s*[:：]?)|[*#=_\-]{2,}|[:：]",
    re.IGNORECASE,
)
_AMOUNT_CANDIDATE_RE = re.compile(r"\d[\d.,]*\d|\d")


def strip_amount_labels(text: str) -> str:
    """Remove label noise around an amount ('**TOTAL RM 9.00' -> 'RM 9.00').

    Only well-known label words/punctuation are removed; digits are untouched.
    """
    out = _AMOUNT_LABEL_RE.sub(" ", text)
    return normalize_whitespace(out)


def _parse_thousands_grouped(digits_with_sep: str, sep: str) -> str | None:
    """Validate a thousands-grouped string like '1,346,000'. Return digits."""
    groups = digits_with_sep.split(sep)
    if len(groups) < 2:
        return None
    if not groups[0].isdigit() or not (1 <= len(groups[0]) <= 3):
        return None
    for g in groups[1:]:
        if not g.isdigit() or len(g) != 3:
            return None
    return "".join(groups)


def parse_money(raw: str | None, *, policy: MoneyParsePolicy | None = None) -> MoneyParseResult:
    """Parse a raw amount string into an exact :class:`Decimal`.

    Handles currency symbols, accounting negatives ``(1.50)``, trailing signs,
    thousands/decimal separators per ``policy``, and zero-decimal currencies.
    Returns ``error`` instead of raising; sets ``ambiguous=True`` when the
    separator role was inferred rather than documented.
    """
    policy = policy or MoneyParsePolicy()
    if raw is None:
        return MoneyParseResult(amount=None, error="empty_input")
    text = normalize_whitespace(raw)
    if not text:
        return MoneyParseResult(amount=None, error="empty_input", raw=raw)

    # Currency symbol detection (leading token).
    text, sym_ambiguous, sym_token, sym_code = _detect_leading_currency(text)
    # Trailing code like "45.00 MYR".
    trailing_code = None
    m = re.search(r"([A-Za-z]{3})$", text)
    if m:
        cand = normalize_currency(m.group(1))
        if cand.ok and not cand.ambiguous:
            trailing_code = cand.code
            text = text[: m.start(1)].strip()

    # Sign handling: accounting parentheses or explicit minus.
    negative = False
    if text.startswith("(") and text.endswith(")"):
        negative = True
        text = text[1:-1].strip()
    if text.startswith("-"):
        negative = not negative
        text = text[1:].strip()
    elif text.endswith("-"):
        negative = not negative
        text = text[:-1].strip()
    if text.startswith("+"):
        text = text[1:].strip()

    # Trailing separator artifact ("40,000." seen in CORD gt_parse).
    text = text.rstrip(".,").strip() if re.search(r"\d[.,]+$", text) else text

    if not text:
        return MoneyParseResult(amount=None, error="empty_input", raw=raw)
    if not re.fullmatch(r"[\d.,]+", text):
        return MoneyParseResult(
            amount=None, error=f"unparseable_characters:{text!r}", raw=raw,
            currency=sym_code or trailing_code, matched_currency_token=sym_token,
        )

    has_dot, has_comma = "." in text, "," in text
    ambiguous = False
    hint = policy.currency_hint.upper() if policy.currency_hint else None
    hint_zero_decimal = hint in ZERO_DECIMAL_CURRENCIES

    int_part, frac_part = text, None

    if policy.decimal_separator and policy.thousands_separator:
        # Fully documented convention: apply literally.
        d, th = policy.decimal_separator, policy.thousands_separator
        if has_dot and has_comma:
            if d not in text or th not in text:
                return MoneyParseResult(amount=None, error="separator_conflict", raw=raw)
        if d in text:
            parts = text.split(d)
            if len(parts) != 2:
                return MoneyParseResult(amount=None, error="multiple_decimal_separators", raw=raw)
            int_part, frac_part = parts
            if th in int_part:
                digits = _parse_thousands_grouped(int_part, th)
                if digits is None:
                    return MoneyParseResult(
                        amount=None, error="inconsistent_thousands_grouping", raw=raw
                    )
                int_part = digits
        elif th in text:
            digits = _parse_thousands_grouped(text, th)
            if digits is None:
                return MoneyParseResult(
                    amount=None, error="inconsistent_thousands_grouping", raw=raw
                )
            int_part = digits
    elif has_dot and has_comma:
        # Auto: last occurring separator is the decimal separator.
        last_dot, last_comma = text.rfind("."), text.rfind(",")
        dec_sep = "." if last_dot > last_comma else ","
        thou_sep = "," if dec_sep == "." else "."
        head, _, tail = text.rpartition(dec_sep)
        digits = _parse_thousands_grouped(head, thou_sep)
        if digits is None:
            return MoneyParseResult(
                amount=None, error="inconsistent_thousands_grouping", raw=raw
            )
        int_part, frac_part = digits, tail
        if not (1 <= len(frac_part) <= 2) and hint_zero_decimal:
            # Zero-decimal currencies should not have decimal fractions.
            ambiguous = True
    else:
        sep = "." if has_dot else ("," if has_comma else None)
        if sep is None:
            int_part = text
        else:
            occurrences = text.count(sep)
            if occurrences >= 2:
                digits = _parse_thousands_grouped(text, sep)
                if digits is None:
                    return MoneyParseResult(
                        amount=None, error="inconsistent_thousands_grouping", raw=raw
                    )
                int_part = digits
            else:
                head, _, tail = text.partition(sep)
                if tail == "":
                    int_part = head  # "12." -> 12
                elif hint_zero_decimal:
                    if len(tail) == 3:
                        # IDR-style: separators group thousands; no minor unit.
                        int_part = head + tail
                    elif sep == "." and tail == "00":
                        # Explicit zero minor units with a dot ("58000.00"):
                        # exact, not a guess. A comma followed by "00" is not a
                        # valid thousands group ("123,00") and stays rejected.
                        int_part = head
                    else:
                        # A 1-2 digit non-zero fraction has no valid reading in
                        # a zero-decimal currency; refuse instead of guessing.
                        return MoneyParseResult(
                            amount=None,
                            error=f"zero_decimal_currency_with_fraction:{text!r}",
                            raw=raw,
                        )
                elif len(tail) == 3 and policy.decimal_separator is None:
                    # "1.234"/"1,234": thousands under US/MY convention, but a
                    # 3-decimal fraction is conceivable -> flag ambiguity.
                    int_part = head + tail
                    ambiguous = True
                elif len(tail) >= 4 and policy.decimal_separator is None and sep == ".":
                    # "1.2345": groups are never >3 digits, so '.' is decimal.
                    int_part, frac_part = head, tail
                else:
                    # 1-2 trailing digits -> decimal fraction ("12.50", "12,50").
                    int_part, frac_part = head, tail
                    if sep == "," and policy.decimal_separator is None:
                        # Comma decimal is a European convention; on a MY/US
                        # receipt "12,50" would more likely be malformed
                        # thousands. Acceptable, but flag for audit.
                        ambiguous = True

    if not int_part.isdigit():
        return MoneyParseResult(amount=None, error=f"unparseable_number:{raw!r}", raw=raw)
    canonical = int_part + (("." + frac_part) if frac_part else "")
    try:
        amount = Decimal(canonical)
    except InvalidOperation:  # pragma: no cover - guarded by isdigit checks
        return MoneyParseResult(amount=None, error=f"decimal_conversion_failed:{raw!r}", raw=raw)
    if negative:
        amount = -amount

    # Currency resolution: explicit symbol > trailing code > policy hint.
    currency = sym_code or trailing_code
    if sym_ambiguous:
        if policy.currency_hint:
            currency = policy.currency_hint.upper()  # documented hint resolves "$"
        else:
            ambiguous = True
    if currency is None and policy.currency_hint and not sym_ambiguous:
        # Hint applies only when no contradicting symbol was found; it is a
        # documented dataset-level convention, not a per-value guess.
        currency = policy.currency_hint.upper()

    return MoneyParseResult(
        amount=amount,
        currency=currency,
        ambiguous=ambiguous,
        raw=raw,
        matched_currency_token=sym_token,
    )


# ---------------------------------------------------------------------------
# Dates
# ---------------------------------------------------------------------------

#: Default candidate formats, tried in order. Ambiguity between day-first and
#: month-first numeric dates is *reported*, not hidden: the caller supplies a
#: documented dataset convention via ``preferred_formats``.
DEFAULT_DATE_FORMATS: tuple[str, ...] = (
    # ISO-like (unambiguous) first.
    "%Y-%m-%d",
    "%Y/%m/%d",
    # Day-first numeric (SROIE convention precedes month-first).
    "%d/%m/%Y",
    "%d-%m-%Y",
    "%d.%m.%Y",
    "%d/%m/%y",
    "%d-%m-%y",
    "%d.%m.%y",
    # Month-name variants (unambiguous day/month; several observed in real
    # SROIE GT: "28 MAR 18", "24-MAR-2018", "02/JAN/2017").
    "%d %b %Y",
    "%d %B %Y",
    "%d %b %y",
    "%d %B %y",
    "%d-%b-%Y",
    "%d-%B-%Y",
    "%d-%b-%y",
    "%d/%b/%Y",
    "%d/%B/%Y",
    "%d %b, %Y",
    "%d %B, %Y",
    "%b %d, %Y",
    "%B %d, %Y",
    "%b %d %Y",
    "%B %d %Y",
    "%Y年%m月%d日",
    # Month-first numeric last (only reachable when day-first cannot match).
    "%m/%d/%Y",
    "%m-%d-%Y",
    "%m/%d/%y",
)

_WEEKDAY_PREFIX_RE = re.compile(
    r"^(mon|tue|tues|wed|thu|thur|thurs|fri|sat|sun|"
    r"monday|tuesday|wednesday|thursday|friday|saturday|sunday)[\s.,]*",
    re.IGNORECASE,
)
_TIME_SUFFIX_RE = re.compile(r"\s+\d{1,2}:\d{2}(?::\d{2})?\s*(?:[APap]\.?[Mm]\.?)?$")
_DATE_LABEL_RE = re.compile(
    r"^(date|tarikh|tanggal|日期|日付|tgl)\s*[:：]\s*", re.IGNORECASE
)
_ORDINAL_RE = re.compile(r"(?<=\d)(st|nd|rd|th)\b", re.IGNORECASE)
_CJK_DATE_RE = re.compile(r"(\d{4})\s*年\s*(\d{1,2})\s*月\s*(\d{1,2})\s*日")
_COMPACT_DATE_RE = re.compile(r"^(\d{4})(\d{2})(\d{2})$")


def clean_date_string(raw: str) -> str:
    """Strip labels, weekday prefixes, time suffixes, ordinal markers and
    surrounding parentheses (accounting-style "(06-12-2016)" occurs in real
    SROIE ground truth)."""
    text = normalize_whitespace(raw)
    text = _DATE_LABEL_RE.sub("", text)
    text = _WEEKDAY_PREFIX_RE.sub("", text)
    text = _TIME_SUFFIX_RE.sub("", text)
    text = _ORDINAL_RE.sub("", text)
    text = normalize_whitespace(text)
    if len(text) > 2 and text.startswith("(") and text.endswith(")"):
        text = text[1:-1].strip()
    return text


@dataclass(frozen=True)
class DateParseResult:
    value: date | None
    matched_format: str | None = None
    ambiguous: bool = False
    error: str | None = None
    raw: str = ""
    #: All (format, date) pairs that matched, for diagnostics.
    alternatives: tuple[tuple[str, date], ...] = ()

    @property
    def ok(self) -> bool:
        return self.value is not None and self.error is None


#: Plausible year window for receipts/invoices. strptime's ``%Y`` is lenient and
#: will parse a 2-digit year ("18-03-19" -> year 19), which would shadow the
#: correct ``%y`` interpretation; the sanity window filters those matches out.
_YEAR_MIN, _YEAR_MAX = 1900, 2100


def _try_formats(text: str, formats: tuple[str, ...]) -> list[tuple[str, date]]:
    matches: list[tuple[str, date]] = []
    for fmt in formats:
        try:
            parsed = datetime.strptime(text, fmt).date()
        except ValueError:
            continue
        if not (_YEAR_MIN <= parsed.year <= _YEAR_MAX):
            continue
        matches.append((fmt, parsed))
    return matches


def parse_date(
    raw: str | None,
    *,
    preferred_formats: tuple[str, ...] = DEFAULT_DATE_FORMATS,
) -> DateParseResult:
    """Parse a date string under a documented format preference order.

    - The first format in ``preferred_formats`` that matches determines the
      value (this is how a dataset convention like SROIE's DD/MM/YYYY is
      applied).
    - If *other* formats also match with a **different** date, the result is
      flagged ``ambiguous=True`` — the convention resolved it, but the audit
      trail keeps the fact visible.
    - Invalid calendar dates ("31/02/2019") and unmatched strings produce
      ``error``; nothing is guessed.
    """
    if raw is None:
        return DateParseResult(value=None, error="empty_input")
    text = clean_date_string(raw)
    if not text:
        return DateParseResult(value=None, error="empty_input", raw=raw)

    # CJK: 2019年3月8日 -> 2019-3-8
    m = _CJK_DATE_RE.search(text)
    if m:
        y, mo, d = (int(g) for g in m.groups())
        try:
            if not (_YEAR_MIN <= y <= _YEAR_MAX):
                raise ValueError("year out of range")
            return DateParseResult(
                value=date(y, mo, d), matched_format="%Y年%m月%d日", raw=raw
            )
        except ValueError:
            return DateParseResult(value=None, error="invalid_calendar_date", raw=raw)

    # Compact 8-digit: try YYYYMMDD first, then DDMMYYYY (day-first matches
    # the dataset convention; real SROIE GT contains "25032018"). Under the
    # year plausibility window the two readings cannot both be valid, but we
    # still flag ambiguity defensively if that ever changes.
    m = _COMPACT_DATE_RE.match(text)
    if m:
        g0, g1, g2 = m.groups()  # (\d{4})(\d{2})(\d{2}) over the 8 digits
        readings: list[tuple[str, date]] = []
        candidates: list[tuple[str, int, int, int]] = [
            # YYYYMMDD: year = g0, month = g1, day = g2
            ("YYYYMMDD", int(g0), int(g1), int(g2)),
            # DDMMYYYY: day = first 2 of g0, month = last 2 of g0, year = g1+g2
            ("DDMMYYYY", int(g1 + g2), int(g0[2:4]), int(g0[:2])),
        ]
        for fmt, y, mo, d in candidates:
            if not (_YEAR_MIN <= y <= _YEAR_MAX):
                continue
            try:
                readings.append((fmt, date(y, mo, d)))
            except ValueError:
                continue
        if len(readings) == 1:
            fmt, value = readings[0]
            return DateParseResult(value=value, matched_format=fmt, raw=raw)
        if len(readings) > 1:
            fmt, value = readings[0]
            return DateParseResult(
                value=value, matched_format=fmt, ambiguous=True, raw=raw,
                alternatives=tuple(readings[1:]),
            )
        return DateParseResult(value=None, error="invalid_calendar_date", raw=raw)

    preferred = _try_formats(text, preferred_formats)
    others: list[tuple[str, date]] = []
    if preferred:
        chosen_fmt, chosen = preferred[0]
        # Look for conflicting interpretations among *all* default formats.
        all_matches = _try_formats(text, DEFAULT_DATE_FORMATS)
        others = [(f, d) for f, d in all_matches if d != chosen]
        # Also detect a literal-day/month conflict: formats that failed only
        # because day>12 vs month>12 are not alternatives; strptime already
        # filters those out.
        return DateParseResult(
            value=chosen,
            matched_format=chosen_fmt,
            ambiguous=bool(others),
            raw=raw,
            alternatives=tuple(others),
        )

    return DateParseResult(value=None, error=f"no_format_matched:{text!r}", raw=raw)

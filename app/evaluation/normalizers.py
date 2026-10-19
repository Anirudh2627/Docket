"""Field-wise comparison normalization for evaluation.

The evaluation contract is *exact match after documented normalization* —
this module defines that normalization per field type. Policies:

- Text fields (supplier name/address, receipt number): Unicode NFKC +
  whitespace collapse + casefold by default (``casefold_whitespace``);
  ``exact`` and ``casefold_nopunct`` are configurable alternatives. The
  chosen policy is recorded in the run config, never changed silently.
- Dates: compared as ISO-8601 calendar dates (parsing/normalization already
  happened at extraction time).
- Money: exact ``Decimal`` equality by default; ``amount_tolerance`` allows a
  documented absolute epsilon (e.g. for rounding-policy studies).
- Currency: case-insensitive ISO code comparison.
- Line items: comparison is NOT implemented in Milestone 3 (the baseline
  extractor does not produce them and a fair matcher needs order-insensitive
  alignment). Fields are reported as SKIPPED with an explicit reason rather
  than counted as missed — we do not measure what we cannot compare fairly.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from decimal import Decimal
from typing import Any, Literal

from app.common.normalization import normalize_text

__all__ = [
    "EvalNormalization",
    "LINE_ITEMS_SKIP_REASON",
    "normalize_for_comparison",
    "values_match",
]

EvalNormalization = Literal["exact", "casefold_whitespace", "casefold_nopunct"]

_TEXT_FIELDS = ("supplier_name", "supplier_address", "invoice_or_receipt_number")
_MONEY_FIELDS = (
    "subtotal", "tax", "service_charge", "discount_total",
    "other_adjustments", "total",
)

LINE_ITEMS_SKIP_REASON = "line_item_comparison_not_implemented_milestone3"


@dataclass(frozen=True)
class ComparisonPolicy:
    normalization: EvalNormalization = "casefold_whitespace"
    amount_tolerance: Decimal = Decimal("0")


def _normalize_text_value(text: str, policy: ComparisonPolicy) -> str:
    if policy.normalization == "exact":
        return text
    return normalize_text(
        text,
        casefold=True,
        strip_punctuation=(policy.normalization == "casefold_nopunct"),
    )


def normalize_for_comparison(
    field_name: str, value: Any, policy: ComparisonPolicy | None = None
) -> str | None:
    """Canonical comparable string for audit trails (None when no value)."""
    policy = policy or ComparisonPolicy()
    if value is None:
        return None
    if isinstance(value, date):
        return value.isoformat()
    if isinstance(value, Decimal):
        return str(value)
    if field_name == "currency":
        return str(value).upper()
    if field_name in _TEXT_FIELDS:
        return _normalize_text_value(str(value), policy)
    return str(value)


def values_match(
    field_name: str,
    pred_value: Any,
    gt_value: Any,
    policy: ComparisonPolicy | None = None,
) -> bool:
    """Exact match after documented normalization (with optional epsilon
    for money). Raises for line items — callers must SKIP them explicitly."""
    policy = policy or ComparisonPolicy()
    if field_name == "line_items":
        raise NotImplementedError(LINE_ITEMS_SKIP_REASON)
    if pred_value is None or gt_value is None:
        return pred_value is None and gt_value is None
    if field_name in _MONEY_FIELDS:
        pred_d, gt_d = Decimal(pred_value), Decimal(gt_value)
        return abs(pred_d - gt_d) <= policy.amount_tolerance
    if isinstance(gt_value, date) or isinstance(pred_value, date):
        return pred_value == gt_value
    pred_n = normalize_for_comparison(field_name, pred_value, policy)
    gt_n = normalize_for_comparison(field_name, gt_value, policy)
    return pred_n == gt_n

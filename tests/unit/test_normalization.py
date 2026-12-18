"""Unit tests for app.common.normalization.

All expectations here encode the *documented* normalization rules
(docs/datasets.md). Values marked "verified sample" were observed in real
dataset annotations fetched during Milestone 0 reconnaissance (SROIE key JSON,
CORD gt_parse via the official HF mirror) — the fixtures themselves in this
repo remain synthetic.
"""

from datetime import date
from decimal import Decimal

import pytest

from app.common.normalization import (
    DEFAULT_DATE_FORMATS,
    MoneyParsePolicy,
    clean_date_string,
    normalize_currency,
    normalize_text,
    normalize_whitespace,
    parse_date,
    parse_money,
    strip_amount_labels,
)


class TestWhitespaceAndText:
    def test_collapse_and_strip(self):
        assert normalize_whitespace("  A \t\n  B   ") == "A B"

    def test_nfkc_folds_fullwidth(self):
        # Full-width characters are common on CJK receipts.
        assert normalize_whitespace("Ｃｏｍｐａｎｙ") == "Company"

    def test_normalize_text_casefolds(self):
        assert normalize_text("  STARBUCKS   Store ") == "starbucks store"

    def test_normalize_text_keeps_case_when_disabled(self):
        assert normalize_text("AbC", casefold=False) == "AbC"

    def test_normalize_text_strips_punctuation_optionally(self):
        assert normalize_text("A.B. (Co),", strip_punctuation=True) == "a b co"


class TestCurrency:
    def test_rm_to_myr(self):
        r = normalize_currency("RM")
        assert r.ok and r.code == "MYR" and not r.ambiguous

    def test_rp_to_idr(self):
        r = normalize_currency("Rp")
        assert r.ok and r.code == "IDR"

    def test_dollar_alone_is_ambiguous_never_guessed(self):
        r = normalize_currency("$")
        assert r.code is None
        assert r.ambiguous

    def test_yen_symbol_ambiguous(self):
        r = normalize_currency("¥")
        assert r.code is None and r.ambiguous

    def test_iso_code_case_insensitive(self):
        assert normalize_currency("usd").code == "USD"

    def test_unknown_three_letter_accepted_but_flagged(self):
        r = normalize_currency("XYZ")
        assert r.code == "XYZ" and r.ambiguous

    @pytest.mark.parametrize("raw", ["", "   ", None, "dollar", "12"])
    def test_invalid_inputs(self, raw):
        r = normalize_currency(raw)
        assert r.code is None and r.error is not None


class TestMoneyWestern:
    """Policy used for SROIE: '.' decimal, ',' thousands (documented)."""

    WESTERN = MoneyParsePolicy.western()

    def test_simple(self):
        r = parse_money("4.95", policy=self.WESTERN)  # verified sample: SROIE total
        assert r.ok and r.amount == Decimal("4.95")

    def test_exact_decimal_representation(self):
        r = parse_money("4.95", policy=self.WESTERN)
        assert isinstance(r.amount, Decimal)
        assert r.amount.as_tuple() == Decimal("4.95").as_tuple()

    def test_thousands(self):
        r = parse_money("1,234.56", policy=self.WESTERN)
        assert r.ok and r.amount == Decimal("1234.56")

    def test_currency_symbol_detected(self):
        r = parse_money("RM 9.00", policy=self.WESTERN)  # verified sample shape
        assert r.ok and r.amount == Decimal("9.00") and r.currency == "MYR"

    def test_ambiguous_symbol_flagged_without_hint(self):
        r = parse_money("$4.95", policy=self.WESTERN)
        assert r.ok and r.amount == Decimal("4.95")
        assert r.currency is None and r.ambiguous

    def test_hint_resolves_ambiguous_symbol(self):
        r = parse_money("$4.95", policy=MoneyParsePolicy.western(currency_hint="MYR"))
        assert r.ok and r.currency == "MYR" and not r.ambiguous

    def test_explicit_policy_is_not_ambiguous(self):
        # Under an explicit western policy "." is *documented* as decimal.
        r = parse_money("1.234", policy=self.WESTERN)
        assert r.ok and r.amount == Decimal("1.234") and not r.ambiguous

    def test_accounting_negative(self):
        r = parse_money("(12.50)", policy=self.WESTERN)
        assert r.ok and r.amount == Decimal("-12.50")

    def test_trailing_minus(self):
        r = parse_money("3.00-", policy=self.WESTERN)
        assert r.ok and r.amount == Decimal("-3.00")

    def test_integer_with_trailing_dot(self):
        r = parse_money("12.", policy=self.WESTERN)
        assert r.ok and r.amount == Decimal("12")

    def test_zero(self):
        r = parse_money("0", policy=self.WESTERN)
        assert r.ok and r.amount == Decimal("0")

    @pytest.mark.parametrize(
        "raw",
        ["", "   ", None, "abc", "1.2.3", "12,34,567", "12.345,6.7", "--5", "1..2"],
    )
    def test_invalid_inputs_produce_errors_not_exceptions(self, raw):
        r = parse_money(raw, policy=self.WESTERN)
        assert not r.ok and r.amount is None and r.error


class TestMoneyAuto:
    """No documented separators: shapes are inferred and ambiguity flagged."""

    def test_dot_two_decimals(self):
        r = parse_money("12.50")
        assert r.ok and r.amount == Decimal("12.50") and not r.ambiguous

    def test_comma_two_decimals_is_flagged(self):
        # European decimal comma accepted but flagged under auto policy.
        r = parse_money("12,50")
        assert r.ok and r.amount == Decimal("12.50") and r.ambiguous

    def test_three_digit_tail_read_as_thousands_but_flagged(self):
        r = parse_money("1.234")
        assert r.ok and r.amount == Decimal("1234") and r.ambiguous

    def test_four_digit_tail_is_decimal(self):
        r = parse_money("1.2345")
        assert r.ok and r.amount == Decimal("1.2345")

    def test_both_separators_last_is_decimal(self):
        assert parse_money("1,234.56").amount == Decimal("1234.56")
        assert parse_money("1.234,56").amount == Decimal("1234.56")

    def test_repeated_separator_is_thousands(self):
        r = parse_money("1,346,000")
        assert r.ok and r.amount == Decimal("1346000") and not r.ambiguous


class TestMoneyZeroDecimalIDR:
    """Policy used for CORD (Indonesian receipts, IDR has no minor unit)."""

    IDR = MoneyParsePolicy.zero_decimal("IDR")

    def test_comma_thousands(self):
        r = parse_money("75,000", policy=self.IDR)  # verified sample: CORD price
        assert r.ok and r.amount == Decimal("75000") and r.currency == "IDR"

    def test_dot_thousands(self):
        r = parse_money("29.000", policy=self.IDR)
        assert r.ok and r.amount == Decimal("29000")

    def test_multiple_groups(self):
        # verified sample: CORD sub_total "1,346,000"
        r = parse_money("1,346,000", policy=self.IDR)
        assert r.ok and r.amount == Decimal("1346000")

    def test_trailing_dot_artifact(self):
        # verified sample: CORD menu price "40,000." (trailing dot in the wild)
        r = parse_money("40,000.", policy=self.IDR)
        assert r.ok and r.amount == Decimal("40000")

    def test_negative_adjustment(self):
        # verified sample: CORD sub_total.etc "-45"
        r = parse_money("-45", policy=self.IDR)
        assert r.ok and r.amount == Decimal("-45")

    def test_fraction_refused_not_guessed(self):
        # "29.50" has no valid IDR reading; must error, not become 2950.
        r = parse_money("29.50", policy=self.IDR)
        assert not r.ok and r.error and "zero_decimal" in r.error

    def test_comma_zero_tail_is_not_explicit_minor_units(self):
        # "123,00" is a malformed thousands group for IDR; it must not become
        # 123 or 12300 silently. This exact OCR error was accepted in Sprint 5.
        r = parse_money("123,00", policy=self.IDR)
        assert not r.ok and r.amount is None
        assert "zero_decimal" in (r.error or "")

    def test_explicit_zero_minor_units_accepted(self):
        # Real CORD annotations contain "58000.00" / "70000.00". A zero
        # fraction is exact, not a guess; non-zero fractions stay rejected.
        for raw in ("58000.00", "70000.00"):
            r = parse_money(raw, policy=self.IDR)
            assert r.ok and r.amount == Decimal(raw.split(".")[0])

    def test_currency_token_period_is_punctuation(self):
        # Real CORD annotation shape: "Rp. 35.000".
        r = parse_money("Rp. 35.000", policy=self.IDR)
        assert r.ok and r.amount == Decimal("35000") and r.currency == "IDR"
        # A period directly before digits is not stripped as punctuation.
        usd = parse_money("$0.50")
        assert usd.ok and usd.amount == Decimal("0.50")

    def test_inconsistent_grouping_rejected(self):
        r = parse_money("1.25.000", policy=self.IDR)
        assert not r.ok and r.error == "inconsistent_thousands_grouping"


class TestAmountLabels:
    def test_strip_total_label(self):
        assert strip_amount_labels("TOTAL: 45.00") == "45.00"

    def test_strip_stars_and_total(self):
        cleaned = strip_amount_labels("**TOTAL RM 9.00")
        r = parse_money(cleaned, policy=MoneyParsePolicy.western())
        assert r.ok and r.amount == Decimal("9.00") and r.currency == "MYR"

    def test_single_minus_preserved(self):
        assert "-45" in strip_amount_labels("ADJUSTMENT -45")


class TestDateClean:
    def test_label_removed(self):
        assert clean_date_string("DATE: 25/12/2018") == "25/12/2018"

    def test_malay_label_removed(self):
        assert clean_date_string("TARIKH: 25/12/2018") == "25/12/2018"

    def test_weekday_and_time_removed(self):
        assert clean_date_string("Mon, 3 Mar 2019 18:45") == "3 Mar 2019"

    def test_ordinal_removed(self):
        assert clean_date_string("March 3rd, 2019") == "March 3, 2019"


class TestParseDate:
    def test_unambiguous_day_first(self):
        r = parse_date("25/12/2018")  # verified sample: SROIE date
        assert r.ok and r.value == date(2018, 12, 25) and not r.ambiguous

    def test_day_first_convention_with_ambiguity_flag(self):
        r = parse_date("03/08/2019")
        assert r.ok and r.value == date(2019, 8, 3)  # default DD/MM preference
        assert r.ambiguous
        assert any(d == date(2019, 3, 8) for _, d in r.alternatives)

    def test_caller_convention_wins(self):
        r = parse_date("03/08/2019", preferred_formats=("%m/%d/%Y", "%d/%m/%Y"))
        assert r.ok and r.value == date(2019, 3, 8) and r.ambiguous

    def test_iso(self):
        r = parse_date("2019-03-08")
        assert r.ok and r.value == date(2019, 3, 8) and not r.ambiguous

    def test_two_digit_year_not_shadowed_by_lenient_year(self):
        # strptime %Y would read "19" as year 19; the plausibility window must
        # route "18-03-19" to %d-%m-%y instead.
        r = parse_date("18-03-19")
        assert r.ok and r.value == date(2019, 3, 18)
        assert r.matched_format == "%d-%m-%y"

    def test_month_name(self):
        assert parse_date("8 MARCH 2019").value == date(2019, 3, 8)
        assert parse_date("March 8, 2019").value == date(2019, 3, 8)

    def test_cjk(self):
        assert parse_date("2019年3月8日").value == date(2019, 3, 8)

    def test_compact(self):
        assert parse_date("20190308").value == date(2019, 3, 8)

    def test_month_first_only_match_is_confident(self):
        # 13 cannot be a month in DD/MM, so only MM/DD matches -> unambiguous.
        r = parse_date("12/13/2019")
        assert r.ok and r.value == date(2019, 12, 13) and not r.ambiguous

    def test_datetime_suffix(self):
        r = parse_date("2019-03-08 18:45")
        assert r.ok and r.value == date(2019, 3, 8)

    @pytest.mark.parametrize(
        "raw", [None, "", "   ", "not a date", "31/02/2019", "2019-13-01", "99/99/9999"]
    )
    def test_invalid_inputs(self, raw):
        r = parse_date(raw)
        assert not r.ok and r.value is None and r.error

    def test_implausible_year_rejected(self):
        r = parse_date("01/01/0050")
        assert not r.ok

    def test_default_formats_tuple_is_stable(self):
        # Guards against accidental reordering: DD/MM must precede MM/DD.
        assert DEFAULT_DATE_FORMATS.index("%d/%m/%Y") < DEFAULT_DATE_FORMATS.index("%m/%d/%Y")


class TestRealWorldSroieShapes:
    """Regression tests for date shapes observed in REAL SROIE ground truth
    (17 unparseable values found by running the adapter on the mirror,
    2026-10-16; shapes are dataset facts, values here are the GT strings)."""

    def test_month_name_two_digit_year(self):
        # "28 MAR 18", "30 DEC 17", "05 MAY 18", "15 JUN 18"
        assert parse_date("28 MAR 18").value == date(2018, 3, 28)
        assert parse_date("30 DEC 17").value == date(2017, 12, 30)
        assert parse_date("05 MAY 18").value == date(2018, 5, 5)

    def test_month_name_dashes(self):
        # "24-MAR-2018", "05-JAN-2017", "01-NOV-2017"
        assert parse_date("24-MAR-2018").value == date(2018, 3, 24)
        assert parse_date("05-JAN-2017").value == date(2017, 1, 5)

    def test_month_name_slashes(self):
        # "02/JAN/2017", "25/FEB/2017", "14/JUN/2017"
        assert parse_date("02/JAN/2017").value == date(2017, 1, 2)
        assert parse_date("14/JUN/2017").value == date(2017, 6, 14)

    def test_parenthesized_date(self):
        # "(06-12-2016)": accounting-style parens around a real GT date.
        r = parse_date("(06-12-2016)")
        assert r.ok and r.value == date(2016, 12, 6)  # day-first convention
        assert r.ambiguous  # month-first reading also exists

    def test_compact_day_first(self):
        # "25032018": year-first reading is implausible -> DDMMYYYY.
        r = parse_date("25032018")
        assert r.ok and r.value == date(2018, 3, 25)
        assert r.matched_format == "DDMMYYYY"
        assert not r.ambiguous

    def test_compact_year_first_still_works(self):
        r = parse_date("20190308")
        assert r.ok and r.value == date(2019, 3, 8)
        assert r.matched_format == "YYYYMMDD"
        assert not r.ambiguous

    def test_compact_invalid_both_ways(self):
        assert not parse_date("99999999").ok

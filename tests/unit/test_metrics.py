"""Unit tests for evaluation metrics and the runner (synthetic pairs only).

These tests are the specification of the outcome taxonomy and denominator
arithmetic. All documents are hand-built synthetic ExtractedDocuments — any
numbers here verify the *harness*, never an extraction system.
"""

from datetime import date
from decimal import Decimal

import pytest

from app.common.contracts import (
    DocumentType,
    ExtractedDocument,
    ExtractionMetadata,
    FieldValue,
)
from app.evaluation.metrics import (
    FieldOutcome,
    MissReason,
    compare_document,
    compare_field,
)
from app.evaluation.normalizers import ComparisonPolicy
from app.evaluation.runner import PredictionInput, evaluate_pairs, latency_stats

SROIE_ANNOTATED = ["supplier_name", "supplier_address", "document_date", "total"]


def gt_doc(**fields) -> ExtractedDocument:
    base = {
        "document_id": "sroie:X1",
        "document_type": DocumentType.RECEIPT,
        "metadata": ExtractionMetadata(
            backend="gt", is_ground_truth=True, annotated_fields=SROIE_ANNOTATED
        ),
    }
    base.update(fields)
    return ExtractedDocument(**base)


def pred_doc(**fields) -> ExtractedDocument:
    base = {
        "document_id": "file:X1:abc",
        "document_type": DocumentType.RECEIPT,
        "metadata": ExtractionMetadata(backend="rule_based"),
    }
    base.update(fields)
    return ExtractedDocument(**base)


def v_str(x: str) -> FieldValue[str]:
    return FieldValue[str].validated(x)


def v_money(x: str) -> FieldValue[Decimal]:
    return FieldValue[Decimal].validated(Decimal(x))


def v_date(x: str) -> FieldValue[date]:
    return FieldValue[date].validated(date.fromisoformat(x))


class TestFieldOutcomes:
    def test_correct_after_normalization(self):
        fc = compare_field(
            "supplier_name",
            v_str("  synthetic   MART "),
            v_str("Synthetic Mart"),
            annotated_fields=SROIE_ANNOTATED,
        )
        assert fc.outcome is FieldOutcome.CORRECT  # casefold + whitespace policy

    def test_exact_policy_is_case_sensitive(self):
        fc = compare_field(
            "supplier_name",
            v_str("Synthetic MART"),
            v_str("Synthetic Mart"),
            annotated_fields=SROIE_ANNOTATED,
            policy=ComparisonPolicy(normalization="exact"),
        )
        assert fc.outcome is FieldOutcome.INCORRECT

    def test_incorrect_value(self):
        fc = compare_field(
            "supplier_name", v_str("Other Shop"), v_str("Synthetic Mart"),
            annotated_fields=SROIE_ANNOTATED,
        )
        assert fc.outcome is FieldOutcome.INCORRECT
        assert fc.pred_normalized == "other shop" and fc.gt_normalized == "synthetic mart"

    def test_money_exact_numeric_equality(self):
        # Decimal("9.00") == Decimal("9.0") numerically -> CORRECT
        fc = compare_field(
            "total", v_money("9.0"), v_money("9.00"), annotated_fields=SROIE_ANNOTATED
        )
        assert fc.outcome is FieldOutcome.CORRECT

    def test_money_mismatch(self):
        fc = compare_field(
            "total", v_money("9.05"), v_money("9.00"), annotated_fields=SROIE_ANNOTATED
        )
        assert fc.outcome is FieldOutcome.INCORRECT

    def test_money_tolerance_configurable(self):
        fc = compare_field(
            "total", v_money("9.005"), v_money("9.00"),
            annotated_fields=SROIE_ANNOTATED,
            policy=ComparisonPolicy(amount_tolerance=Decimal("0.01")),
        )
        assert fc.outcome is FieldOutcome.CORRECT

    def test_date_comparison(self):
        fc = compare_field(
            "document_date", v_date("2018-12-25"), v_date("2018-12-25"),
            annotated_fields=SROIE_ANNOTATED,
        )
        assert fc.outcome is FieldOutcome.CORRECT
        fc2 = compare_field(
            "document_date", v_date("2018-12-24"), v_date("2018-12-25"),
            annotated_fields=SROIE_ANNOTATED,
        )
        assert fc2.outcome is FieldOutcome.INCORRECT

    def test_missed_reasons(self):
        gt = v_money("9.00")
        cases = [
            (FieldValue[Decimal].missing(), MissReason.NOT_EXTRACTED),
            (FieldValue[Decimal].unreadable("??"), MissReason.UNREADABLE),
            (FieldValue[Decimal].invalid("9.0O"), MissReason.INVALID),
            (FieldValue[Decimal].needs_review(), MissReason.NEEDS_REVIEW_NO_VALUE),
            (None, MissReason.PIPELINE_FAILURE),
        ]
        for pred, expected in cases:
            fc = compare_field(
                "total", pred, gt, annotated_fields=SROIE_ANNOTATED,
                pipeline_failed=pred is None,
            )
            assert fc.outcome is FieldOutcome.MISSED
            assert fc.miss_reason is expected, expected

    def test_gt_absent_semantics(self):
        gt_absent = FieldValue[Decimal].missing(raw_value="")
        fc_tn = compare_field(
            "total", FieldValue[Decimal].missing(), gt_absent,
            annotated_fields=SROIE_ANNOTATED,
        )
        assert fc_tn.outcome is FieldOutcome.CORRECT_ABSENT
        fc_fp = compare_field(
            "total", v_money("5.00"), gt_absent, annotated_fields=SROIE_ANNOTATED
        )
        assert fc_fp.outcome is FieldOutcome.FALSE_POSITIVE

    def test_unannotated_field_is_skipped_never_false_positive(self):
        # currency is not annotated by SROIE: a predicted value is NOT an error.
        fc = compare_field(
            "currency", FieldValue[str].extracted("MYR"), FieldValue[str].missing(),
            annotated_fields=SROIE_ANNOTATED,
        )
        assert fc.outcome is FieldOutcome.SKIPPED
        assert fc.skip_reason == "not_annotated_in_dataset"

    def test_gt_unparseable_excluded(self):
        gt_bad = FieldValue[date].invalid("99/99/9999")
        fc = compare_field(
            "document_date", v_date("2018-01-01"), gt_bad,
            annotated_fields=SROIE_ANNOTATED,
        )
        assert fc.outcome is FieldOutcome.GT_UNPARSEABLE

    def test_line_items_skipped_explicitly(self):
        fc = compare_field(
            "line_items", FieldValue.missing(), FieldValue.missing(),
            annotated_fields=["line_items"],
        )
        assert fc.outcome is FieldOutcome.SKIPPED
        assert "not_implemented" in fc.skip_reason

    def test_needs_review_with_value_is_compared(self):
        pred = FieldValue[Decimal].needs_review(value=Decimal("9.00"))
        fc = compare_field("total", pred, v_money("9.00"), annotated_fields=SROIE_ANNOTATED)
        assert fc.outcome is FieldOutcome.CORRECT


class TestDocumentComparison:
    def make_pair(self, *, total_pred="39.96", include_bad_gt_field=False):
        gt_fields = {
            "supplier_name": v_str("Synthetic Mart"),
            "supplier_address": v_str("Addr 1"),
            "document_date": v_date("2026-03-15"),
            "total": v_money("39.96"),
        }
        if include_bad_gt_field:
            gt_fields["document_date"] = FieldValue[date].invalid("garbage")
        gt = gt_doc(**gt_fields)
        pred = pred_doc(
            supplier_name=v_str("SYNTHETIC MART"),
            supplier_address=v_str("Addr 1"),
            document_date=v_date("2026-03-15"),
            total=v_money(total_pred),
        )
        return gt, pred

    def test_exact_match_true(self):
        gt, pred = self.make_pair()
        dc = compare_document(gt, pred)
        assert dc.exact_match is True and not dc.has_gt_unparseable

    def test_one_wrong_field_breaks_exact_match(self):
        gt, pred = self.make_pair(total_pred="39.99")
        dc = compare_document(gt, pred)
        assert dc.exact_match is False

    def test_gt_unparseable_field_does_not_block_exact_match(self):
        # Dataset quality must not be charged to the system.
        gt, pred = self.make_pair(include_bad_gt_field=True)
        dc = compare_document(gt, pred)
        assert dc.has_gt_unparseable is True
        assert dc.exact_match is True  # date excluded; everything else correct

    def test_pipeline_failure_scores_all_present_fields_missed(self):
        gt, _ = self.make_pair()
        dc = compare_document(gt, None, pipeline_failed=True)
        assert dc.pipeline_failed and dc.exact_match is False
        outcomes = {n: fc.outcome for n, fc in dc.fields.items()}
        assert outcomes["total"] is FieldOutcome.MISSED
        assert outcomes["supplier_name"] is FieldOutcome.MISSED
        assert dc.fields["total"].miss_reason is MissReason.PIPELINE_FAILURE
        # Unannotated fields are still SKIPPED even on failure.
        assert outcomes["currency"] is FieldOutcome.SKIPPED

    def test_no_scoreable_fields_exact_match_none(self):
        gt = gt_doc(metadata=ExtractionMetadata(backend="gt", annotated_fields=[]))
        dc = compare_document(gt, pred_doc())
        assert dc.exact_match is None


class TestAggregateMath:
    def test_denominators_and_rates(self):
        # Hand-built population: TP=2, TN=1, FP=1, INCORRECT=1, MISSED=1
        pairs_in = []
        for i, (pred_total, gt_total) in enumerate(
            [
                ("9.00", "9.00"),   # CORRECT
                ("8.00", "8.00"),   # CORRECT
                ("5.00", "6.00"),   # INCORRECT
                (None, "7.00"),     # MISSED
                ("3.00", None),     # FALSE_POSITIVE (gt annotated-absent)
                (None, None),       # CORRECT_ABSENT
            ]
        ):
            gt_fields = {
                "total": v_money(gt_total) if gt_total else FieldValue[Decimal].missing()
            }
            pred_fields = {
                "total": v_money(pred_total) if pred_total else FieldValue[Decimal].missing()
            }
            pairs_in.append(
                PredictionInput(
                    ground_truth=gt_doc(
                        document_id=f"d{i}",
                        metadata=ExtractionMetadata(
                            backend="gt", is_ground_truth=True, annotated_fields=["total"]
                        ),
                        **gt_fields,
                    ),
                    prediction=pred_doc(document_id=f"d{i}", **pred_fields),
                )
            )
        res = evaluate_pairs(pairs_in)
        fm = res.summary["fields"]["total"]
        assert fm["n_scored"] == 6
        assert fm["counts"] == {
            "correct": 2, "correct_absent": 1, "incorrect": 1, "missed": 1,
            "false_positive": 1, "gt_unparseable": 0, "skipped": 0,
        }
        assert fm["accuracy"] == pytest.approx(3 / 6)
        assert fm["precision"] == pytest.approx(2 / 4)   # TP/(TP+INC+FP)
        assert fm["precision_denominator"] == 4
        assert fm["recall"] == pytest.approx(2 / 4)      # TP/(TP+INC+MISSED)
        assert fm["recall_denominator"] == 4
        assert fm["coverage"] == pytest.approx(3 / 4)    # value produced / GT-present
        assert fm["coverage_denominator"] == 4
        assert fm["f1"] == pytest.approx(0.5)
        docs = res.summary["documents"]
        assert docs["n_input"] == 6 and docs["n_pipeline_failures"] == 0
        # EM: docs 0,1,5 exact; doc with FP has only 'total' annotated -> not EM
        assert docs["n_exact_match"] == 3 and docs["n_em_scoreable"] == 6

    def test_pipeline_failure_visible_in_aggregates(self):
        gt = gt_doc(
            metadata=ExtractionMetadata(
                backend="gt", is_ground_truth=True, annotated_fields=["total"]
            ),
            total=v_money("9.00"),
        )
        res = evaluate_pairs(
            [PredictionInput(ground_truth=gt, prediction=None, pipeline_status="failed",
                             failure_stage="ocr", failure_reason="engine_unavailable:x")]
        )
        fm = res.summary["fields"]["total"]
        assert fm["counts"]["missed"] == 1
        assert fm["missed_by_reason"] == {"pipeline_failure": 1}
        assert res.summary["documents"]["n_pipeline_failures"] == 1
        assert res.per_document[0]["pipeline"]["failure_reason"] == "engine_unavailable:x"

    def test_empty_pairs_rejected(self):
        with pytest.raises(ValueError):
            evaluate_pairs([])

    def test_gt_unparseable_counted_not_scored(self):
        gt = gt_doc(
            metadata=ExtractionMetadata(
                backend="gt", is_ground_truth=True, annotated_fields=["total"]
            ),
            total=FieldValue[Decimal].invalid("garbage"),
        )
        res = evaluate_pairs(
            [PredictionInput(ground_truth=gt, prediction=pred_doc(total=v_money("1.00")))]
        )
        fm = res.summary["fields"]["total"]
        assert fm["n_scored"] == 0 and fm["counts"]["gt_unparseable"] == 1
        assert fm["precision"] is None  # denominator zero -> None, never 0/0


class TestLatencyAndCost:
    def test_latency_stats(self):
        stats = latency_stats(
            [{"ocr": 100.0, "ingest": 10.0}, {"ocr": 300.0, "ingest": 20.0}]
        )
        assert stats["n"] == 2
        assert stats["ocr"]["mean_ms"] == 200.0
        assert stats["ocr"]["p50_ms"] == 200.0
        assert stats["ingest"]["total_ms"] == 30.0

    def test_latency_empty(self):
        assert latency_stats([]) == {"n": 0}

    def test_cost_is_null_with_note_not_fabricated(self):
        gt = gt_doc(total=v_money("1"))
        res = evaluate_pairs([PredictionInput(ground_truth=gt, prediction=pred_doc())])
        cost = res.summary["cost_per_document"]
        assert cost["usd"] is None
        assert "no per-document API pricing" in cost["note"]


class TestRecordStructure:
    def test_raw_normalized_gt_sections_distinct(self):
        gt = gt_doc(
            metadata=ExtractionMetadata(
                backend="gt", is_ground_truth=True, annotated_fields=["supplier_name"]
            ),
            supplier_name=FieldValue[str].validated("Synthetic Mart", raw_value="SYNTHETIC  MART"),
        )
        pred = pred_doc(
            supplier_name=FieldValue[str].extracted("synthetic mart", raw_value="Synthetic   Mart")
        )
        res = evaluate_pairs([PredictionInput(ground_truth=gt, prediction=pred)])
        rec = res.per_document[0]
        f = rec["fields"]["supplier_name"]
        assert f["outcome"] == "correct"
        assert f["pred_raw"] == "Synthetic   Mart"    # raw preserved
        assert f["pred_normalized"] == "synthetic mart"  # normalized distinct
        assert f["gt_raw"] == "SYNTHETIC  MART"       # gt raw distinct
        assert f["gt_normalized"] == "synthetic mart"

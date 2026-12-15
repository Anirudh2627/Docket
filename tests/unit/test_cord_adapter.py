"""Unit tests for the CORD v2 dataset adapter (synthetic fixtures only).

Fixture shapes mirror the real annotation structure verified against the
official HF mirror during Milestone 0 (amounts like "75,000", "40,000.",
"-45"; cnt like "1 x"; void_menu; meta block).
"""

import json
from decimal import Decimal
from pathlib import Path

import pytest

from app.common.contracts import FieldStatus, IssueCodes, IssueSeverity
from app.ingestion.datasets import CordAdapter, get_adapter


@pytest.fixture()
def records(cord_fixture_dir: Path):
    adapter = CordAdapter()
    recs = {r.document_id: r for r in adapter.load_all(cord_fixture_dir)}
    return adapter, recs


class TestScanning:
    def test_only_gt_parse_files_loaded(self, cord_fixture_dir: Path):
        adapter = CordAdapter()
        recs = adapter.load_all(cord_fixture_dir)
        report = adapter.last_scan_report
        assert report is not None
        assert report.json_gt_files == 2  # 9001 + 9002; 9003 has no gt_parse
        assert report.other_files_skipped == 1
        assert {r.document_id for r in recs} == {"cord:receipt_9001", "cord:receipt_9002"}
        assert report.records_missing_image == 1  # 9002

    def test_missing_root_raises(self, tmp_path: Path):
        with pytest.raises(FileNotFoundError):
            CordAdapter().load_all(tmp_path / "nope")

    def test_registry(self):
        assert isinstance(get_adapter("cord"), CordAdapter)


class TestCleanRecord:
    def test_money_fields_mapped_idr(self, records):
        _, recs = records
        gt = recs["cord:receipt_9001"].ground_truth
        assert gt.subtotal.value == Decimal("151000")
        assert gt.tax.value == Decimal("16258")
        assert gt.service_charge.value == Decimal("11325")
        assert gt.other_adjustments.value == Decimal("-45")  # signed, as annotated
        assert gt.total.value == Decimal("178538")
        assert gt.total.raw_value == "178,538"
        # Trailing-dot artifact handled (verified real-world shape "40,000.").
        assert gt.subtotal.status is FieldStatus.VALIDATED
        assert gt.discount_total.status is FieldStatus.MISSING  # not annotated here

    def test_arithmetic_identity_holds_in_fixture(self, records):
        # subtotal + service + tax + etc == total (identity verified on a real
        # CORD sample during reconnaissance; the fixture mirrors it).
        _, recs = records
        gt = recs["cord:receipt_9001"].ground_truth
        s = gt.subtotal.value + gt.service_charge.value + gt.tax.value
        s += gt.other_adjustments.value
        assert s == gt.total.value

    def test_currency_is_documented_hint_not_scored_ground_truth(self, records):
        _, recs = records
        gt = recs["cord:receipt_9001"].ground_truth
        assert gt.currency.status is FieldStatus.VALIDATED
        assert gt.currency.value == "IDR"
        assert gt.currency.evidence is not None
        assert gt.currency.evidence.method == "dataset_documentation"
        # CORD does not annotate currency per document: keep the dataset-level
        # hint, but do not score it as ground truth.
        assert "currency" not in gt.metadata.annotated_fields
        assert gt.metadata.extra["dataset_level_currency"] == "IDR"

    def test_unannotated_fields_missing(self, records):
        _, recs = records
        gt = recs["cord:receipt_9001"].ground_truth
        assert gt.supplier_name.status is FieldStatus.MISSING  # removed from CORD release
        assert gt.supplier_address.status is FieldStatus.MISSING
        assert gt.document_date.status is FieldStatus.MISSING
        assert gt.invoice_or_receipt_number.status is FieldStatus.MISSING
        for name in ("supplier_name", "document_date"):
            assert name not in gt.metadata.annotated_fields

    def test_line_items_mapped(self, records):
        _, recs = records
        gt = recs["cord:receipt_9001"].ground_truth
        assert gt.line_items.status is FieldStatus.VALIDATED
        items = gt.line_items.value
        assert items is not None and len(items) == 3
        first = items[0]
        assert first.description == "Nasi Uji Campur"
        assert first.quantity == Decimal("1")  # parsed from "1 x"
        assert first.line_total == Decimal("75000")
        assert first.raw == {"nm": "Nasi Uji Campur", "cnt": "1 x", "price": "75,000"}
        # Item total arithmetic in the fixture: 75000+36000+40000 == subtotal
        assert sum(i.line_total for i in items) == gt.subtotal.value
        assert items[2].line_total == Decimal("40000")  # from "40,000."

    def test_metadata(self, records):
        _, recs = records
        r = recs["cord:receipt_9001"]
        gt = r.ground_truth
        assert gt.metadata.is_ground_truth is True
        assert gt.metadata.dataset == "cord"
        assert gt.metadata.dataset_version == "2.0.0"
        assert gt.metadata.dataset_record_id == "receipt_9001"
        assert gt.metadata.extra["original_split"] == "train"
        assert gt.metadata.extra["image_size"] == {"width": 864, "height": 1296}
        assert r.duplicate_key is not None
        assert gt.document_type.value == "receipt"


class TestMessyRecord:
    def test_unparseable_item_values_flagged_not_guessed(self, records):
        _, recs = records
        gt = recs["cord:receipt_9002"].ground_truth
        items = gt.line_items.value
        assert items is not None and len(items) == 2
        broken = items[0]
        assert broken.description == "Ayam Goreng Rusak"
        assert broken.quantity is None  # cnt "x" unparseable -> None, flagged
        assert broken.line_total is None  # price "N/A" unparseable -> None, flagged
        codes = [i.code for i in gt.validation_issues]
        assert IssueCodes.UNPARSEABLE_QUANTITY in codes
        assert IssueCodes.UNPARSEABLE_AMOUNT in codes

    def test_void_menu_excluded_from_line_items_but_preserved(self, records):
        _, recs = records
        gt = recs["cord:receipt_9002"].ground_truth
        assert all(
            (i.description or "") != "Es Teh Batal" for i in gt.line_items.value or []
        )
        assert gt.metadata.extra["void_menu"][0]["nm"] == "Es Teh Batal"

    def test_submenu_hierarchy_flagged_as_limitation(self, records):
        _, recs = records
        gt = recs["cord:receipt_9002"].ground_truth
        assert gt.metadata.extra["menu_entries_with_subitems"] == 1
        msgs = [i.message for i in gt.validation_issues if i.code == IssueCodes.UNMAPPED_ANNOTATION]
        assert any("sub_" in m for m in msgs)

    def test_unmapped_gt_parse_key_flagged(self, records):
        _, recs = records
        gt = recs["cord:receipt_9002"].ground_truth
        assert "delivery" in gt.metadata.extra["unmapped_gt_parse_keys"]

    def test_unmapped_sub_total_component_preserved(self, records):
        _, recs = records
        gt = recs["cord:receipt_9002"].ground_truth
        # othersvc_price is an arithmetic component we do not model as a field
        # yet: it must be preserved and flagged, never silently dropped
        # (M2 arithmetic checks rely on this to avoid false mismatches).
        assert gt.metadata.extra["unmapped_sub_total"] == {"othersvc_price": "5,000"}

    def test_total_extras_preserved(self, records):
        _, recs = records
        gt = recs["cord:receipt_9002"].ground_truth
        assert gt.metadata.extra["total_extras"]["cashprice"] == "100,000"

    def test_missing_image_warning_only(self, records):
        _, recs = records
        r = recs["cord:receipt_9002"]
        assert r.image_path is None and r.duplicate_key is None
        warns = [
            i for i in r.ground_truth.validation_issues if i.code == IssueCodes.MISSING_SOURCE_FILE
        ]
        assert len(warns) == 1 and warns[0].severity is IssueSeverity.WARNING


class TestRealAnnotationShapes:
    """Shapes observed in the official validation parquet, not the fixture."""

    @staticmethod
    def _write_record(root: Path, *, menu: object, extra_item: bool = False) -> None:
        from PIL import Image

        ann = root / "annotations"
        img = root / "images"
        ann.mkdir(parents=True)
        img.mkdir(parents=True)
        entry = {"nm": "Kopi Susu", "cnt": "1", "price": "23.000"}
        if extra_item:
            entry.update({"discountprice": "2.000", "num": "1", "vatyn": "Tax Included"})
        if isinstance(menu, dict):
            menu = {**menu, **{k: v for k, v in entry.items() if k not in menu}}
        payload = {
            "meta": {"split": "valid", "image_size": {"width": 10, "height": 10}},
            "gt_parse": {"menu": menu, "total": {"total_price": "23.000"}},
        }
        (ann / "cord_valid_s0_00001.json").write_text(
            json.dumps(payload), encoding="utf-8"
        )
        Image.new("RGB", (10, 10), "white").save(img / "cord_valid_s0_00001.png")

    def test_single_object_menu_is_one_line_item(self, tmp_path: Path):
        self._write_record(
            tmp_path, menu={"nm": "Kopi Susu", "cnt": "1", "price": "23.000"}
        )
        recs = CordAdapter().load_all(tmp_path)
        gt = recs[0].ground_truth
        assert gt.line_items.status is FieldStatus.VALIDATED
        assert len(gt.line_items.value) == 1
        assert gt.line_items.value[0].description == "Kopi Susu"
        assert gt.line_items.value[0].line_total == Decimal("23000")

    def test_unmapped_item_keys_preserved_in_raw_and_flagged(self, tmp_path: Path):
        self._write_record(
            tmp_path,
            menu={"nm": "Kopi Susu", "cnt": "1", "price": "23.000"},
            extra_item=True,
        )
        gt = CordAdapter().load_all(tmp_path)[0].ground_truth
        raw = gt.line_items.value[0].raw
        assert raw["discountprice"] == "2.000"
        assert raw["num"] == "1"
        assert raw["vatyn"] == "Tax Included"
        assert gt.metadata.extra["unmapped_menu_entry_keys"] == [
            "discountprice", "num", "vatyn"
        ]
        assert any(
            i.code == IssueCodes.UNMAPPED_ANNOTATION and i.field == "line_items"
            for i in gt.validation_issues
        )

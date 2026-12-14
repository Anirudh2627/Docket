"""Unit tests for the SROIE dataset adapter (synthetic fixtures only)."""

import json
from datetime import date
from decimal import Decimal
from pathlib import Path

import pytest
from PIL import Image

from app.common.contracts import FieldStatus, IssueCodes, IssueSeverity
from app.ingestion.datasets import SroieAdapter, get_adapter
from app.ingestion.datasets.base import file_sha256
from app.ingestion.datasets.sroie import SroieDuplicateDocumentIdError


def _write_json_annotation(
    path: Path, *, company: str = "SYNTHETIC STORE", total: str = "1.00"
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(
            {
                "company": company,
                "date": "01/01/2019",
                "address": "SYNTHETIC ADDRESS",
                "total": total,
            }
        ),
        encoding="utf-8",
    )


def _write_txt_annotation(path: Path, *, company: str = "SYNTHETIC STORE") -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        "\n".join([company, "01/01/2019", "SYNTHETIC ADDRESS", "1.00"]) + "\n",
        encoding="utf-8",
    )


def _write_png(path: Path, color: tuple[int, int, int]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (8, 8), color).save(path, format="PNG")


@pytest.fixture()
def records(sroie_fixture_dir: Path):
    adapter = SroieAdapter()
    recs = {r.document_id: r for r in adapter.load_all(sroie_fixture_dir)}
    return adapter, recs


class TestScanning:
    def test_all_gt_files_loaded_box_files_skipped(self, sroie_fixture_dir: Path):
        adapter = SroieAdapter()
        recs = adapter.load_all(sroie_fixture_dir)
        report = adapter.last_scan_report
        assert report is not None
        # 5 JSON GT + 1 TXT GT; the box/*.txt annotation must be skipped.
        assert report.json_gt_files == 5
        assert report.txt_gt_files == 1
        assert report.box_files_skipped == 1
        assert len(recs) == 6
        assert report.records == 6
        assert report.records_missing_image == 1  # X51005204004

    def test_missing_root_raises(self, tmp_path: Path):
        with pytest.raises(FileNotFoundError):
            SroieAdapter().load_all(tmp_path / "does_not_exist")

    def test_root_is_file_raises(self, tmp_path: Path):
        f = tmp_path / "file.txt"
        f.write_text("x")
        with pytest.raises(NotADirectoryError):
            SroieAdapter().load_all(f)

    def test_registry_lookup_and_unknown_dataset(self):
        assert isinstance(get_adapter("sroie"), SroieAdapter)
        assert isinstance(get_adapter("SROIE"), SroieAdapter)
        with pytest.raises(ValueError, match="unknown dataset"):
            get_adapter("nope")

    def test_deterministic_order(self, sroie_fixture_dir: Path):
        a = [r.document_id for r in SroieAdapter().load_all(sroie_fixture_dir)]
        b = [r.document_id for r in SroieAdapter().load_all(sroie_fixture_dir)]
        assert a == b == sorted(a)


class TestFieldMapping:
    def test_clean_json_record(self, records):
        _, recs = records
        gt = recs["sroie:X51005204001"].ground_truth
        assert gt.supplier_name.status is FieldStatus.VALIDATED
        assert gt.supplier_name.value == "SYNTHETIC TEST MART SDN BHD"
        assert gt.document_date.value == date(2018, 12, 25)
        assert gt.total.value == Decimal("9.00")
        assert isinstance(gt.total.value, Decimal)
        assert gt.supplier_address.value is not None
        # Fields SROIE does not annotate stay MISSING...
        assert gt.subtotal.status is FieldStatus.MISSING
        assert gt.currency.status is FieldStatus.MISSING
        assert gt.invoice_or_receipt_number.status is FieldStatus.MISSING
        assert gt.line_items.status is FieldStatus.MISSING
        # ...and are excluded from annotated_fields so evaluation skips them.
        assert set(gt.metadata.annotated_fields) == {
            "supplier_name", "supplier_address", "document_date", "total",
        }
        assert gt.metadata.is_ground_truth is True
        assert gt.metadata.dataset == "sroie"
        assert not [i for i in gt.validation_issues if i.severity is IssueSeverity.ERROR]

    def test_legacy_txt_record(self, records):
        _, recs = records
        gt = recs["sroie:X51005204002"].ground_truth
        assert gt.metadata.extra["gt_format"] == "txt4"
        assert gt.supplier_name.value == "KEDAI UJIAN DUA"
        assert gt.document_date.value == date(2019, 3, 8)
        assert gt.total.value == Decimal("45.50")
        assert "SELANGOR" in gt.supplier_address.value

    def test_empty_strings_are_missing_not_invalid(self, records):
        _, recs = records
        gt = recs["sroie:X51005204003"].ground_truth
        assert gt.supplier_name.status is FieldStatus.MISSING
        assert gt.document_date.status is FieldStatus.MISSING
        assert gt.total.status is FieldStatus.MISSING
        # The one annotated value is still validated.
        assert gt.supplier_address.status is FieldStatus.VALIDATED

    def test_invalid_values_keep_raw_and_raise_issues(self, records):
        _, recs = records
        gt = recs["sroie:X51005204004"].ground_truth
        assert gt.document_date.status is FieldStatus.EXTRACTED_INVALID
        assert gt.document_date.raw_value == "99/99/9999"
        assert gt.document_date.value is None  # never guessed
        assert gt.total.status is FieldStatus.EXTRACTED_INVALID
        assert gt.total.raw_value == "abc"
        codes = {(i.field, i.code) for i in gt.validation_issues}
        assert ("document_date", IssueCodes.UNPARSEABLE_DATE) in codes
        assert ("total", IssueCodes.UNPARSEABLE_AMOUNT) in codes

    def test_messy_total_and_ambiguous_date(self, records):
        _, recs = records
        gt = recs["sroie:X51005204005"].ground_truth
        # "**TOTAL RM 1,234.56" -> labels stripped, RM detected
        assert gt.total.status is FieldStatus.VALIDATED
        assert gt.total.value == Decimal("1234.56")
        assert gt.total.raw_value == "**TOTAL RM 1,234.56"
        # 03/08/2019 under the documented DD/MM convention, flagged ambiguous
        assert gt.document_date.value == date(2019, 8, 3)
        amb = [i for i in gt.validation_issues if i.code == IssueCodes.AMBIGUOUS_DATE]
        assert len(amb) == 1 and amb[0].severity is IssueSeverity.WARNING

    def test_unknown_gt_key_flagged_not_mapped(self, records):
        _, recs = records
        gt = recs["sroie:X51005204006"].ground_truth
        assert gt.document_date.value == date(2019, 1, 15)  # ISO also supported
        warns = [i for i in gt.validation_issues if i.code == IssueCodes.EXTRA_ANNOTATION_CONTENT]
        assert len(warns) == 1
        assert "phone" in warns[0].message
        # The unknown key was NOT mapped into any schema field.
        for name, fv in gt.named_fields():
            assert fv.raw_value is None or "03-12345678" not in str(fv.raw_value), name


class TestDuplicateDocumentIds:
    def test_conflicting_json_annotations_raise(self, tmp_path: Path):
        first = tmp_path / "a" / "X51005204001.json"
        second = tmp_path / "b" / "X51005204001.json"
        _write_json_annotation(first, total="1.00")
        _write_json_annotation(second, total="2.00")
        with pytest.raises(SroieDuplicateDocumentIdError) as excinfo:
            SroieAdapter().load_all(tmp_path)
        error = excinfo.value
        assert isinstance(error, ValueError)
        assert set(error.duplicates) == {"sroie:X51005204001"}
        assert set(error.duplicates["sroie:X51005204001"]) == {first, second}
        message = str(error)
        assert "sroie:X51005204001" in message
        assert str(first) in message and str(second) in message

    def test_identical_json_annotations_raise(self, tmp_path: Path):
        first = tmp_path / "a" / "X51005204001.json"
        second = tmp_path / "b" / "X51005204001.json"
        _write_json_annotation(first)
        second.parent.mkdir(parents=True, exist_ok=True)
        second.write_bytes(first.read_bytes())
        with pytest.raises(SroieDuplicateDocumentIdError) as excinfo:
            SroieAdapter().load_all(tmp_path)
        assert set(excinfo.value.duplicates["sroie:X51005204001"]) == {first, second}

    def test_json_and_txt_annotations_raise(self, tmp_path: Path):
        json_path = tmp_path / "json" / "X51005204002.json"
        txt_path = tmp_path / "txt" / "X51005204002.txt"
        _write_json_annotation(json_path)
        _write_txt_annotation(txt_path)
        with pytest.raises(SroieDuplicateDocumentIdError) as excinfo:
            SroieAdapter().load_all(tmp_path)
        assert set(excinfo.value.duplicates["sroie:X51005204002"]) == {
            json_path,
            txt_path,
        }

    def test_multiple_duplicate_ids_reported_together(self, tmp_path: Path):
        first_a = tmp_path / "a" / "X51005204001.json"
        first_b = tmp_path / "b" / "X51005204001.json"
        second_a = tmp_path / "a" / "X51005204002.json"
        second_b = tmp_path / "b" / "X51005204002.txt"
        _write_json_annotation(first_a, total="1.00")
        _write_json_annotation(first_b, total="2.00")
        _write_json_annotation(second_a)
        _write_txt_annotation(second_b)
        with pytest.raises(SroieDuplicateDocumentIdError) as excinfo:
            SroieAdapter().load_all(tmp_path)
        assert set(excinfo.value.duplicates) == {
            "sroie:X51005204001",
            "sroie:X51005204002",
        }
        assert set(excinfo.value.duplicates["sroie:X51005204001"]) == {
            first_a,
            first_b,
        }
        assert set(excinfo.value.duplicates["sroie:X51005204002"]) == {
            second_a,
            second_b,
        }

    def test_unique_stems_still_load(self, tmp_path: Path):
        json_path = tmp_path / "json" / "X51005204001.json"
        txt_path = tmp_path / "txt" / "X51005204002.txt"
        _write_json_annotation(json_path)
        _write_txt_annotation(txt_path)
        adapter = SroieAdapter()
        recs = adapter.load_all(tmp_path)
        assert {r.document_id for r in recs} == {
            "sroie:X51005204001",
            "sroie:X51005204002",
        }
        report = adapter.last_scan_report
        assert report is not None
        assert report.json_gt_files == 1
        assert report.txt_gt_files == 1
        assert report.box_files_skipped == 0
        assert report.records == 2


class TestAmbiguousImagePairing:
    def test_unique_same_scope_image_is_used(self, tmp_path: Path):
        annotation = tmp_path / "train" / "key" / "X51005204001.json"
        image = tmp_path / "train" / "img" / "X51005204001.png"
        _write_json_annotation(annotation)
        _write_png(image, (1, 2, 3))
        adapter = SroieAdapter()
        recs = adapter.load_all(tmp_path)
        record = recs[0]
        assert record.image_path == image
        assert record.duplicate_key == file_sha256(image)
        assert adapter.last_scan_report is not None
        assert not any(
            "ambiguous image stem" in w for w in adapter.last_scan_report.warnings
        )

    def test_two_same_scope_candidates_fail_closed(self, tmp_path: Path):
        annotation = tmp_path / "train" / "key" / "X51005204001.json"
        first = tmp_path / "train" / "img" / "X51005204001.png"
        second = tmp_path / "train" / "archive" / "X51005204001.png"
        _write_json_annotation(annotation)
        _write_png(first, (1, 2, 3))
        _write_png(second, (4, 5, 6))
        adapter = SroieAdapter()
        record = adapter.load_all(tmp_path)[0]
        assert record.image_path is None
        assert record.duplicate_key is None
        assert any(
            i.code == IssueCodes.MISSING_SOURCE_FILE
            for i in record.ground_truth.validation_issues
        )
        assert adapter.last_scan_report is not None
        assert any(
            "ambiguous image stem 'X51005204001'" in w
            and "2 candidates in scope 'train'" in w
            and "no image attached" in w
            and str(first) in w
            and str(second) in w
            for w in adapter.last_scan_report.warnings
        )

    def test_cross_scope_candidates_without_same_scope_fail_closed(
        self, tmp_path: Path
    ):
        annotation = tmp_path / "train" / "key" / "X51005204001.json"
        first = tmp_path / "test" / "img" / "X51005204001.png"
        second = tmp_path / "archive" / "img" / "X51005204001.png"
        _write_json_annotation(annotation)
        _write_png(first, (7, 8, 9))
        _write_png(second, (10, 11, 12))
        adapter = SroieAdapter()
        record = adapter.load_all(tmp_path)[0]
        assert record.image_path is None
        assert record.duplicate_key is None
        assert adapter.last_scan_report is not None
        assert any(
            "ambiguous image stem 'X51005204001'" in w
            and "2 candidates with no image in scope 'train'" in w
            and "no image attached" in w
            and str(first) in w
            and str(second) in w
            for w in adapter.last_scan_report.warnings
        )

    def test_same_scope_candidate_wins_over_other_scopes(self, tmp_path: Path):
        annotation = tmp_path / "train" / "key" / "X51005204001.json"
        train_image = tmp_path / "train" / "img" / "X51005204001.png"
        other = tmp_path / "test" / "img" / "X51005204001.png"
        _write_json_annotation(annotation)
        _write_png(train_image, (1, 2, 3))
        _write_png(other, (4, 5, 6))
        adapter = SroieAdapter()
        record = adapter.load_all(tmp_path)[0]
        assert record.image_path == train_image
        assert record.duplicate_key == file_sha256(train_image)
        assert adapter.last_scan_report is not None
        assert not any(
            "ambiguous image stem" in w for w in adapter.last_scan_report.warnings
        )

    def test_no_matching_image_is_reported(self, tmp_path: Path):
        annotation = tmp_path / "train" / "key" / "X51005204001.json"
        _write_json_annotation(annotation)
        adapter = SroieAdapter()
        record = adapter.load_all(tmp_path)[0]
        assert record.image_path is None
        assert record.duplicate_key is None
        assert any(
            i.code == IssueCodes.MISSING_SOURCE_FILE
            for i in record.ground_truth.validation_issues
        )
        assert adapter.last_scan_report is not None
        assert not any(
            "ambiguous image stem" in w for w in adapter.last_scan_report.warnings
        )


class TestDuplicateDetection:
    def test_identical_images_share_duplicate_key(self, records):
        _, recs = records
        r2, r3 = recs["sroie:X51005204002"], recs["sroie:X51005204003"]
        assert r2.duplicate_key is not None
        assert r2.duplicate_key == r3.duplicate_key
        assert r2.duplicate_key == file_sha256(r2.image_path)

    def test_distinct_images_have_distinct_keys(self, records):
        _, recs = records
        keys = {
            recs[f"sroie:X5100520400{n}"].duplicate_key for n in (1, 2, 5, 6)
        }
        assert len(keys) == 4

    def test_missing_image_has_no_duplicate_key_but_warning(self, records):
        _, recs = records
        r4 = recs["sroie:X51005204004"]
        assert r4.duplicate_key is None and r4.image_path is None
        codes = [i.code for i in r4.ground_truth.validation_issues]
        assert IssueCodes.MISSING_SOURCE_FILE in codes

    def test_document_ids_and_sources(self, records):
        _, recs = records
        r1 = recs["sroie:X51005204001"]
        assert r1.ground_truth.document_id == "sroie:X51005204001"
        assert r1.ground_truth.metadata.dataset_record_id == "X51005204001"
        assert len(r1.source_paths) == 2  # GT json + image
        assert r1.ground_truth.metadata.source_uris == [str(p) for p in r1.source_paths]

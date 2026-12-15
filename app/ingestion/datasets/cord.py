"""CORD v2 dataset adapter.

CORD annotates receipt ``gt_parse`` structures (menu, sub_total, total, ...).
Mapping follows ``docs/datasets.md``:

* ``menu[]`` -> ``line_items`` (``nm``/``cnt``/``unitprice``/``price``);
  ``price`` falls back to ``itemsubtotal``.
* ``sub_total.*`` -> subtotal/tax/service_charge/discount_total/other_adjustments.
* ``total.total_price`` -> ``total``; other ``total`` keys are preserved.
* ``currency`` is ``IDR`` from dataset documentation (not guessed per document).

Annotations Docket does not model (``void_menu``, submenus, unknown keys,
``othersvc_price``, payment extras) are preserved in ``metadata.extra`` and
flagged with warnings, never silently dropped. Unparseable amounts/quantities
become ``None`` with an error issue; values are never guessed.
"""

from __future__ import annotations

import json
import re
from decimal import Decimal
from pathlib import Path
from typing import Any

from app.common.contracts import (
    DocumentType,
    ExtractedDocument,
    ExtractionMetadata,
    FieldEvidence,
    FieldValue,
    IssueCodes,
    IssueSeverity,
    LineItem,
    ValidationIssue,
)
from app.common.normalization import (
    MoneyParsePolicy,
    normalize_whitespace,
    parse_money,
)
from app.ingestion.datasets.base import (
    DatasetAdapter,
    DatasetInfo,
    DatasetRecord,
    ScanReport,
    file_sha256,
)

__all__ = ["CordAdapter"]

ANNOTATED_FIELDS = (
    "subtotal",
    "tax",
    "service_charge",
    "discount_total",
    "other_adjustments",
    "total",
    "line_items",
)

SUB_TOTAL_MAP = {
    "subtotal_price": "subtotal",
    "tax_price": "tax",
    "service_price": "service_charge",
    "discount_price": "discount_total",
    "etc": "other_adjustments",
}

KNOWN_GT_PARSE_KEYS = frozenset({"menu", "void_menu", "sub_total", "total"})
_RAW_ITEM_KEYS = ("nm", "cnt", "unitprice", "price", "itemsubtotal")
_QUANTITY_RE = re.compile(r"\s*(\d+)")


def _evidence(locator: str, raw: str | None) -> FieldEvidence:
    return FieldEvidence(method="gt_annotation", locator=locator, source_text=raw)


def _idr_money(
    raw: Any, *, field: str, locator: str, issues: list[ValidationIssue]
) -> FieldValue:
    text = normalize_whitespace(_as_text(raw) or "")
    evidence = _evidence(locator, text or None)
    if not text:
        return FieldValue.missing(evidence=evidence)
    result = parse_money(text, policy=MoneyParsePolicy.zero_decimal("IDR"))
    if result.amount is None:
        issues.append(
            ValidationIssue(
                field=field,
                code=IssueCodes.UNPARSEABLE_AMOUNT,
                message=f"could not parse CORD amount {text!r}: {result.error}",
            )
        )
        return FieldValue.invalid(text, evidence=evidence)
    return FieldValue.validated(result.amount, raw_value=text, evidence=evidence)


class CordAdapter(DatasetAdapter):
    """Load CORD v2 ``gt_parse`` annotations from a local extraction."""

    info = DatasetInfo(
        name="cord",
        version="2.0.0",
        license="CC BY 4.0 (attribution required)",
        description="CORD v2 Indonesian receipt post-OCR parsing",
    )

    def load_all(self, root: Path | str) -> list[DatasetRecord]:
        root = self._require_root(root)
        report = ScanReport()
        images = self._discover_images_by_stem(root)
        records: dict[str, DatasetRecord] = {}

        for path in sorted(root.rglob("*.json")):
            data = self._read_json(path, report)
            if data is None:
                continue
            gt_parse = data.get("gt_parse")
            if not isinstance(gt_parse, dict):
                report.other_files_skipped += 1
                continue
            report.json_gt_files += 1
            meta = data.get("meta") if isinstance(data.get("meta"), dict) else {}
            record = self._build_record(
                path, gt_parse, meta, images=images, root=root, report=report
            )
            records[record.document_id] = record

        report.records = len(records)
        report.records_missing_image = sum(
            1 for r in records.values() if r.image_path is None
        )
        self.last_scan_report = report
        return [records[key] for key in sorted(records)]

    def _read_json(self, path: Path, report: ScanReport) -> dict[str, Any] | None:
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as e:
            report.other_files_skipped += 1
            report.warnings.append(f"unreadable JSON annotation skipped: {path}: {e}")
            return None
        return data if isinstance(data, dict) else None

    def _build_record(
        self,
        gt_path: Path,
        gt_parse: dict[str, Any],
        meta: dict[str, Any],
        *,
        images: dict[str, tuple[Path, ...]],
        root: Path,
        report: ScanReport,
    ) -> DatasetRecord:
        stem = gt_path.stem
        document_id = f"cord:{stem}"
        image_path = self._resolve_image(gt_path, images, root=root, report=report)
        issues: list[ValidationIssue] = []
        extra: dict[str, Any] = {}

        sub_total = gt_parse.get("sub_total")
        sub_total = sub_total if isinstance(sub_total, dict) else {}
        total_block = gt_parse.get("total")
        total_block = total_block if isinstance(total_block, dict) else {}

        money: dict[str, FieldValue] = {}
        for key, field in SUB_TOTAL_MAP.items():
            money[field] = _idr_money(
                sub_total.get(key), field=field, locator=f"gt_parse.sub_total.{key}", issues=issues
            )
        total = _idr_money(
            total_block.get("total_price"),
            field="total",
            locator="gt_parse.total.total_price",
            issues=issues,
        )

        line_items = self._line_items(gt_parse, issues=issues, extra=extra)

        # Preserve annotations we do not model as fields (audit trail).
        unmapped_sub = {k: v for k, v in sub_total.items() if k not in SUB_TOTAL_MAP}
        if unmapped_sub:
            extra["unmapped_sub_total"] = unmapped_sub
            issues.append(
                ValidationIssue(
                    field=None,
                    code=IssueCodes.UNMAPPED_ANNOTATION,
                    message=(
                        "sub_total contains arithmetic components not modeled as fields: "
                        f"{sorted(unmapped_sub)}"
                    ),
                    severity=IssueSeverity.WARNING,
                )
            )

        total_extras = {k: v for k, v in total_block.items() if k != "total_price"}
        if total_extras:
            extra["total_extras"] = total_extras

        void_menu = gt_parse.get("void_menu")
        if void_menu:
            extra["void_menu"] = void_menu

        unknown = sorted(k for k in gt_parse if k not in KNOWN_GT_PARSE_KEYS)
        if unknown:
            extra["unmapped_gt_parse_keys"] = unknown
            for key in unknown:
                issues.append(
                    ValidationIssue(
                        field=None,
                        code=IssueCodes.EXTRA_ANNOTATION_CONTENT,
                        message=f"unmapped gt_parse key {key!r} preserved in metadata.extra",
                        severity=IssueSeverity.WARNING,
                    )
                )

        if "split" in meta:
            extra["original_split"] = meta.get("split")
        if "image_size" in meta:
            extra["image_size"] = meta.get("image_size")

        # CORD does not annotate currency per document. Keep the documented
        # dataset-level fact as a hint, but do not score it as ground truth:
        # it is not in annotated_fields (see docs/datasets.md).
        currency = FieldValue.validated(
            "IDR",
            raw_value="IDR",
            evidence=FieldEvidence(
                method="dataset_documentation",
                locator="dataset:documentation",
                source_text="CORD is defined as Indonesian receipts",
            ),
        )
        extra["dataset_level_currency"] = "IDR"

        source_paths = (gt_path, image_path) if image_path else (gt_path,)
        if image_path is None:
            issues.append(
                ValidationIssue(
                    field=None,
                    code=IssueCodes.MISSING_SOURCE_FILE,
                    message=f"no image found for record {stem!r}",
                    severity=IssueSeverity.WARNING,
                )
            )

        document = ExtractedDocument(
            document_id=document_id,
            document_type=DocumentType.RECEIPT,
            currency=currency,  # type: ignore[arg-type]
            subtotal=money["subtotal"],  # type: ignore[arg-type]
            tax=money["tax"],  # type: ignore[arg-type]
            service_charge=money["service_charge"],  # type: ignore[arg-type]
            discount_total=money["discount_total"],  # type: ignore[arg-type]
            other_adjustments=money["other_adjustments"],  # type: ignore[arg-type]
            total=total,  # type: ignore[arg-type]
            line_items=line_items,  # type: ignore[arg-type]
            metadata=ExtractionMetadata(
                backend="cord_adapter",
                backend_version=self.info.version,
                is_ground_truth=True,
                dataset=self.info.name,
                dataset_version=self.info.version,
                dataset_record_id=stem,
                annotated_fields=list(ANNOTATED_FIELDS),
                source_uris=[str(p) for p in source_paths],
                extra=extra,
            ),
            validation_issues=issues,
        )
        return DatasetRecord(
            document_id=document_id,
            ground_truth=document,
            image_path=image_path,
            source_paths=source_paths,
            duplicate_key=file_sha256(image_path) if image_path else None,
        )

    def _line_items(
        self, gt_parse: dict[str, Any], *, issues: list[ValidationIssue], extra: dict[str, Any]
    ) -> FieldValue:
        menu = gt_parse.get("menu")
        # Real CORD data uses a list for multi-item receipts and a single
        # object for one-item receipts (46/100 validation receipts). Both are
        # valid annotations; never drop the single-object shape.
        if isinstance(menu, dict):
            entries = [menu]
        elif isinstance(menu, list):
            entries = menu
        else:
            entries = []
        if not entries:
            return FieldValue.missing()

        items: list[LineItem] = []
        subitem_entries = 0
        unmapped_keys: set[str] = set()
        for entry in entries:
            if not isinstance(entry, dict):
                continue
            if any(str(key).startswith("sub_") for key in entry):
                subitem_entries += 1
            unmapped_keys.update(
                str(key) for key in entry if key not in _RAW_ITEM_KEYS
            )
            description = normalize_whitespace(_as_text(entry.get("nm")) or "") or None
            quantity, unit_price, line_total = self._item_amounts(entry, issues=issues)
            # Preserve every annotation key, not only the mapped ones, so the
            # audit trail is complete (e.g. discountprice, num, vatyn, sub).
            raw = {str(key): _as_text(value) or "" for key, value in entry.items()}
            items.append(
                LineItem(
                    description=description,
                    quantity=quantity,
                    unit_price=unit_price,
                    line_total=line_total,
                    raw=raw,
                )
            )

        if subitem_entries:
            extra["menu_entries_with_subitems"] = subitem_entries
            issues.append(
                ValidationIssue(
                    field="line_items",
                    code=IssueCodes.UNMAPPED_ANNOTATION,
                    message=(
                        f"{subitem_entries} menu entr(y/ies) contain sub_* submenu keys; "
                        "submenus are not expanded into separate line items"
                    ),
                    severity=IssueSeverity.WARNING,
                )
            )
        if unmapped_keys:
            extra["unmapped_menu_entry_keys"] = sorted(unmapped_keys)
            issues.append(
                ValidationIssue(
                    field="line_items",
                    code=IssueCodes.UNMAPPED_ANNOTATION,
                    message=(
                        "menu entries contain annotation keys not modeled as fields: "
                        f"{sorted(unmapped_keys)} (preserved in line_items[].raw)"
                    ),
                    severity=IssueSeverity.WARNING,
                )
            )
        if not items:
            return FieldValue.missing()
        return FieldValue.validated(items)

    def _item_amounts(
        self, entry: dict[str, Any], *, issues: list[ValidationIssue]
    ) -> tuple[Decimal | None, Decimal | None, Decimal | None]:
        quantity = self._quantity(entry.get("cnt"), issues=issues)
        unit_price = self._optional_amount(entry.get("unitprice"), issues=issues)
        price_raw = entry.get("price")
        if price_raw in (None, ""):
            price_raw = entry.get("itemsubtotal")
        line_total = self._optional_amount(price_raw, issues=issues)
        return quantity, unit_price, line_total

    def _quantity(self, raw: Any, *, issues: list[ValidationIssue]) -> Decimal | None:
        text = normalize_whitespace(_as_text(raw) or "")
        if not text:
            return None
        match = _QUANTITY_RE.match(text)
        if match is None:
            issues.append(
                ValidationIssue(
                    field="line_items",
                    code=IssueCodes.UNPARSEABLE_QUANTITY,
                    message=f"could not parse CORD quantity {text!r}",
                )
            )
            return None
        return Decimal(match.group(1))

    def _optional_amount(self, raw: Any, *, issues: list[ValidationIssue]) -> Decimal | None:
        text = normalize_whitespace(_as_text(raw) or "")
        if not text:
            return None
        result = parse_money(text, policy=MoneyParsePolicy.zero_decimal("IDR"))
        if result.amount is None:
            issues.append(
                ValidationIssue(
                    field="line_items",
                    code=IssueCodes.UNPARSEABLE_AMOUNT,
                    message=f"could not parse CORD line amount {text!r}: {result.error}",
                )
            )
            return None
        return result.amount


def _as_text(value: Any) -> str | None:
    if value is None:
        return None
    return value if isinstance(value, str) else str(value)

"""SROIE (ICDAR 2019) dataset adapter.

Supported ground-truth shapes (auto-detected per file):

1. **JSON** — ``{"company", "date", "address", "total"}``.
2. **4-line positional TXT** — line order ``company, date, address, total``
   (configurable via ``SroieAdapter(txt_field_order=...)``).

ICDAR box-annotation TXT files (coordinate lines under a ``box/`` directory)
are detected and skipped; they are not ground truth.

Field mapping (see ``docs/datasets.md``):
``company`` -> ``supplier_name``, ``address`` -> ``supplier_address``,
``date`` -> ``document_date`` (DD/MM convention reported as ambiguous when it
could also be MM/DD), ``total`` -> ``total`` (labels stripped, western money
policy). Fields SROIE does not annotate stay ``MISSING`` and are excluded via
``metadata.annotated_fields``. Unknown GT keys are preserved as a warning, not
mapped.
"""

from __future__ import annotations

import json
import re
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
    ValidationIssue,
)
from app.common.normalization import (
    MoneyParsePolicy,
    normalize_whitespace,
    parse_date,
    parse_money,
    strip_amount_labels,
)
from app.ingestion.datasets.base import (
    DatasetAdapter,
    DatasetInfo,
    DatasetRecord,
    ScanReport,
    file_sha256,
)

__all__ = ["SroieAdapter", "SroieDuplicateDocumentIdError"]

ANNOTATED_FIELDS = ("supplier_name", "supplier_address", "document_date", "total")
KNOWN_JSON_KEYS = frozenset({"company", "date", "address", "total"})
DEFAULT_TXT_FIELD_ORDER = ("company", "date", "address", "total")

_BOX_LINE_RE = re.compile(r"^\s*\d+\s*,\s*\d+\s*,")


def _evidence(locator: str, raw: str | None) -> FieldEvidence:
    return FieldEvidence(method="gt_annotation", locator=locator, source_text=raw)


def _text_field(raw: str | None, locator: str) -> FieldValue[str]:
    text = normalize_whitespace(raw or "")
    if not text:
        return FieldValue.missing(raw_value=raw or None, evidence=_evidence(locator, raw))
    return FieldValue.validated(text, raw_value=raw, evidence=_evidence(locator, raw))


def _date_field(
    raw: str | None, *, issues: list[ValidationIssue]
) -> FieldValue:
    text = normalize_whitespace(raw or "")
    evidence = _evidence("gt.date", raw)
    if not text:
        return FieldValue.missing(raw_value=raw or None, evidence=evidence)
    result = parse_date(text)
    if result.value is None:
        issues.append(
            ValidationIssue(
                field="document_date",
                code=IssueCodes.UNPARSEABLE_DATE,
                message=f"could not parse SROIE date {raw!r}: {result.error}",
            )
        )
        return FieldValue.invalid(raw or text, evidence=evidence)
    if result.ambiguous:
        issues.append(
            ValidationIssue(
                field="document_date",
                code=IssueCodes.AMBIGUOUS_DATE,
                message=(
                    f"date {raw!r} resolved to {result.value.isoformat()} by the "
                    "day-first convention; other readings also match"
                ),
                severity=IssueSeverity.WARNING,
            )
        )
    return FieldValue.validated(result.value, raw_value=raw, evidence=evidence)


def _money_field(
    raw: str | None, *, issues: list[ValidationIssue]
) -> FieldValue:
    text = normalize_whitespace(raw or "")
    evidence = _evidence("gt.total", raw)
    if not text:
        return FieldValue.missing(raw_value=raw or None, evidence=evidence)
    result = parse_money(strip_amount_labels(text), policy=MoneyParsePolicy.western())
    if result.amount is None:
        issues.append(
            ValidationIssue(
                field="total",
                code=IssueCodes.UNPARSEABLE_AMOUNT,
                message=f"could not parse SROIE total {raw!r}: {result.error}",
            )
        )
        return FieldValue.invalid(raw or text, evidence=evidence)
    return FieldValue.validated(result.amount, raw_value=raw, evidence=evidence)


def _is_box_annotation(path: Path) -> bool:
    """True for ICDAR coordinate-annotation TXT files."""
    if any(part.lower() == "box" for part in path.parts):
        return True
    try:
        with open(path, encoding="utf-8", errors="replace") as fh:
            for line in fh:
                if line.strip():
                    return bool(_BOX_LINE_RE.match(line))
    except OSError:
        return False
    return False


class SroieDuplicateDocumentIdError(ValueError):
    """Several SROIE annotations resolve to the same document ID.

    SROIE document IDs come from the annotation file stem. A JSON and a TXT
    annotation, or two copies in different directories, would otherwise
    silently overwrite each other. The error keeps every colliding path so the
    caller can inspect and fix the root.
    """

    def __init__(self, duplicates: dict[str, tuple[Path, ...]]):
        self.duplicates = {doc_id: tuple(paths) for doc_id, paths in duplicates.items()}
        details = "; ".join(
            f"{doc_id} <- {', '.join(str(p) for p in paths)}"
            for doc_id, paths in sorted(self.duplicates.items())
        )
        super().__init__(
            f"SROIE annotations resolve to duplicate document IDs: {details}"
        )


class SroieAdapter(DatasetAdapter):
    """Load SROIE ground truth from a local mirror directory.

    Raises :class:`SroieDuplicateDocumentIdError` when two annotation files
    share a stem; it never keeps the last one silently.
    """

    info = DatasetInfo(
        name="sroie",
        version="icdar2019",
        license="Competition data; research use (mirror code MIT)",
        description="ICDAR 2019 SROIE receipt key-information extraction",
    )

    def __init__(self, txt_field_order: tuple[str, ...] = DEFAULT_TXT_FIELD_ORDER) -> None:
        super().__init__()
        if sorted(txt_field_order) != sorted(DEFAULT_TXT_FIELD_ORDER):
            raise ValueError(
                "txt_field_order must contain company, date, address, total exactly once"
            )
        self.txt_field_order = tuple(txt_field_order)

    # -- scanning ----------------------------------------------------------
    def load_all(self, root: Path | str) -> list[DatasetRecord]:
        root = self._require_root(root)
        report = ScanReport()
        images = self._discover_images_by_stem(root)
        annotations: list[tuple[Path, dict[str, Any], str]] = []

        for path in sorted(root.rglob("*")):
            if not path.is_file():
                continue
            suffix = path.suffix.lower()
            if suffix == ".json":
                raw = self._read_json(path, report)
                if raw is None:
                    continue
                report.json_gt_files += 1
                annotations.append((path, raw, "json"))
            elif suffix == ".txt":
                if _is_box_annotation(path):
                    report.box_files_skipped += 1
                    continue
                fields = self._read_txt4(path, report)
                if fields is None:
                    continue
                report.txt_gt_files += 1
                annotations.append((path, fields, "txt4"))
            else:
                continue

        duplicates = self._duplicate_document_ids(annotations)
        if duplicates:
            raise SroieDuplicateDocumentIdError(duplicates)

        records: dict[str, DatasetRecord] = {}
        for path, data, gt_format in annotations:
            record = self._build_record(
                path,
                data,
                gt_format=gt_format,
                images=images,
                root=root,
                report=report,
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
        if not isinstance(data, dict):
            report.other_files_skipped += 1
            return None
        return data

    def _read_txt4(self, path: Path, report: ScanReport) -> dict[str, Any] | None:
        try:
            lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
        except OSError as e:
            report.other_files_skipped += 1
            report.warnings.append(f"unreadable TXT annotation skipped: {path}: {e}")
            return None
        lines = [line.strip() for line in lines]
        while lines and not lines[-1]:
            lines.pop()
        if len(lines) < 4:
            report.other_files_skipped += 1
            return None
        values = lines[:4]
        return {name: values[i] for i, name in enumerate(self.txt_field_order)}

    @staticmethod
    def _duplicate_document_ids(
        annotations: list[tuple[Path, dict[str, Any], str]],
    ) -> dict[str, tuple[Path, ...]]:
        by_id: dict[str, list[Path]] = {}
        for path, _, _ in annotations:
            by_id.setdefault(f"sroie:{path.stem}", []).append(path)
        return {
            doc_id: tuple(paths) for doc_id, paths in by_id.items() if len(paths) > 1
        }

    # -- record building ---------------------------------------------------
    def _build_record(
        self,
        gt_path: Path,
        data: dict[str, Any],
        *,
        gt_format: str,
        images: dict[str, tuple[Path, ...]],
        root: Path,
        report: ScanReport,
    ) -> DatasetRecord:
        stem = gt_path.stem
        document_id = f"sroie:{stem}"
        image_path = self._resolve_image(gt_path, images, root=root, report=report)
        issues: list[ValidationIssue] = []

        supplier_name = _text_field(_as_text(data.get("company")), "gt.company")
        supplier_address = _text_field(_as_text(data.get("address")), "gt.address")
        document_date = _date_field(_as_text(data.get("date")), issues=issues)
        total = _money_field(_as_text(data.get("total")), issues=issues)

        for key in sorted(k for k in data if k not in KNOWN_JSON_KEYS):
            issues.append(
                ValidationIssue(
                    field=None,
                    code=IssueCodes.EXTRA_ANNOTATION_CONTENT,
                    message=f"unmapped SROIE annotation key {key!r} preserved in raw GT only",
                    severity=IssueSeverity.WARNING,
                )
            )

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
            supplier_name=supplier_name,  # type: ignore[arg-type]
            supplier_address=supplier_address,  # type: ignore[arg-type]
            document_date=document_date,  # type: ignore[arg-type]
            total=total,  # type: ignore[arg-type]
            metadata=ExtractionMetadata(
                backend="sroie_adapter",
                backend_version=self.info.version,
                is_ground_truth=True,
                dataset=self.info.name,
                dataset_version=self.info.version,
                dataset_record_id=stem,
                annotated_fields=list(ANNOTATED_FIELDS),
                source_uris=[str(p) for p in source_paths],
                extra={"gt_format": gt_format},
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


def _as_text(value: Any) -> str | None:
    if value is None:
        return None
    return value if isinstance(value, str) else str(value)

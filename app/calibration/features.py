"""Turn evaluation prediction records into rows for the reliability model.

One row per *produced* field value (the things routing can accept or reject).
Fields the system didn't produce a value for (missed/skipped/unparseable GT)
are not in scope — nothing to accept there.
"""

from __future__ import annotations

import json
from collections.abc import Iterator
from pathlib import Path
from typing import Any

from app.common.contracts import FIELD_NAMES

MONEY_FIELDS = frozenset(
    ("subtotal", "tax", "service_charge", "discount_total", "other_adjustments", "total")
)

# what the model sees; keep it small and explainable
BASE_FEATURES = (
    "ocr_conf",
    "has_conf",
    "status_validated",
    "field_ambiguous",
    "doc_arith_error",
    "doc_issue_count",
    "raw_len",
    "is_money",
)
FEATURE_NAMES: tuple[str, ...] = BASE_FEATURES + tuple(f"f_{n}" for n in FIELD_NAMES)

#: Plain-language definitions recorded with every trained model, so a score
#: can be audited without reading this file.
FEATURE_DEFINITIONS: dict[str, str] = {
    "ocr_conf": "mean OCR confidence of the source line, 0..1; -1 when the engine gave none",
    "has_conf": "1 when the engine gave a confidence for the source line, else 0",
    "status_validated": "1 when business validation passed, else 0",
    "field_ambiguous": "1 when the field carries an ambiguity warning, else 0",
    "doc_arith_error": "1 when the document has an arithmetic_mismatch issue, else 0",
    "doc_issue_count": "number of distinct document-level validation issue codes",
    "raw_len": "character length of the raw extracted value",
    "is_money": "1 for amount fields (subtotal/tax/service/discount/total), else 0",
    "f_<field>": "one-hot indicator for the field being scored",
}

AMBIG_CODES = {"ambiguous_amount", "ambiguous_date", "ambiguous_currency"}
SCORED_OUTCOMES = {"correct", "incorrect", "false_positive"}


def build_features(
    field_name: str,
    *,
    pred_status: str,
    ocr_confidence: float | None,
    field_issue_codes: list[str] | tuple[str, ...] = (),
    doc_issue_codes: list[str] | tuple[str, ...] = (),
    raw_len: int = 0,
) -> dict[str, float]:
    """The one feature builder.

    Training (from prediction records) and serving (routing, from live
    documents) both call this. If the two paths ever disagree it's a bug,
    and there's a test that says so.
    """
    doc_codes = set(doc_issue_codes)
    row: dict[str, float] = {
        "ocr_conf": float(ocr_confidence) if ocr_confidence is not None else -1.0,
        "has_conf": 1.0 if ocr_confidence is not None else 0.0,
        "status_validated": 1.0 if pred_status == "validated" else 0.0,
        "field_ambiguous": 1.0 if set(field_issue_codes) & AMBIG_CODES else 0.0,
        "doc_arith_error": 1.0 if "arithmetic_mismatch" in doc_codes else 0.0,
        "doc_issue_count": float(len(doc_codes)),
        "raw_len": float(raw_len),
        "is_money": 1.0 if field_name in MONEY_FIELDS else 0.0,
    }
    for fname in FIELD_NAMES:
        row[f"f_{fname}"] = 1.0 if fname == field_name else 0.0
    return row


def iter_rows(
    pred_paths: list[Path] | tuple[Path, ...],
    allowed_ids: set[str] | None = None,
) -> Iterator[tuple[dict[str, float], int, str, str]]:
    """Yield (features, label, document_id, field_name) from predictions files.

    label: 1 = value matched ground truth, 0 = didn't (includes values
    produced where GT says the field is absent).
    """
    for path in pred_paths:
        with open(path, encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                rec = json.loads(line)
                doc_id = rec["document_id"]
                if allowed_ids is not None and doc_id not in allowed_ids:
                    continue
                doc_codes = rec.get("pred_issue_codes") or []
                for name, f in rec["fields"].items():
                    if f["outcome"] not in SCORED_OUTCOMES:
                        continue
                    ev = f.get("pred_evidence") or {}
                    row = build_features(
                        name,
                        pred_status=f.get("pred_status") or "",
                        ocr_confidence=ev.get("ocr_confidence"),
                        field_issue_codes=f.get("field_issue_codes") or [],
                        doc_issue_codes=doc_codes,
                        raw_len=len(f.get("pred_raw") or ""),
                    )
                    label = 1 if f["outcome"] == "correct" else 0
                    yield row, label, doc_id, name


def rows_to_matrix(
    rows: list[dict[str, float]], feature_names: tuple[str, ...] | list[str] = FEATURE_NAMES
) -> list[list[float]]:
    return [[float(r.get(n, 0.0)) for n in feature_names] for r in rows]


def load_split_ids(manifest_path: Path, split: str) -> set[str]:
    manifest: dict[str, Any] = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
    if split not in manifest.get("splits", {}):
        raise ValueError(f"split {split!r} not in manifest {manifest_path}")
    return set(manifest["splits"][split])


def assert_disjoint(id_sets: dict[str, set[str]]) -> None:
    """Hard fail if any two splits share document ids."""
    names = sorted(id_sets)
    for i, a in enumerate(names):
        for b in names[i + 1 :]:
            overlap = id_sets[a] & id_sets[b]
            if overlap:
                raise ValueError(
                    f"splits {a!r} and {b!r} overlap on {len(overlap)} id(s) — leakage"
                )

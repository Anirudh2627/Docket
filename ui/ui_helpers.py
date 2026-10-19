"""Pure helpers for the review UI — no streamlit imports, fully testable.

The streamlit app (ui/review_app.py) is a thin shell over these.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from app.common.contracts import FIELD_NAMES


def field_rows(
    extraction: dict[str, Any],
    routing: dict[str, Any] | None,
    reviews: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """One display row per schema field: model prediction, current value,
    review state, score, evidence. Model output and reviewer corrections are
    kept in separate columns — never conflated."""
    latest_review: dict[str, dict[str, Any]] = {}
    for r in reviews:  # reviews arrive in insertion order; last wins
        latest_review[r["field"]] = r

    routing_fields = (routing or {}).get("fields", {})
    rows = []
    for name in FIELD_NAMES:
        fv = extraction.get(name) or {}
        ev = fv.get("evidence") or {}
        review = latest_review.get(name)
        route = routing_fields.get(name) or {}
        rows.append(
            {
                "field": name,
                "status": fv.get("status"),
                "model_value": (
                    review["original_value"]
                    if review is not None and review["action"] == "correct"
                    else fv.get("value")
                ),
                "model_raw": fv.get("raw_value"),
                "current_value": fv.get("value"),
                "reviewed_by": review["reviewer"] if review else None,
                "review_action": review["action"] if review else None,
                "correction": review["corrected_value"] if review else None,
                "score": route.get("score"),
                "route_decision": route.get("decision"),
                "evidence_text": ev.get("source_text"),
                "evidence_locator": ev.get("locator"),
                "ocr_confidence": ev.get("ocr_confidence"),
                "evidence_method": ev.get("method"),
            }
        )
    return rows


def document_summary(extraction: dict[str, Any], routing: dict[str, Any] | None) -> dict[str, Any]:
    issues = extraction.get("validation_issues") or []
    return {
        "document_id": extraction.get("document_id"),
        "backend": (extraction.get("metadata") or {}).get("backend"),
        "is_ground_truth": (extraction.get("metadata") or {}).get("is_ground_truth", False),
        "decision": (routing or {}).get("decision"),
        "routing_reasons": (routing or {}).get("reasons", []),
        "error_issues": [i for i in issues if i.get("severity") == "error"],
        "warning_issues": [i for i in issues if i.get("severity") == "warning"],
    }


def draw_evidence_boxes(image_path: Path, boxes: list[dict[str, Any]], color="red") -> Any:
    """Render evidence bounding boxes onto a copy of the page image (PIL).

    Boxes come from our own JSON (never from document content); the image is
    only displayed, never executed or parsed as markup.
    """
    from PIL import Image, ImageDraw

    img = Image.open(image_path).convert("RGB")
    draw = ImageDraw.Draw(img)
    for b in boxes:
        draw.rectangle(
            [b["left"], b["top"], b["right"], b["bottom"]], outline=color, width=3
        )
    return img

"""Tests for the pure UI helpers (streamlit itself is not imported)."""

from __future__ import annotations

from pathlib import Path

from ui.ui_helpers import document_summary, draw_evidence_boxes, field_rows  # noqa: E402


def sample_extraction() -> dict:
    return {
        "document_id": "file:x:1",
        "metadata": {"backend": "rule_based", "is_ground_truth": False},
        "validation_issues": [
            {"code": "ambiguous_date", "severity": "warning",
             "field": "document_date", "message": "m"},
            {"code": "arithmetic_mismatch", "severity": "error", "field": None, "message": "m2"},
        ],
        "total": {
            "status": "extracted",
            "value": "39.96",
            "raw_value": "39.96",
            "evidence": {
                "source_text": "39.96",
                "locator": "p0:l11",
                "ocr_confidence": 0.97,
                "method": "rule_based:v0.1.0",
                "bounding_boxes": [
                    {"left": 1, "top": 2, "right": 3, "bottom": 4,
                     "page": 0, "space": "pixel"},
                ],
            },
        },
    }


class TestFieldRows:
    def test_model_and_current_without_review(self):
        rows = field_rows(sample_extraction(), None, [])
        total = next(r for r in rows if r["field"] == "total")
        assert total["model_value"] == "39.96"
        assert total["current_value"] == "39.96"
        assert total["reviewed_by"] is None
        assert total["ocr_confidence"] == 0.97

    def test_correction_shows_model_original_separately(self):
        reviews = [
            {
                "field": "total",
                "action": "correct",
                "original_value": "39.96",
                "corrected_value": "40.00",
                "reviewer": "alice",
            }
        ]
        extraction = sample_extraction()
        extraction["total"]["value"] = "40.00"  # post-review state
        rows = field_rows(extraction, None, reviews)
        total = next(r for r in rows if r["field"] == "total")
        assert total["model_value"] == "39.96"      # never overwritten
        assert total["current_value"] == "40.00"
        assert total["correction"] == "40.00"
        assert total["reviewed_by"] == "alice"

    def test_last_review_wins(self):
        reviews = [
            {"field": "total", "action": "correct", "original_value": "39.96",
             "corrected_value": "40.00", "reviewer": "alice"},
            {"field": "total", "action": "correct", "original_value": "40.00",
             "corrected_value": "41.00", "reviewer": "bob"},
        ]
        rows = field_rows(sample_extraction(), None, reviews)
        total = next(r for r in rows if r["field"] == "total")
        assert total["reviewed_by"] == "bob" and total["correction"] == "41.00"

    def test_routing_score_attached(self):
        routing = {"fields": {"total": {"decision": "approve", "score": 0.91}}}
        rows = field_rows(sample_extraction(), routing, [])
        total = next(r for r in rows if r["field"] == "total")
        assert total["score"] == 0.91 and total["route_decision"] == "approve"

    def test_all_schema_fields_present(self):
        rows = field_rows(sample_extraction(), None, [])
        from app.common.contracts import FIELD_NAMES

        assert [r["field"] for r in rows] == list(FIELD_NAMES)


class TestSummary:
    def test_issue_split(self):
        s = document_summary(sample_extraction(), {"decision": "human_review", "reasons": ["r"]})
        assert s["decision"] == "human_review"
        assert len(s["error_issues"]) == 1 and len(s["warning_issues"]) == 1
        assert s["backend"] == "rule_based"


class TestBoxes:
    def test_draw_boxes_returns_image(self, tmp_path: Path):
        from PIL import Image

        p = tmp_path / "img.png"
        Image.new("RGB", (100, 80), "white").save(p)
        img = draw_evidence_boxes(
            p, [{"left": 5, "top": 5, "right": 50, "bottom": 40, "page": 0, "space": "pixel"}]
        )
        assert img.size == (100, 80)

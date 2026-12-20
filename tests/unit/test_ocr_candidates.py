"""Unit tests for OCR preprocessing candidates, quality signals and line cleanup."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
from PIL import Image, ImageDraw

from app.common.contracts import BoundingBox
from app.ingestion.ocr.base import (
    OcrLine,
    OcrPage,
    OcrWord,
    dedupe_lines,
    sort_reading_order,
)
from app.ingestion.ocr.preprocess import (
    DEFAULT_CANDIDATES,
    PreprocessConfig,
    candidate_variants,
    detect_receipt_region,
    estimate_orientation,
    map_box_to_source,
    ocr_quality_signals,
    preprocess_image,
    quality_score,
)
from app.ingestion.ocr.tesseract import TesseractConfig, TesseractOcrEngine


def sample_receipt_image() -> Image.Image:
    img = Image.new("RGB", (220, 260), (225, 225, 225))
    draw = ImageDraw.Draw(img)
    draw.rectangle((35, 40, 185, 55), fill=(20, 20, 20))
    draw.rectangle((35, 70, 160, 85), fill=(20, 20, 20))
    draw.rectangle((35, 200, 120, 215), fill=(20, 20, 20))
    return img


def make_line(
    text: str, top: float, conf: float | None = 0.9, left: float = 10.0
) -> OcrLine:
    box = BoundingBox(
        left=left, top=top, right=left + max(20.0, len(text) * 8.0), bottom=top + 18.0
    )
    word = OcrWord(text=text, confidence=conf, box=box)
    return OcrLine(text=text, confidence=conf, box=box, words=[word])


def tsv(texts, confs, boxes, groups):
    n = len(texts)
    return {
        "level": [5] * n,
        "page_num": [1] * n,
        "block_num": [g[0] for g in groups],
        "par_num": [g[1] for g in groups],
        "line_num": [g[2] for g in groups],
        "word_num": list(range(1, n + 1)),
        "left": [b[0] for b in boxes],
        "top": [b[1] for b in boxes],
        "width": [b[2] for b in boxes],
        "height": [b[3] for b in boxes],
        "conf": confs,
        "text": texts,
    }


def test_candidate_variants_are_small_and_exclude_deskew_denoise():
    variants = candidate_variants()
    names = [v.name for v in variants]
    assert names == ["original", "autocontrast", "threshold", "upscale"]
    assert variants == DEFAULT_CANDIDATES
    for variant in variants:
        assert "deskew" not in variant.config.stages
        assert "denoise" not in variant.config.stages


def test_receipt_region_detection_crops_dark_content():
    img = sample_receipt_image()
    box = detect_receipt_region(img)
    assert box is not None
    left, top, right, bottom = box
    assert left < 35 and top < 40 and right > 185 and bottom > 215
    assert (right - left) * (bottom - top) < img.width * img.height


def test_receipt_region_returns_none_for_uniform_image():
    assert detect_receipt_region(Image.new("RGB", (120, 120), "white")) is None


def test_orientation_stage_rotates_landscape_only():
    landscape = Image.new("RGB", (200, 100), "white")
    assert estimate_orientation(landscape) == 90
    out, meta = preprocess_image(landscape, PreprocessConfig(stages=("orientation",)))
    assert out.size == (100, 200)
    assert meta["rotation_deg"] == 90

    portrait = Image.new("RGB", (100, 200), "white")
    out2, meta2 = preprocess_image(portrait, PreprocessConfig(stages=("orientation",)))
    assert out2.size == (100, 200)
    assert meta2["rotation_deg"] == 0


def test_crop_stage_metadata_and_box_mapping():
    img = sample_receipt_image()
    out, meta = preprocess_image(img, PreprocessConfig(stages=("crop_receipt",)))
    assert meta["crop_box"] is not None
    assert out.size != img.size
    # A box inside the cropped output maps back into source coordinates.
    source_box = map_box_to_source((5.0, 5.0, 25.0, 25.0), meta)
    assert source_box[0] > 0 and source_box[1] > 0
    assert source_box[2] > source_box[0] and source_box[3] > source_box[1]


def test_scale_mapping_round_trip():
    img = sample_receipt_image()
    _out, meta = preprocess_image(
        img, PreprocessConfig(stages=("grayscale", "upscale"), upscale_factor=2.0)
    )
    mapped = map_box_to_source((20.0, 40.0, 60.0, 80.0), meta)
    assert mapped == (10.0, 20.0, 30.0, 40.0)


def test_quality_signals_distinguish_text_from_empty():
    page = OcrPage(
        page_number=0,
        width=400,
        height=800,
        lines=[
            make_line("SHOP SDN BHD", 20, 0.9),
            make_line("TOTAL 39.96", 50, 0.85),
            make_line("DATE 15/03/2026", 80, 0.8),
        ],
    )
    signals = ocr_quality_signals(page)
    assert signals["meaningful_lines"] == 3
    assert signals["amount_like_tokens"] >= 2
    assert signals["date_like_tokens"] >= 1
    assert signals["empty"] is False
    assert 0.0 < signals["quality_score"] <= 1.0

    empty_page = OcrPage(page_number=0, width=100, height=100, lines=[])
    empty_signals = ocr_quality_signals(empty_page)
    assert empty_signals["empty"] is True
    assert empty_signals["quality_score"] == 0.0
    assert quality_score({"empty": True}) == 0.0


def test_quality_signals_report_duplicate_ratio():
    page = OcrPage(
        page_number=0,
        width=200,
        height=200,
        lines=[make_line("TOTAL 10.00", 20), make_line("TOTAL 10.00", 80)],
    )
    signals = ocr_quality_signals(page)
    assert signals["duplicate_line_ratio"] == 0.5


def test_quality_score_bounds_without_confidence():
    assert quality_score(
        {
            "mean_confidence": None,
            "alnum_ratio": 0.8,
            "noise_ratio": 0.1,
            "meaningful_lines": 5,
            "amount_like_tokens": 2,
            "date_like_tokens": 0,
            "duplicate_line_ratio": 0.0,
            "empty": False,
        }
    ) > 0.0


def test_dedupe_lines_removes_overlapping_duplicate_only():
    duplicate = [make_line("TOTAL 10.00", 20), make_line("TOTAL 10.00", 21)]
    assert len(dedupe_lines(duplicate)) == 1
    separate = [make_line("TOTAL 10.00", 20), make_line("TOTAL 10.00", 90)]
    assert len(dedupe_lines(separate)) == 2


def test_sort_reading_order_top_to_bottom():
    lines = [make_line("LATER", 80), make_line("EARLY", 20), make_line("MIDDLE", 50)]
    ordered = sort_reading_order(lines)
    assert [ln.text for ln in ordered] == ["EARLY", "MIDDLE", "LATER"]


def test_candidate_selection_picks_best_runtime_signal(monkeypatch):
    import pytesseract

    calls = {"n": 0}

    def fake_image_to_data(image, lang=None, config=None, output_type=None):
        calls["n"] += 1
        if image.mode == "RGB":
            # Original input is noisy and low confidence.
            return tsv(
                ["x", "??"],
                ["15", "10"],
                [(0, 0, 5, 5), (8, 0, 5, 5)],
                [(1, 1, 1), (1, 1, 2)],
            )
        return tsv(
            ["SHOP SDN BHD", "TOTAL", "39.96"],
            ["95", "96", "94"],
            [(10, 10, 120, 18), (10, 40, 60, 18), (80, 40, 40, 18)],
            [(1, 1, 1), (1, 1, 2), (1, 1, 2)],
        )

    monkeypatch.setattr(pytesseract, "image_to_data", fake_image_to_data)
    engine = TesseractOcrEngine(TesseractConfig(candidate_selection=True))
    page = engine.ocr_page(Image.new("RGB", (220, 260), "white"), page_number=0)
    assert calls["n"] == len(DEFAULT_CANDIDATES)
    assert page.preprocess["candidate_selection"] is True
    assert page.preprocess["candidate"] == "autocontrast"  # earliest best-scoring tie
    assert len(page.preprocess["candidate_candidates"]) == len(DEFAULT_CANDIDATES)
    assert page.preprocess["quality_signals"]["meaningful_lines"] >= 2
    assert " SHOP SDN BHD" in page.lines[0].text or page.lines[0].text == "SHOP SDN BHD"


def test_preprocess_config_rejects_bad_crop_margin():
    with pytest.raises(ValueError, match="crop_margin_ratio"):
        PreprocessConfig(stages=("crop_receipt",), crop_margin_ratio=0.9).validate()


def test_previous_grayscale_stage_still_binary_after_threshold():
    out, _meta = preprocess_image(
        sample_receipt_image(), PreprocessConfig(stages=("grayscale", "threshold"))
    )
    assert out.mode == "L"
    assert set(out.tobytes()).issubset({0, 255})


def test_signals_work_on_duck_typed_page():
    page = SimpleNamespace(
        lines=[SimpleNamespace(text="TOTAL 10.00", words=[SimpleNamespace(confidence=0.8)])]
    )
    signals = ocr_quality_signals(page)
    assert signals["line_count"] == 1
    assert signals["mean_confidence"] == 0.8

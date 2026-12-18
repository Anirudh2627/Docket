"""Unit tests for configurable OCR preprocessing (no tesseract required)."""

from __future__ import annotations

import pytest
from PIL import Image, ImageDraw

from app.ingestion.ocr.preprocess import (
    PreprocessConfig,
    estimate_skew_angle,
    preprocess_image,
)


def sample_image() -> Image.Image:
    img = Image.new("RGB", (120, 80), (210, 210, 210))
    draw = ImageDraw.Draw(img)
    draw.rectangle((10, 20, 110, 35), fill=(30, 30, 30))
    draw.rectangle((10, 50, 90, 62), fill=(60, 60, 60))
    return img


def test_unknown_stage_rejected():
    with pytest.raises(ValueError, match="unknown preprocessing stages"):
        preprocess_image(sample_image(), PreprocessConfig(stages=("sharpen",)))


def test_bad_upscale_and_threshold_rejected():
    with pytest.raises(ValueError, match="upscale_factor"):
        PreprocessConfig(stages=("upscale",), upscale_factor=9).validate()
    with pytest.raises(ValueError, match="threshold_block"):
        PreprocessConfig(stages=("threshold",), threshold_block=30).validate()


def test_empty_stages_returns_same_size_and_mode():
    img = sample_image()
    out, meta = preprocess_image(img, PreprocessConfig())
    assert out is img
    assert meta["stages"] == []
    assert meta["output_size"] == list(img.size)
    assert meta["output_mode"] == "RGB"


def test_grayscale_and_autocontrast():
    out, meta = preprocess_image(
        sample_image(), PreprocessConfig(stages=("grayscale", "autocontrast"))
    )
    assert out.mode == "L"
    assert out.size == (120, 80)
    assert meta["stages"] == ["grayscale", "autocontrast"]
    lo, hi = out.getextrema()
    assert lo == 0 and hi == 255


def test_upscale_changes_dimensions():
    out, meta = preprocess_image(
        sample_image(), PreprocessConfig(stages=("upscale",), upscale_factor=2.0)
    )
    assert out.size == (240, 160)
    assert meta["output_size"] == [240, 160]


def test_adaptive_threshold_produces_binary_image():
    out, _ = preprocess_image(sample_image(), PreprocessConfig(stages=("threshold",)))
    assert out.mode == "L"
    values = set(out.tobytes())
    assert values.issubset({0, 255})
    # Dark ink on light background must retain both classes.
    assert len(values) == 2


def test_denoise_and_deskew_keep_dimensions():
    out, meta = preprocess_image(
        sample_image(), PreprocessConfig(stages=("denoise", "deskew"))
    )
    assert out.size == (120, 80)
    assert meta["stages"] == ["denoise", "deskew"]
    assert meta["deskew_angle_deg"] is not None


def test_estimate_skew_angle_returns_finite_small_angle():
    angle = estimate_skew_angle(sample_image(), limit_deg=4.0, step_deg=2.0)
    assert angle in {-4.0, -2.0, 0.0, 2.0, 4.0}

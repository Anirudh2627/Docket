"""Smoke-check the VLM backend against the real HuggingFace API.

Two modes:

--tiny-random (default-safe):
    Downloads ONLY the small config/processor files (a few MB, gated behind
    --allow-download), builds a randomly-initialized, width/depth-reduced
    instance of the same architecture, and runs the full glue path:
    processor -> chat template -> generate -> new-token slicing ->
    (optional) logprob capture -> decode -> parse.
    OUTPUT TEXT IS MEANINGLESS BY DESIGN (random weights): this verifies
    MECHANICS on this machine, never quality.

real mode (no --tiny-random):
    Loads the actual pretrained weights (cache or explicit
    --allow-download) and runs one image end-to-end, reporting measured
    latency, peak RSS, raw model output, and parsed field values.

Why this script exists: the development sandbox may have too little RAM for
pretrained VLM weights (the sandbox used during Milestone 4 had ~1 GB total);
tiny-random proves the wrapper code against the live transformers API anyway,
and real mode is the one-command check on a capable machine (16 GB PC/Colab).
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from app.extraction.vlm import (  # noqa: E402
    VlmConfig,
    VlmJsonExtractor,
)
from app.extraction.vlm.backend import HuggingFaceVlm  # noqa: E402
from app.extraction.vlm.parsing import VlmOutputParseError, parse_vlm_output  # noqa: E402


def peak_rss_mb() -> float | None:
    """Peak RSS of this process, cross-platform best effort."""
    try:
        with open("/proc/self/status", encoding="utf-8") as f:
            for line in f:
                if line.startswith("VmHWM:"):
                    return int(line.split()[1]) / 1024
    except OSError:
        pass
    try:
        import resource

        usage = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        return usage / 1024 if sys.platform != "darwin" else usage / (1024 * 1024)
    except Exception:
        return None


def make_synthetic_receipt_png(path: Path) -> Path:
    from PIL import Image, ImageDraw, ImageFont

    lines = [
        "SYNTHETIC TEST MART SDN BHD",
        "NO.1, JALAN UJIAN 1",
        "RECEIPT NO: ST-2026-000123",
        "DATE: 15/03/2026",
        "SUBTOTAL 37.70",
        "GST 6% 2.26",
        "TOTAL RM 39.96",
    ]
    font = ImageFont.load_default(size=30)
    img = Image.new("RGB", (900, 420), "white")
    draw = ImageDraw.Draw(img)
    y = 20
    for ln in lines:
        draw.text((20, y), ln, fill="black", font=font)
        y += 52
    img.save(path, format="PNG")
    return path


def build_tiny_model(model_id: str, revision: str | None, local_only: bool):
    """Random-weight, reduced-size instance of the model's architecture."""
    from transformers import AutoConfig, AutoModelForImageTextToText, AutoProcessor

    config = AutoConfig.from_pretrained(model_id, revision=revision, local_files_only=local_only)

    def shrink(cfg) -> None:
        for attr, value in (
            ("hidden_size", 64),
            ("intermediate_size", 128),
            ("num_hidden_layers", 2),
            ("num_attention_heads", 4),
            ("num_key_value_heads", 4),
            ("dim", 64),
            ("depth", 2),
            ("num_heads", 4),
            ("embed_dim", 64),
        ):
            if hasattr(cfg, attr):
                setattr(cfg, attr, value)

    shrink(config)
    for sub in ("text_config", "vision_config"):
        if hasattr(config, sub):
            shrink(getattr(config, sub))
    model = AutoModelForImageTextToText.from_config(config)
    model.eval()
    processor = AutoProcessor.from_pretrained(
        model_id, revision=revision, local_files_only=local_only
    )
    return model, processor


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--model-id", default="HuggingFaceTB/SmolVLM-500M-Instruct")
    ap.add_argument("--revision", default=None)
    ap.add_argument("--tiny-random", action="store_true")
    ap.add_argument("--allow-download", action="store_true",
                    help="permit fetching config/processor/weights from the Hub")
    ap.add_argument("--image", type=Path, default=None,
                    help="image to run on (default: generated synthetic receipt)")
    ap.add_argument("--max-new-tokens", type=int, default=96)
    ap.add_argument("--capture-logprobs", action="store_true")
    ap.add_argument("--processor-longest-edge", type=int, default=None,
                    help="SmolVLM: cap image size (N*512 px); e.g. 1024")
    args = ap.parse_args(argv)

    local_only = not args.allow_download
    image_path = args.image
    if image_path is None:
        image_path = make_synthetic_receipt_png(REPO_ROOT / "artifacts" / "smoke_receipt.png")
        print(f"synthetic receipt image: {image_path} (SYNTHETIC, invented content)")

    processor_kwargs = {}
    if args.processor_longest_edge:
        processor_kwargs["size"] = {"longest_edge": args.processor_longest_edge}

    cfg = VlmConfig(
        model_id=args.model_id,
        model_revision=args.revision,
        device="cpu",
        dtype="float32",
        max_new_tokens=args.max_new_tokens,
        allow_download=args.allow_download,
        capture_logprobs=args.capture_logprobs,
        processor_kwargs=processor_kwargs,
    )

    t0 = time.perf_counter()
    if args.tiny_random:
        model, processor = build_tiny_model(args.model_id, args.revision, local_only)
        vlm = HuggingFaceVlm(cfg, model=model, processor=processor)
        print("mode: TINY-RANDOM (random weights — output text is meaningless by design)")
    else:
        vlm = HuggingFaceVlm(cfg)
        vlm.load()
        print("mode: REAL pretrained weights")
    load_s = time.perf_counter() - t0
    print(f"setup: {load_s:.1f}s | peak RSS after setup: {peak_rss_mb():.0f} MB")

    extractor = VlmJsonExtractor(cfg, model=vlm)
    t0 = time.perf_counter()
    generation = vlm.generate([image_path], extractor._prompt)
    gen_s = time.perf_counter() - t0
    print(f"generate: {gen_s:.1f}s | new_tokens={generation.new_tokens} | "
          f"mean_token_logprob={generation.mean_token_logprob} | "
          f"peak RSS: {peak_rss_mb():.0f} MB")
    print("RAW OUTPUT (first 400 chars):")
    print(repr(generation.text[:400]))

    try:
        parsed = parse_vlm_output(generation.text, model_id=cfg.model_id)
        print("\nPARSED FIELDS:")
        for name, fv in parsed.fields.items():
            print(f"  {name:<26} {fv.status.value:<18} {fv.value!r}")
        print("diagnostics:", json.dumps(parsed.diagnostics))
    except VlmOutputParseError as e:
        print(f"\nPARSE FAILURE (expected for tiny-random): {e.reason}")
        print(
            "NOTE: mechanics verified up to generation/decode; "
            "parse logic is unit-tested separately."
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

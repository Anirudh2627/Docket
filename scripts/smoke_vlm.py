"""Run the VLM backend end to end and save machine-readable evidence.

Two modes:

--tiny-random (mechanics only):
    Downloads ONLY the small config/processor files (a few MB, gated behind
    --allow-download), builds a randomly-initialized, width/depth-reduced
    instance of the same architecture, and runs the full glue path:
    processor -> chat template -> generate -> new-token slicing ->
    (optional) logprob capture -> decode -> parse.
    OUTPUT TEXT IS MEANINGLESS BY DESIGN (random weights): this verifies
    MECHANICS on this machine, never quality.

real mode (no --tiny-random):
    Loads the actual pretrained weights (cache or explicit
    --allow-download), runs one document image end to end (ingest -> VLM ->
    parse -> schema validation), and writes a JSON artifact with the raw
    output, parsed fields, latency, and peak memory. The artifact records
    the device that was ACTUALLY used.

Examples:
    python scripts/smoke_vlm.py --tiny-random --allow-download
    python scripts/smoke_vlm.py --device auto --allow-download \\
        --image examples/sample_run/sample_receipt.pdf

Weights are never downloaded unless --allow-download is passed.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import sys
import time
from datetime import UTC, datetime
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from app.extraction.vlm import (  # noqa: E402
    VlmConfig,
    VlmJsonExtractor,
    preset_config,
)
from app.extraction.vlm.backend import HuggingFaceVlm  # noqa: E402
from app.extraction.vlm.parsing import VlmOutputParseError  # noqa: E402
from app.extraction.vlm.prompts import prompt_sha256  # noqa: E402
from app.ingestion.documents import ingest_document  # noqa: E402
from app.validation.rules import ValidationConfig, validate_extraction  # noqa: E402


def peak_rss_mb() -> float | None:
    """Peak resident set size of this process, cross-platform best effort."""
    try:
        with open("/proc/self/status", encoding="utf-8") as f:
            for line in f:
                if line.startswith("VmHWM:"):
                    return int(line.split()[1]) / 1024
    except OSError:
        pass
    if sys.platform == "win32":
        try:
            import ctypes
            from ctypes import wintypes

            class PROCESS_MEMORY_COUNTERS(ctypes.Structure):
                _fields_ = [
                    ("cb", wintypes.DWORD),
                    ("PageFaultCount", wintypes.DWORD),
                    ("PeakWorkingSetSize", ctypes.c_size_t),
                    ("WorkingSetSize", ctypes.c_size_t),
                    ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                    ("PagefileUsage", ctypes.c_size_t),
                    ("PeakPagefileUsage", ctypes.c_size_t),
                ]

            counters = PROCESS_MEMORY_COUNTERS()
            counters.cb = ctypes.sizeof(PROCESS_MEMORY_COUNTERS)
            psapi = ctypes.WinDLL("psapi", use_last_error=True)
            psapi.GetProcessMemoryInfo.argtypes = [
                wintypes.HANDLE, ctypes.POINTER(PROCESS_MEMORY_COUNTERS), wintypes.DWORD
            ]
            psapi.GetProcessMemoryInfo.restype = wintypes.BOOL
            kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
            kernel32.GetCurrentProcess.restype = wintypes.HANDLE
            if psapi.GetProcessMemoryInfo(
                kernel32.GetCurrentProcess(), ctypes.byref(counters), counters.cb
            ):
                return counters.PeakWorkingSetSize / (1024 * 1024)
        except Exception:
            pass
        try:
            import psutil  # optional; not a project dependency

            return psutil.Process().memory_info().rss / (1024 * 1024)
        except Exception:
            return None
    try:
        import resource

        usage = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        return usage / 1024 if sys.platform != "darwin" else usage / (1024 * 1024)
    except Exception:
        return None


def accelerator_peak_mb(device: str) -> float | None:
    """Peak memory allocated on the accelerator actually used (if measurable)."""
    if device not in ("xpu", "cuda"):
        return None
    try:
        import torch

        if device == "xpu":
            return torch.xpu.max_memory_allocated(0) / (1024 * 1024)
        return torch.cuda.max_memory_allocated(0) / (1024 * 1024)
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
    path.parent.mkdir(parents=True, exist_ok=True)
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


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _json_default(obj):
    if hasattr(obj, "isoformat"):
        return obj.isoformat()
    return str(obj)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--preset", default=None, choices=["smolvlm", "qwen3_vl"],
                    help="model preset (sets model id, revision, dtype, prompt)")
    ap.add_argument("--model-id", default=None)
    ap.add_argument("--revision", default=None, help="pin an exact model revision")
    ap.add_argument("--prompt-style", default=None,
                    choices=["baseline", "strict_flat", "docket_flat"])
    ap.add_argument("--tiny-random", action="store_true")
    ap.add_argument(
        "--device", default="cpu", choices=["cpu", "xpu", "cuda", "auto"],
        help="execution device; 'auto' prefers xpu > cuda > cpu",
    )
    ap.add_argument("--dtype", default="float32", choices=["float32", "bfloat16", "float16"])
    ap.add_argument(
        "--allow-download", action="store_true",
        help="permit fetching config/processor/weights from the Hub",
    )
    ap.add_argument("--image", type=Path, default=None,
                    help="document image or PDF (default: generated synthetic receipt)")
    ap.add_argument("--max-new-tokens", type=int, default=256)
    ap.add_argument("--capture-logprobs", action="store_true")
    ap.add_argument("--cpu-fallback", action="store_true",
                    help="use CPU when an explicit xpu/cuda request is unavailable")
    ap.add_argument("--max-image-edge", type=int, default=None,
                    help="cap the longest image edge in pixels (0 disables)")
    ap.add_argument("--processor-longest-edge", type=int, default=None,
                    help="SmolVLM: cap image size (N*512 px); e.g. 1024")
    ap.add_argument("--out", type=Path, default=None,
                    help="artifact path (default: artifacts/vlm_smoke/<timestamp>.json)")
    args = ap.parse_args(argv)

    local_only = not args.allow_download
    synthetic_image = args.image is None
    image_path = args.image
    if image_path is None:
        image_path = make_synthetic_receipt_png(REPO_ROOT / "artifacts" / "smoke_receipt.png")
        print(f"synthetic receipt image: {image_path} (SYNTHETIC, invented content)")
    elif not image_path.exists():
        print(f"ERROR: image not found: {image_path}", file=sys.stderr)
        return 2

    processor_kwargs = {}
    if args.processor_longest_edge:
        processor_kwargs["size"] = {"longest_edge": args.processor_longest_edge}

    overrides = {
        "device": args.device,
        "dtype": args.dtype,
        "max_new_tokens": args.max_new_tokens,
        "allow_download": args.allow_download,
        "capture_logprobs": args.capture_logprobs,
        "processor_kwargs": processor_kwargs,
        "cpu_fallback": args.cpu_fallback,
    }
    if args.model_id:
        overrides["model_id"] = args.model_id
    if args.revision:
        overrides["model_revision"] = args.revision
    if args.prompt_style:
        overrides["prompt_style"] = args.prompt_style
    if args.max_image_edge is not None:
        overrides["max_image_edge"] = None if args.max_image_edge == 0 else args.max_image_edge
    if args.preset:
        cfg = preset_config(args.preset, **overrides)
    else:
        cfg = VlmConfig(
            model_id=args.model_id or "HuggingFaceTB/SmolVLM-500M-Instruct",
            model_revision=args.revision,
            device=args.device,
            dtype=args.dtype,
            max_new_tokens=args.max_new_tokens,
            allow_download=args.allow_download,
            capture_logprobs=args.capture_logprobs,
            processor_kwargs=processor_kwargs,
            cpu_fallback=args.cpu_fallback,
            **(
                {"max_image_edge": None if args.max_image_edge == 0 else args.max_image_edge}
                if args.max_image_edge is not None
                else {}
            ),
        )

    t0 = time.perf_counter()
    if args.tiny_random:
        model, processor = build_tiny_model(cfg.model_id, cfg.model_revision, local_only)
        vlm = HuggingFaceVlm(cfg, model=model, processor=processor)
        print("mode: TINY-RANDOM (random weights — output text is meaningless by design)")
    else:
        vlm = HuggingFaceVlm(cfg)
        vlm.load()
        print("mode: REAL pretrained weights")
    load_ms = (time.perf_counter() - t0) * 1000
    device_used = vlm._device or cfg.device
    rss = peak_rss_mb()
    print(
        f"model: {cfg.model_id} | revision: {vlm._resolved_revision} | "
        f"device: {device_used} | dtype: {cfg.dtype} | "
        f"load: {load_ms / 1000:.1f}s | peak RSS: {f'{rss:.0f} MB' if rss else 'n/a'}"
    )

    extractor = VlmJsonExtractor(cfg, model=vlm)
    work_dir = REPO_ROOT / "tmp" / "vlm_smoke_work"
    work_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    ingested = ingest_document(image_path, work_dir)
    ingest_ms = (time.perf_counter() - t0) * 1000

    t0 = time.perf_counter()
    output = None
    parse_error = None
    try:
        output = extractor.extract(ingested, None)
    except VlmOutputParseError as e:
        # A parse failure is a recorded result, not a crash: the artifact keeps
        # the reason and the raw prefix so the failure is auditable.
        parse_error = {"type": type(e).__name__, "reason": e.reason,
                       "raw_prefix": e.raw_prefix}
        print(f"\nPARSE FAILURE: {e.reason} (raw prefix: {e.raw_prefix!r})")
    except Exception as e:
        print(f"\nEXTRACTION FAILED: {type(e).__name__}: {e}", file=sys.stderr)
        return 1
    extract_ms = (time.perf_counter() - t0) * 1000

    fields_artifact: dict = {}
    generation: dict = {}
    raw_output = ""
    validation_issues: list = []
    if output is not None:
        document = validate_extraction(output.document, ValidationConfig())
        generation = output.document.metadata.extra["generation"]
        raw_output = output.diagnostics["raw_output"]
        validation_issues = [i.model_dump(mode="json") for i in document.validation_issues]
        rss_now = peak_rss_mb()
        print(
            f"extract: {extract_ms / 1000:.1f}s | generate: "
            f"{output.document.metadata.duration_ms / 1000:.1f}s | "
            f"new_tokens={generation['new_tokens']} | "
            f"mean_token_logprob={generation['mean_token_logprob']} | "
            f"peak RSS: {f'{rss_now:.0f} MB' if rss_now else 'n/a'}"
        )
        print("RAW OUTPUT (first 600 chars):")
        print(repr(raw_output[:600]))
        print("\nPARSED + VALIDATED FIELDS:")
        for name, fv in document.named_fields():
            data = fv.model_dump(mode="json")
            print(f"  {name:<26} {data['status']:<18} {data['value']!r}")
            fields_artifact[name] = data
        print("\nvalidation issues:", len(validation_issues))

    artifact = {
        "schema": "docket.vlm_smoke/1",
        "generated_at": datetime.now(UTC).isoformat(),
        "mode": "tiny_random" if args.tiny_random else "pretrained",
        "model": {
            "id": cfg.model_id,
            "revision_requested": cfg.model_revision,
            "revision_resolved": vlm._resolved_revision,
            **{
                k: v
                for k, v in vlm.describe().items()
                if k in ("n_parameters", "model_type", "torch_version", "transformers_version")
            },
        },
        "runtime": {
            "device_requested": cfg.device,
            "device": device_used,
            "dtype": cfg.dtype,
            "python": platform.python_version(),
            "platform": platform.platform(),
        },
        "document": {
            "path": str(image_path),
            "sha256": _sha256(image_path),
            "image_generated_by_script": synthetic_image,
            "page_count": ingested.page_count,
        },
        "prompt": {
            "version": extractor.prompt_info().get("prompt_version"),
            "style": extractor.prompt_info().get("prompt_style"),
            "sha256": prompt_sha256(extractor._prompt),
        },
        "timings_ms": {
            "load": round(load_ms, 1),
            "ingest": round(ingest_ms, 1),
            "extract": round(extract_ms, 1),
            "generate": (
                round(output.document.metadata.duration_ms, 1) if output is not None else None
            ),
        },
        "memory": {
            "peak_rss_mb": round(peak_rss_mb(), 1) if peak_rss_mb() else None,
            "accelerator_peak_mb": (
                round(accelerator_peak_mb(device_used), 1)
                if accelerator_peak_mb(device_used) is not None
                else None
            ),
        },
        "generation": {
            "new_tokens": generation.get("new_tokens"),
            "mean_token_logprob": generation.get("mean_token_logprob"),
            "generate_kwargs": generation.get("generate_kwargs"),
            "raw_output": raw_output,
        },
        "parse_error": parse_error,
        "fields": fields_artifact,
        "validation_issues": validation_issues,
    }

    out = args.out or (
        REPO_ROOT / "artifacts" / "vlm_smoke"
        / f"{cfg.model_id.split('/')[-1]}_{device_used}_{datetime.now(UTC):%Y%m%dT%H%M%SZ}.json"
    )
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(artifact, indent=2, default=_json_default), encoding="utf-8")
    print(f"\nartifact: {out}")
    if args.tiny_random:
        print("NOTE: random weights — this artifact is mechanics evidence, not quality.")
        return 0
    return 0 if parse_error is None else 1


if __name__ == "__main__":
    raise SystemExit(main())

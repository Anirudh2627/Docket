"""VLM JSON extraction backend (image-native, no OCR stage).

Design rules honored here:
- Weights load LAZILY on first ``generate`` call — importing this module or
  constructing the extractor touches no torch/transformers weights.
- Downloads are EXPLICIT: ``allow_download=False`` (default) forces
  ``local_files_only``; a missing cache entry fails with an actionable
  message instead of silently pulling gigabytes.
- Device is explicit ("cpu" default); ``xpu``/``cuda`` are never assumed and
  never silently substituted (requesting an unavailable device is an error).
  ``auto`` is the opt-in exception: it prefers XPU, then CUDA, then CPU, and
  records which device it resolved to.
- Decoding is deterministic (greedy, do_sample=False) and the full generate
  config + prompt hash are recorded per document.
- Only model-exposed signals are reported: ``mean_token_logprob`` exists only
  when scores were actually requested/captured; otherwise it is None. It is
  a generation-level signal for M5 features — never a per-field correctness
  probability.
- Model failures (load errors, generation errors, unparseable output) raise;
  the pipeline converts them into explicit FAILED results.

Verified against model cards (2026-10-16): SmolVLM-500M-Instruct
(Apache-2.0, Idefics3, AutoProcessor/AutoModelForVision2Seq path) and
Qwen2.5-VL-3B-Instruct (Qwen RESEARCH license — non-commercial;
research/evaluation use only; card path Qwen2_5_VLForConditionalGeneration —
implemented via the same generic AutoModel path).

Execution status: pretrained SmolVLM-500M-Instruct ran on an Intel Arc 130V
XPU on 2026-12-14 (``reports/vlm_smoke_v1/``): valid JSON, correct
subtotal/tax/total, wrong merchant/date fields. The suite still drives this
code with a fake model so tests never download weights; quality statements
need dataset runs, and only synthetic samples exist so far (docs/models.md).
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol

from app.common.contracts import (
    DocumentType,
    ExtractedDocument,
    ExtractionMetadata,
)
from app.common.normalization import DEFAULT_DATE_FORMATS, MoneyParsePolicy
from app.extraction.base import ExtractionBackend, ExtractionOutput
from app.extraction.vlm.parsing import VlmOutputParseError, parse_vlm_output
from app.extraction.vlm.prompts import (
    DOCKET_FLAT_PROMPT_VERSION,
    PROMPT_VERSION,
    STRICT_PROMPT_VERSION,
    build_docket_flat_prompt,
    build_extraction_prompt,
    build_strict_extraction_prompt,
    prompt_sha256,
)
from app.ingestion.documents import IngestedDocument

__all__ = [
    "HuggingFaceVlm",
    "VlmConfig",
    "VlmGeneration",
    "VlmJsonExtractor",
    "VlmModel",
]

_DTYPE_MAP = ("float32", "bfloat16", "float16")
_DEVICE_MAP = ("cpu", "xpu", "cuda", "auto")


@dataclass(frozen=True)
class VlmConfig:
    model_id: str = "HuggingFaceTB/SmolVLM-500M-Instruct"
    #: Pin an exact revision for reproducibility (recorded in metadata).
    model_revision: str | None = None
    #: "cpu" (default), "xpu" (Intel Arc), "cuda", or "auto" (xpu>cuda>cpu).
    device: str = "cpu"
    dtype: str = "float32"
    max_new_tokens: int = 512
    do_sample: bool = False  # deterministic greedy decoding
    seed: int = 42
    #: Explicit download gate. False => local_files_only=True.
    allow_download: bool = False
    #: Passed to AutoProcessor.from_pretrained (e.g. SmolVLM
    #: ``{"size": {"longest_edge": 1024}}``; Qwen ``{"min_pixels":…,
    #: "max_pixels":…}``) — the primary memory/speed lever.
    processor_kwargs: dict[str, Any] = field(default_factory=dict)
    #: How many rendered pages to send (receipts: 1).
    pages: int = 1
    #: Capture generation scores -> mean token logprob (model-exposed only).
    capture_logprobs: bool = False
    money_policy: MoneyParsePolicy = field(default_factory=MoneyParsePolicy)
    date_formats: tuple[str, ...] = DEFAULT_DATE_FORMATS
    document_type: DocumentType = DocumentType.RECEIPT
    #: "baseline", "strict_flat" or "docket_flat" (versioned prompts).
    prompt_style: str = "baseline"
    #: "auto" (from model id), "smolvlm" or "qwen3_vl".
    model_family: str = "auto"
    #: When an explicit xpu/cuda request is unavailable, use cpu and record it.
    #: False keeps the strict error (default, backward compatible).
    cpu_fallback: bool = False
    #: Resize input images so the longest edge is at most this many pixels.
    #: Lower values reduce visual tokens and memory. None disables resizing.
    max_image_edge: int | None = 1600

    def validate(self) -> None:
        if self.device not in _DEVICE_MAP:
            raise ValueError(
                f"device must be one of {_DEVICE_MAP} (explicit), got {self.device!r}"
            )
        if self.dtype not in _DTYPE_MAP:
            raise ValueError(f"dtype must be one of {_DTYPE_MAP}, got {self.dtype!r}")
        if not (1 <= self.max_new_tokens <= 4096):
            raise ValueError("max_new_tokens must be within [1, 4096]")
        if self.pages < 1:
            raise ValueError("pages must be >= 1")
        if self.prompt_style not in ("baseline", "strict_flat", "docket_flat"):
            raise ValueError(
                "prompt_style must be 'baseline', 'strict_flat' or 'docket_flat'"
            )
        if self.model_family not in ("auto", "smolvlm", "qwen3_vl"):
            raise ValueError("model_family must be 'auto', 'smolvlm' or 'qwen3_vl'")
        if self.max_image_edge is not None and self.max_image_edge < 64:
            raise ValueError("max_image_edge must be >= 64 or None")


@dataclass
class VlmGeneration:
    """Everything one generation exposes — nothing invented."""

    text: str
    model_id: str
    model_revision: str | None
    device: str
    dtype: str
    new_tokens: int | None
    mean_token_logprob: float | None
    duration_ms: float
    generate_kwargs: dict[str, Any]


class VlmModel(Protocol):
    """Mockable seam between the extractor and any model runtime."""

    def generate(self, image_paths: list[Path], prompt: str) -> VlmGeneration: ...

    def describe(self) -> dict[str, Any]: ...


class HuggingFaceVlm:
    """Transformers-backed implementation (weights loaded on first use)."""

    def __init__(self, config: VlmConfig, *, model: Any = None, processor: Any = None):
        """``model``/``processor`` may be injected pre-built (smoke tools and
        tests); otherwise weights load lazily on first use."""
        config.validate()
        self.config = config
        self._model: Any = model
        self._processor: Any = processor
        self._torch: Any = None
        #: Actual device after resolution (None until weights load).
        self._device: str | None = None
        if model is not None:
            # Injected weights never run load(); resolve the device here so
            # ``.to()`` gets a real device name (never "auto").
            self._device = self._resolve_device(
                config.device, cpu_fallback=config.cpu_fallback
            ) if config.device in ("auto", "xpu", "cuda") else config.device
        model_config = getattr(model, "config", None) if model is not None else None
        self._resolved_revision: str | None = (
            getattr(model_config, "_commit_hash", None)
            if model_config is not None
            else config.model_revision
        )

    @property
    def loaded(self) -> bool:
        return self._model is not None

    def load(self) -> None:
        if self._model is not None:
            return
        try:
            import torch
            from transformers import AutoProcessor
        except ImportError as e:
            raise RuntimeError(
                "VLM backend requires the 'vlm' extra: pip install -e '.[vlm]' "
                f"(import failed: {e})"
            ) from e
        cfg = self.config
        local_only = not cfg.allow_download
        try:
            processor = AutoProcessor.from_pretrained(
                cfg.model_id, revision=cfg.model_revision, local_files_only=local_only,
                **cfg.processor_kwargs,
            )
        except Exception as e:
            raise RuntimeError(
                f"cannot load processor for {cfg.model_id!r} "
                f"(local_files_only={local_only}): {type(e).__name__}: {e}. "
                "Pre-download the model (huggingface-cli download) or pass "
                "--vlm-allow-download to fetch it explicitly."
            ) from e

        dtype = getattr(torch, cfg.dtype)
        model_cls = self._resolve_model_class(cfg)
        device = self._resolve_device(cfg.device, torch, cpu_fallback=cfg.cpu_fallback)
        common_kwargs: dict[str, Any] = {
            "revision": cfg.model_revision,
            "local_files_only": local_only,
        }
        try:
            try:
                # transformers >= 4.56 renamed torch_dtype -> dtype.
                model = model_cls.from_pretrained(
                    cfg.model_id, dtype=dtype, **common_kwargs
                )
            except TypeError:
                model = model_cls.from_pretrained(
                    cfg.model_id, torch_dtype=dtype, **common_kwargs
                )
        except Exception as e:
            if self._is_oom(e):
                raise RuntimeError(
                    self._oom_message(cfg.model_id, device, "model load")
                ) from e
            raise RuntimeError(
                f"cannot load weights for {cfg.model_id!r} "
                f"(local_files_only={local_only}): {type(e).__name__}: {e}. "
                "Pre-download the model or pass --vlm-allow-download."
            ) from e
        try:
            model = model.to(device)
        except Exception as e:
            if self._is_oom(e):
                raise RuntimeError(
                    self._oom_message(cfg.model_id, device, "device placement")
                ) from e
            raise
        model.eval()
        torch.manual_seed(cfg.seed)

        self._torch = torch
        self._processor = processor
        self._model = model
        self._device = device
        # Record what actually got loaded (revision may resolve server-side).
        self._resolved_revision = getattr(model.config, "_commit_hash", cfg.model_revision)

    @staticmethod
    def _resolve_device(
        requested: str = "auto",
        torch_module: Any = None,
        *,
        cpu_fallback: bool = False,
    ) -> str:
        """Resolve a device request; an explicit unavailable request is an error
        unless ``cpu_fallback`` is explicitly enabled."""
        torch = torch_module
        if torch is None:
            import torch as torch_module  # type: ignore[no-redef]

            torch = torch_module

        def xpu_ok() -> bool:
            return bool(getattr(torch, "xpu", None) and torch.xpu.is_available())

        def cuda_ok() -> bool:
            return bool(torch.cuda.is_available())

        if requested == "auto":
            if xpu_ok():
                return "xpu"
            if cuda_ok():
                return "cuda"
            return "cpu"
        if requested == "xpu" and not xpu_ok():
            if cpu_fallback:
                return "cpu"
            raise RuntimeError(
                "device='xpu' requested but Intel XPU is not available; install the "
                "PyTorch XPU build (https://download.pytorch.org/whl/xpu) and check "
                "the Intel GPU driver, or choose 'cpu'/'auto' explicitly"
            )
        if requested == "cuda" and not cuda_ok():
            if cpu_fallback:
                return "cpu"
            raise RuntimeError(
                "device='cuda' requested but CUDA is not available; "
                "choose 'cpu', 'xpu' or 'auto' explicitly"
            )
        return requested

    @staticmethod
    def _resolve_model_class(config: VlmConfig | None = None):
        import transformers

        family = config.model_family if config is not None else "auto"
        model_id = config.model_id.casefold() if config is not None else ""
        if family == "auto" and "qwen3-vl" in model_id:
            family = "qwen3_vl"
        if family == "qwen3_vl":
            cls = getattr(transformers, "Qwen3VLForConditionalGeneration", None)
            if cls is None:
                cls = getattr(transformers, "AutoModelForImageTextToText", None)
            if cls is None:
                raise RuntimeError(
                    "Qwen3-VL requires a transformers version with Qwen3-VL "
                    "support (>= 4.57; this project was verified on 5.15.0)"
                )
            return cls
        # Preferred generic class in modern transformers; Vision2Seq as the
        # documented fallback (SmolVLM card uses it explicitly).
        cls = getattr(transformers, "AutoModelForImageTextToText", None)
        if cls is None:  # pragma: no cover - old transformers
            cls = transformers.AutoModelForVision2Seq
        return cls

    @staticmethod
    def _is_oom(error: BaseException) -> bool:
        name = type(error).__name__.casefold()
        text = str(error).casefold()
        return (
            "outofmemory" in name
            or "out of memory" in text
            or "alloc" in text and "memory" in text
            or "not enough memory" in text
        )

    @staticmethod
    def _oom_message(model_id: str, device: str, phase: str) -> str:
        return (
            f"VLM {phase} failed with an out-of-memory error for {model_id!r} on "
            f"device={device!r}. Free memory, close other apps, lower "
            "--vlm-max-new-tokens or --vlm-max-image-edge, use --vlm-dtype "
            "bfloat16 on XPU, or run with --vlm-device cpu (slower)."
        )

    def describe(self) -> dict[str, Any]:
        import transformers

        info: dict[str, Any] = {
            "runtime": "huggingface-transformers",
            "model_id": self.config.model_id,
            "model_family": self.config.model_family,
            "model_revision_requested": self.config.model_revision,
            "model_revision_resolved": self._resolved_revision,
            "transformers_version": transformers.__version__,
            "device_requested": self.config.device,
            "device": self._device or self.config.device,
            "cpu_fallback": self.config.cpu_fallback,
            "dtype": self.config.dtype,
            "max_image_edge": self.config.max_image_edge,
            "loaded": self.loaded,
        }
        if self.loaded:
            import torch

            info["torch_version"] = torch.__version__
            info["model_type"] = getattr(self._model.config, "model_type", None)
            info["n_parameters"] = sum(p.numel() for p in self._model.parameters())
        return info

    def unload(self) -> None:
        """Drop model/processor references and clear accelerator cache."""
        if self._model is None:
            return
        import gc

        device = self._device
        self._model = None
        self._processor = None
        gc.collect()
        torch = self._torch
        if torch is not None:
            try:
                if device == "xpu" and hasattr(torch, "xpu"):
                    torch.xpu.empty_cache()
                elif device == "cuda" and hasattr(torch, "cuda"):
                    torch.cuda.empty_cache()
            except Exception:  # pragma: no cover - best effort cleanup
                pass
        self._device = None

    def generate(self, image_paths: list[Path], prompt: str) -> VlmGeneration:
        self.load()
        from PIL import Image

        images = []
        try:
            for p in image_paths:
                im = Image.open(p).convert("RGB")
                edge = self.config.max_image_edge
                if edge is not None and max(im.size) > edge:
                    im.thumbnail((edge, edge), Image.Resampling.LANCZOS)
                images.append(im)
            messages = [
                {
                    "role": "user",
                    "content": [{"type": "image"} for _ in images]
                    + [{"type": "text", "text": prompt}],
                }
            ]
            text_prompt = self._processor.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True
            )
            gen_kwargs: dict[str, Any] = {
                "max_new_tokens": self.config.max_new_tokens,
                "do_sample": self.config.do_sample,
            }
            if self.config.capture_logprobs:
                gen_kwargs.update(output_scores=True, return_dict_in_generate=True)

            try:
                inputs = self._processor(
                    text=[text_prompt], images=images, return_tensors="pt"
                ).to(self._device)
                t0 = time.perf_counter()
                out = self._model.generate(**inputs, **gen_kwargs)
                duration_ms = (time.perf_counter() - t0) * 1000
            except Exception as e:
                if self._is_oom(e):
                    raise RuntimeError(
                        self._oom_message(
                            self.config.model_id,
                            self._device or self.config.device,
                            "generation",
                        )
                    ) from e
                raise

            if self.config.capture_logprobs:
                sequences, scores = out.sequences, out.scores
            else:
                sequences, scores = out, None
            prompt_len = inputs["input_ids"].shape[-1]
            new_ids = sequences[:, prompt_len:]
            text = self._processor.batch_decode(new_ids, skip_special_tokens=True)[0]

            mean_lp = None
            if scores:
                mean_lp = self._mean_token_logprob(scores, new_ids[0])
        finally:
            for im in images:
                im.close()

        return VlmGeneration(
            text=text,
            model_id=self.config.model_id,
            model_revision=self._resolved_revision,
            device=self._device or self.config.device,
            dtype=self.config.dtype,
            new_tokens=int(new_ids.shape[-1]),
            mean_token_logprob=mean_lp,
            duration_ms=duration_ms,
            generate_kwargs=gen_kwargs,
        )

    def _mean_token_logprob(self, scores: tuple, generated_ids: Any) -> float | None:
        """Mean log-prob of the actually generated tokens (model-exposed)."""
        import torch
        total, count = 0.0, 0
        for step, step_scores in enumerate(scores):
            if step >= generated_ids.shape[0]:
                break
            token_id = generated_ids[step]
            log_probs = torch.log_softmax(step_scores[0].float(), dim=-1)
            total += float(log_probs[token_id])
            count += 1
        return (total / count) if count else None


class VlmJsonExtractor(ExtractionBackend):
    """Schema-prompted VLM extraction with defensive JSON parsing."""

    name = "vlm_json"
    version = "0.1.0"
    requires_ocr = False  # image-native; the OCR stage is skipped

    def __init__(self, config: VlmConfig | None = None, model: VlmModel | None = None):
        self.config = config or VlmConfig()
        self.config.validate()
        #: Injectable seam: tests pass a fake; default constructs the lazy
        #: HuggingFace runtime (no weights load until first extract).
        self.model: VlmModel = model if model is not None else HuggingFaceVlm(self.config)
        if self.config.prompt_style == "strict_flat":
            self._prompt = build_strict_extraction_prompt()
            self._prompt_version = STRICT_PROMPT_VERSION
        elif self.config.prompt_style == "docket_flat":
            self._prompt = build_docket_flat_prompt()
            self._prompt_version = DOCKET_FLAT_PROMPT_VERSION
        else:
            self._prompt = build_extraction_prompt()
            self._prompt_version = PROMPT_VERSION
        self._prompt_hash = prompt_sha256(self._prompt)

    def prompt_info(self) -> dict[str, str]:
        """Prompt identity for run configs (experiments compare only when equal)."""
        return {
            "prompt_version": self._prompt_version,
            "prompt_sha256": self._prompt_hash,
            "prompt_style": self.config.prompt_style,
        }

    def extract(
        self, ingested: IngestedDocument, ocr: Any = None
    ) -> ExtractionOutput:
        page_paths = list(ingested.page_image_paths[: self.config.pages])
        if not page_paths:
            raise VlmOutputParseError("no_page_images", "")
        generation = self.model.generate(page_paths, self._prompt)
        # Whole-output parse failure raises VlmOutputParseError: explicit
        # pipeline FAILED, never a silent empty success. Raw prefix travels
        # with the exception for audit.
        parsed = parse_vlm_output(
            generation.text,
            model_id=self.config.model_id,
            money_policy=self.config.money_policy,
            date_formats=self.config.date_formats,
        )

        model_desc = (
            self.model.describe() if hasattr(self.model, "describe") else {}
        )
        doc = ExtractedDocument(
            document_id=ingested.document_id,
            document_type=self.config.document_type,
            validation_issues=parsed.issues,
            metadata=ExtractionMetadata(
                backend=self.name,
                backend_version=self.version,
                is_ground_truth=False,
                source_uris=[str(ingested.source_path), *map(str, page_paths)],
                duration_ms=generation.duration_ms,
                extra={
                    "prompt_version": self._prompt_version,
                    "prompt_sha256": self._prompt_hash,
                    "model": model_desc,
                    "generation": {
                        "new_tokens": generation.new_tokens,
                        "mean_token_logprob": generation.mean_token_logprob,
                        "generate_kwargs": generation.generate_kwargs,
                        "device": generation.device,
                        "dtype": generation.dtype,
                    },
                    "document_type_note": (
                        "document_type is a backend assumption, not a classification"
                    ),
                },
            ),
            **{
                name: fv for name, fv in parsed.fields.items()
            },
        )
        schema_errors = [
            {
                "field": issue.field,
                "code": issue.code,
                "severity": issue.severity.value,
                "message": issue.message,
            }
            for issue in parsed.issues
        ]
        diagnostics = {
            "parse_status": "ok",
            "truncated": False,
            "schema_valid": not any(
                issue.code == "schema_validation" for issue in parsed.issues
            ),
            "schema_errors": schema_errors,
            "parse": parsed.diagnostics,
            "raw_output": generation.text,  # local artifacts only; never in summaries
            "generation_duration_ms": round(generation.duration_ms, 1),
        }
        return ExtractionOutput(document=doc, diagnostics=diagnostics)

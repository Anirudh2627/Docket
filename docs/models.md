# Model backends: candidates, licenses, setup, and compatibility (Milestone 4)

Every fact below was **verified against primary sources on 2026-10-16**
(model cards, LICENSE files, HF API metadata) or **measured in this repo's
environments**. Nothing is assumed from model names.

## Backend catalog

| Backend | Interface | Stage | Status |
|---|---|---|---|
| `rule_based` | OCR (tesseract) → deterministic keyword/regex rules | M2 | ✅ fully executed incl. real-data benchmark (docs/evaluation.md) |
| `vlm_json` | image-native VLM → schema-prompted JSON → defensive parse | M4 | ✅ implemented, 40 mocked unit tests, **pretrained SmolVLM-500M executed on the Intel Arc XPU** (one synthetic document + five synthetic dev receipts, 2026-12-14); ⛔ no real-dataset numbers yet |
| `vlm_ocr_assisted` | OCR → field-relevant OCR lines + image → VLM JSON → evidence grounding + field guards + OCR-conflict check | Sprint 4 | ✅ implemented, unit tests with mocked model/OCR, **pretrained SmolVLM-500M executed on XPU** on the 5 synthetic dev receipts (2026-12-15): 1/5 exact, field accuracy 0.862, all 9 unprinted candidate values flagged `needs_review`, 25 grounded fields accepted with precision 1.000; ⛔ synthetic exploratory only, no real-dataset numbers |

All three implement `ExtractionBackend`; `vlm_json` sets `requires_ocr=False`
so the pipeline skips the OCR stage, while `vlm_ocr_assisted` requires OCR.
Sprint 4 details, evidence schema and the full three-approach comparison are in
`docs/evidence_grounding.md` and `reports/sprint4_evidence_grounding/`.

### Execution status: what has actually run

These three levels are different and are never conflated in reports.

| Level | What it exercises | Status |
|---|---|---|
| Mocked unit tests (40) | parser, device resolution, backend→document mapping, pipeline, routing boundary; a fake model, no torch | ✅ runs in the committed suite |
| Random-weight smoke (`scripts/smoke_vlm.py --tiny-random`) | processor → chat template → generate → token slicing → logprob capture → parse, on the real transformers API; output is garbage by design | ✅ executed 2026-10-16 in a 1 GB Linux sandbox (setup 10.3 s, 48 tokens, peak RSS 574 MB); recorded, not reproduced here |
| Pretrained inference (SmolVLM-500M) | actual extraction quality | ✅ executed 2026-12-14 on the Intel Arc 130V **XPU**, one synthetic sample: 121.8 s, 111 tokens, artifact in `reports/vlm_smoke_v1/` |
| Full API path with `DOCKET_EXTRACTOR=vlm_json` | upload → VLM → parse → validate → route → review queue | ✅ executed 2026-12-14 on XPU: job completed in 101.2 s, routed `human_review` |
| Pretrained inference on SROIE (any model) | dataset-level accuracy | ⛔ not run: the SROIE data is not downloaded in this checkout |

Pretrained weights (SmolVLM-500M-Instruct) are now downloaded and executed on
this laptop. That is real inference evidence for one synthetic receipt, not a
dataset benchmark: the VLM row of `reports/benchmark_v1/REPORT.md` stays
*pending* until a same-split run exists.

## Sprint 6 candidate refresh (HF API metadata checked 2026-12-18)

No new model was downloaded. Only the existing `models/hf` cache for
SmolVLM-500M-Instruct was used. The table adds two document-capable small
models to the Sprint 6 decision. Sizes are HF `safetensors` total file sizes;
mapped memory also needs activations, KV cache and image tokens.

| Candidate | Revision (HF API) | Parameters | License | Weights size | Intel XPU status | Quantization | Decision |
|---|---|---:|---|---:|---|---|---|
| `HuggingFaceTB/SmolVLM-500M-Instruct` | `753c1752602b5e739af7a7fa6947a635051897a3` | 507 M | Apache-2.0 | 1.02 GB (BF16) | Verified on Arc 130V XPU (Sprint 5: ~2.97 GB peak XPU, ~7–8 GB RSS) | transformers int8/int4 possible; not used | Keep as baseline |
| `HuggingFaceTB/SmolVLM2-2.2B-Instruct` | `be92141c8d0ceb98596a923c308ac2bbb4a7c466` | 2.25 B | Apache-2.0 | 8.99 GB | Same generic transformers path; no XPU run | GGUF/int4 community builds; not wired into Docket | Not downloaded: fp32 weights far exceed the observed XPU budget; bf16 (~4.5 GB) plus runtime is tight on this laptop |
| `Qwen/Qwen3-VL-2B-Instruct` | `89644892e4d85e24eaac8bacfd4f463576704203` | 2.13 B | Apache-2.0 | 4.26 GB (BF16) | Not verified on XPU | GGUF Q4/Q8 available; FP8 repo exists; transformers path not tested here | Best single pilot candidate on license and capability, but not selected: ~4.26 GB bf16 weights are already near the observed 4.29 GB adapter budget, before image tokens/activations |
| `Qwen/Qwen2.5-VL-3B-Instruct` | `66285546d2b821cf421d4f5eb2576359d3770cd3` | 3.75 B | Qwen RESEARCH (non-commercial) | 7.51 GB (BF16) | Not verified on XPU | bf16 CUDA; int4/GGUF | Rejected: non-commercial license and too large for local XPU |
| `vikhyatk/moondream2` | `5d6c926f44e26b07957b0dd315bbedcb4c17a5fe` | 1.93 B | Apache-2.0 | 3.85 GB (BF16) | Not verified on XPU; its usual runtime is a custom Photon/Transformers path | int8/int4 supported by vendor runtime; not wired into Docket | Not selected: no XPU verification and would need a new runtime adapter; document-query skills are strong but long-form JSON schema adherence is untested |

**Sprint 6 selection:** no additional model was downloaded for a pilot.
Qwen3-VL-2B-Instruct is the first candidate to try if a larger XPU budget or
quantized XPU runtime is verified. Claiming it runs on this Arc GPU without a
measurement would be wrong.

## Model comparison (parameter counts from the HF API, checked 2026-12-14)

| Candidate | Parameters | Weights in fp32 / bf16 | Intel XPU | Quantization | Document extraction fit | Main limits |
|---|---|---|---|---|---|---|
| **`HuggingFaceTB/SmolVLM-500M-Instruct`** (primary) | 507 M | ≈ 2.0 GB / 1.0 GB | Yes, verified on Arc 130V below | int8/int4 possible via transformers quantization, not used here | Small Idefics3 model; follows a strict JSON prompt; good for a cheap baseline, weak on dense receipts | Limited reading accuracy on small text; 8-field JSON is near its capacity |
| `HuggingFaceTB/SmolVLM2-2.2B-Instruct` (fallback) | 2.25 B | ≈ 9.0 GB / 4.5 GB | Expected (same PyTorch path), **not run** | int8/int4 would be needed to fit 8 GB | Better instruction following and OCR-ish reading than the 500M model; Apache-2.0 | 4.5 GB bf16 leaves little room on a 4–8 GB device; CPU fp32 is slow |
| `Qwen/Qwen2.5-VL-3B-Instruct` | 3.75 B | ≈ 15 GB / 7.5 GB | Not verified; no XPU run | bf16 on CUDA; int4/GGUF for small GPUs | Strongest document understanding and JSON adherence of the three | **Non-commercial Qwen RESEARCH license**; 7.5 GB bf16 does not fit the laptop's 4.29 GB WMI VRAM |

**Selection.** Primary = SmolVLM-500M-Instruct: Apache-2.0, small enough for
8 GB of shared memory, and the only candidate verified end to end on this
laptop's Intel Arc XPU. Fallback = SmolVLM2-2.2B-Instruct: same family and
license, more capacity, needs quantization or a CUDA host. Qwen2.5-VL-3B
stays the documented accuracy ceiling for a GPU host, not the local default.

### Measured pretrained run (2026-12-14, Intel Arc XPU)

`reports/vlm_smoke_v1/` holds the artifacts. One synthetic receipt, fp32:

| Measure | Value |
|---|---|
| Device used | `xpu` (Intel Arc 130V) |
| Load time | 70.3 s |
| Generation | 121.8 s, 111 new tokens |
| Peak process RSS | 7,631 MB |
| Peak XPU allocation | 2,968 MB |
| Parse | valid JSON, 8/8 keys |
| Correct fields | total, subtotal, tax, currency |
| Wrong fields | supplier name/address, receipt number, date (line-item text copied into them) |

Five synthetic documents (invented receipts, **not a benchmark**):

| Extractor | Device | Doc exact match | Field accuracy | Mean latency |
|---|---|---|---|---|
| `vlm_json` SmolVLM-500M | XPU fp32 | 0/5 | 0.862 | 34.99 s |
| `rule_based` | CPU tesseract | 3/5 | 1.000 | 0.36 s |

Conclusion, stated plainly: the pretrained VLM path works on this laptop, and
on crisp synthetic receipts the 500M model is currently **less accurate than
the OCR baseline**, mostly by filling fields that are not printed. Real-receipt
accuracy is still unknown.

## Verified model candidates

### HuggingFaceTB/SmolVLM-500M-Instruct (CPU verification default)

- License: **Apache 2.0** (model card, verified)
- Architecture: Idefics3-based; `AutoProcessor` + `AutoModelForImageTextToText`
  (card documents `AutoModelForVision2Seq`; both resolve in transformers 4.57.6)
- Revision pinned for this project: `a7da5b986cb59b408707209984f360a5f4ad7e47`
- Card claim: runs one-image inference in ~1.23 GB **GPU** RAM; CPU fp32
  working set ≈ 2–3 GB (weights ≈ 2 GB) — fine on the 16 GB dev PC, too big
  for the 1 GB sandbox
- Memory lever: `processor_kwargs={"size": {"longest_edge": N*512}}` (default
  N=4 → 2048²; smaller N ⇒ fewer visual tokens ⇒ less RAM/time)

### Qwen/Qwen2.5-VL-3B-Instruct (GPU/Colab candidate)

- License: **Qwen RESEARCH LICENSE AGREEMENT — NON-COMMERCIAL** ("for
  research or evaluation purposes only"; commercial use requires requesting a
  license from Alibaba Cloud). Verified from the repo's LICENSE file text.
  This project's experiments fall under research/evaluation; the model must
  NOT be bundled into any commercial release.
- Revision recorded: `66285546d2b821cf421d4f5eb2576359d3770cd3`
- Requires `transformers>=4.49` (Qwen2.5-VL support); card usage:
  `Qwen2_5_VLForConditionalGeneration` + `AutoProcessor`; the canonical
  snippet uses `qwen_vl_utils.process_vision_info`, which Docket avoids by
  passing PIL images straight to the processor (same documented inputs path)
- Memory: community report on the card cites ~8.5 GiB VRAM for 3B →
  Colab T4 (16 GB) fits in bf16; control visual tokens with processor
  `min_pixels`/`max_pixels` (card documents e.g. `256*28*28 … 1280*28*28`)
- Not GPU-executed in this sandbox (no GPU); the code path is the same
  generic AutoModel path verified via tiny-random

**Local-hardware verdict (measured 2026-12-14).** The project laptop reports
16.7 GB RAM, an Intel Arc 130V GPU, and 4.29 GB AdapterRAM through Windows
WMI (the product name says 8 GB; WMI is the conservative number). PyTorch
2.14.1+xpu reports `torch.xpu.is_available() == True` with one device, so the
backend now supports `xpu` and `auto` (xpu > cuda > cpu).

SmolVLM-500M-Instruct in float32 was executed on that XPU: **2.90 GB peak
accelerator allocation, 7.63 GB process peak RSS, 121.8 s for one 111-token
generation**, model load 70.3 s. It fits and it runs. The timing is slow
because fp32 is used and the prompt sends the full 2048 px image; lower
`processor_kwargs={"size": {"longest_edge": 1024}}` cuts visual tokens.

Qwen2.5-VL-3B in bf16 needs about 7.5 GB for weights alone, above the 4.29 GB
WMI value, and no XPU run was attempted. Local Qwen2.5-VL-3B remains
**unverified and not recommended**; use a CUDA host or Colab, or quantize it.
Qwen stays the documented accuracy ceiling, not the default.

Rejected/deferred candidates: PaddleOCR-based pipelines (heavy deps, XPU
support unverified — spec forbids assuming it), LayoutLMv3-style token-
classification backend (meaningful future addition, out of M4 scope), GGUF/
llama.cpp VLM path (extra dependency stack for no M4 deliverable gain).

## Setup

### Python deps (explicit, optional extra — core stays light)

```powershell
# Windows 11 (PowerShell), CPU:
py -3.11 -m venv .venv; .venv\Scripts\Activate.ps1
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -e ".[vlm]"
```

```bash
# Linux / Colab:
pip install torch --index-url https://download.pytorch.org/whl/cpu   # Colab: skip, torch preinstalled (CUDA)
pip install -e ".[vlm]"
```

The pretrained run above used transformers 5.15.0 and torch 2.14.1+xpu (both
recorded in the artifact). The earlier random-weight smoke ran against
transformers 4.57.6 (`experiments/NOTES.md`), so the `<5` cap in the `vlm`
extra was too tight and is now `<6`. CUDA and XPU are never assumed;
`--vlm-device cuda`/`xpu` error out clearly when the device is absent, and
`--vlm-device auto` records which device it resolved to.

### Intel Arc (XPU) setup, Windows

```powershell
pip install torch torchvision --index-url https://download.pytorch.org/whl/xpu
pip install -e ".[vlm]"
python -c "import torch; print(torch.xpu.is_available(), torch.xpu.get_device_name(0))"
python scripts/smoke_vlm.py --device xpu --allow-download \
    --image examples/sample_run/sample_receipt.pdf --capture-logprobs
```

If XPU is unavailable, `--device cpu` works unchanged (slower), and
`--device auto` falls back to CPU with the resolved device recorded.

### Weight downloads are explicit

Weights are NEVER auto-downloaded by default (`allow_download=False` →
`local_files_only=True`). Pre-download once:

```bash
export HF_HOME=$PWD/models/hf        # keep weights out of Git (models/ is gitignored)
huggingface-cli download HuggingFaceTB/SmolVLM-500M-Instruct \
    --revision a7da5b986cb59b408707209984f360a5f4ad7e47
```

or pass `--vlm-allow-download` on first run to fetch explicitly. Set
`HF_HOME` to a **disk-backed** directory (lesson learned: a RAM-backed
`/tmp` cache made weight `mmap` fail with "Cannot allocate memory").

### Mechanics check without weights (`smoke_vlm.py --tiny-random`)

Builds a randomly-initialized, reduced-size instance of the same
architecture (config/processor files only, a few MB) and exercises
processor → chat template → generate → token slicing → logprob capture →
decode → parse. Output text is meaningless by design; it verifies the glue,
never quality:

```bash
python scripts/smoke_vlm.py --tiny-random --allow-download --capture-logprobs
```

Executed 2026-10-16 in the 1 GB sandbox: setup 10.3 s, 48 tokens in 1.5 s,
peak RSS 574 MB, `mean_token_logprob` captured from real scores, garbage
output correctly rejected by the parser (`no_json_object`).

## Comparative evaluation on the same split

Identical documents, identical harness; only the backend differs.
`run_config.json` pins prompt sha256, model id/revision, decode config —
runs are comparable only when those match.

```bash
# A) rule_based + tesseract (already executed; see docs/evaluation.md)
python scripts/run_evaluation.py --dataset sroie \
    --root data/raw/sroie-mirror/data \
    --split-manifest experiments/splits/sroie_v1.manifest.json \
    --split validation --out-dir experiments/runs/sroie_val_rulebased_v1

# B) SmolVLM-500M on a 16 GB CPU machine (slow: minutes/document on CPU)
python scripts/run_evaluation.py --dataset sroie \
    --root data/raw/sroie-mirror/data \
    --split-manifest experiments/splits/sroie_v1.manifest.json \
    --split validation --out-dir experiments/runs/sroie_val_smolvlm500m_v1 \
    --extractor vlm_json \
    --vlm-model-id HuggingFaceTB/SmolVLM-500M-Instruct \
    --vlm-revision a7da5b986cb59b408707209984f360a5f4ad7e47 \
    --vlm-processor-kwarg 'size={"longest_edge": 1048576}' \
    --vlm-capture-logprobs

# C) Qwen2.5-VL-3B on Colab T4 (free tier), research license applies
#    Notebook cell:
#      !apt-get -qq install tesseract-ocr   (only if also running rule_based)
#      !git clone <your-fork> docket && cd docket && pip install -e ".[vlm]"
#      mount Drive with the dataset + manifest, then:
python scripts/run_evaluation.py --dataset sroie \
    --root data/raw/sroie-mirror/data \
    --split-manifest experiments/splits/sroie_v1.manifest.json \
    --split validation --out-dir experiments/runs/sroie_val_qwen25vl3b_v1 \
    --extractor vlm_json \
    --vlm-model-id Qwen/Qwen2.5-VL-3B-Instruct \
    --vlm-revision 66285546d2b821cf421d4f5eb2576359d3770cd3 \
    --vlm-device cuda --vlm-dtype bfloat16 --vlm-allow-download \
    --vlm-processor-kwarg 'max_pixels=1003520' \
    --vlm-capture-logprobs
```

The `test` split stays sealed for all of these (the CLI refuses it without
`--allow-test-split`, and using that flag is recorded in the run config).

## Honesty rules encoded in this backend

- Deterministic decoding: greedy (`do_sample=False`), seed recorded.
- Prompts: fixed, versioned (`docket-vlm-prompt/1.0`), sha256 recorded per
  document; document image is framed as untrusted data; the parser accepts
  only schema keys — injected instructions inside receipts can at worst
  pollute their own field values (unit-tested), never trigger behavior.
- Only model-exposed signals are reported: `mean_token_logprob` exists only
  when scores were actually captured; there is no invented per-field
  confidence. Model prose/explanations are ignored (extra keys dropped and
  logged as `ignored_keys`).
- Whole-output parse failures raise → the pipeline records an explicit
  FAILED; per-field problems become EXTRACTED_INVALID/MISSING + issues.
  A failed generation never becomes an empty "successful" document.
- `run_evaluation.py` fails fast (exit 2) when weights cannot load, instead
  of silently producing N failed documents.

## Sprint 7: Qwen3-VL-2B pilot backend (implemented, not yet executed)

Sprint 6 selected no new model. Sprint 7 integrates `Qwen/Qwen3-VL-2B-Instruct`
as an opt-in pilot without downloading weights. The Sprint 6 caution still
applies: **no Qwen inference was executed, so XPU compatibility and accuracy
are unverified.**

| Item | Verified value |
|---|---|
| Repository | `Qwen/Qwen3-VL-2B-Instruct` |
| Pinned revision | `89644892e4d85e24eaac8bacfd4f463576704203` |
| License | Apache-2.0 |
| Parameters | 2,127,532,032 |
| BF16 weight size | ~4.26 GB |
| Architecture / model type | `Qwen3VLForConditionalGeneration` / `qwen3_vl` |
| Transformers requirement | Qwen3-VL support; model config records `4.57.0.dev0`. Local environment has `5.15.0` and exposes both `Qwen3VLForConditionalGeneration` and `AutoModelForImageTextToText`. |
| Intel XPU | Not verified for this model. Local torch XPU sees the Arc 130V; that does not prove Qwen runs on it. |

What is implemented:

- `app/extraction/vlm/presets.py`: named presets `smolvlm` and `qwen3_vl`.
  The Qwen preset pins the model ID and revision, uses `bfloat16`, the
  `docket_flat` prompt, `max_new_tokens=256` and `max_image_edge=1280`.
  The SmolVLM preset keeps `model_revision=None` so existing caches keep
  working, with `float32`, `strict_flat` and longest edge 1024.
- Prompt `docket-vlm-docket-flat/1.0` (`build_docket_flat_prompt`) asks for
  Docket's flat receipt schema only, JSON only, `null` for absent values, no
  currency guesses, no menu/item arrays, and treats OCR text as evidence, not
  ground truth. Its sha256 is recorded in run metadata.
- Backend: model class resolution (`Qwen3VLForConditionalGeneration`, with
  `AutoModelForImageTextToText` fallback), revision pin, device selection
  (`cpu`/`xpu`/`cuda`/`auto`), explicit `cpu_fallback`, image edge cap,
  generation cap, OOM error messages, logging of model/device/time/failure,
  and explicit `unload()` cleanup.
- Parsing: `VlmOutputParseError` separates truncation from invalid JSON and
  schema errors; schema diagnostics record `schema_valid`, `schema_errors`
  and ignored extra keys (for example CORD-style `menu`).
- API and evaluator: `DOCKET_VLM_PRESET=qwen3_vl` or evaluator backends
  `qwen3_vl` / `ocr_qwen3_vl` select it without source edits. Weights remain
  cache-only unless an explicit download flag is passed.
- Fallback: if Qwen cannot load or fit on this laptop, keep the existing
  SmolVLM-500M backend (`--backend smolvlm` or `--backend ocr_smolvlm`, or
  `DOCKET_VLM_PRESET=smolvlm`).

Memory note: ~4.26 GB BF16 weights are close to the laptop's shared GPU
budget (8 GB product name, 4.29 GB WMI AdapterRAM); image tokens, KV cache and
activations need additional memory. Lower `--vlm-max-image-edge` or
`--vlm-max-new-tokens` if memory is tight, or use CPU with `float32`
(slower).

Exact download, cache check, smoke, one-document and dev commands:
`docs/sprint7.md`. Real execution status: Qwen not downloaded, not executed
on XPU or CPU.

# Model backends: candidates, licenses, setup, and compatibility (Milestone 4)

Every fact below was **verified against primary sources on 2026-10-16**
(model cards, LICENSE files, HF API metadata) or **measured in this repo's
environments**. Nothing is assumed from model names.

## Backend catalog

| Backend | Interface | Stage | Status |
|---|---|---|---|
| `rule_based` | OCR (tesseract) → deterministic keyword/regex rules | M2 | ✅ fully executed incl. real-data benchmark (docs/evaluation.md) |
| `vlm_json` | image-native VLM → schema-prompted JSON → defensive parse | M4 | ✅ implemented, 34 mocked unit tests, transformers glue verified via `smoke_vlm.py --tiny-random` (random weights); ⛔ pretrained weights never run anywhere in this project, so no VLM accuracy/latency numbers exist; one-command Colab/16 GB-PC reproduction below |

Both implement `ExtractionBackend`; the VLM sets `requires_ocr=False` so the
pipeline skips the OCR stage entirely (verified in tests).

### Execution status: what has actually run

These three levels are different and are never conflated in reports.

| Level | What it exercises | Status |
|---|---|---|
| Mocked unit tests (34) | parser, backend→document mapping, pipeline, routing boundary; a fake model, no torch | ✅ runs in the committed suite |
| Random-weight smoke (`scripts/smoke_vlm.py --tiny-random`) | processor → chat template → generate → token slicing → logprob capture → parse, on the real transformers API; output is garbage by design | ✅ executed 2026-10-16 in a 1 GB Linux sandbox (setup 10.3 s, 48 tokens, peak RSS 574 MB); recorded, not reproduced here |
| Pretrained inference (SmolVLM-500M or Qwen2.5-VL-3B) | actual extraction quality | ⛔ never executed; no artifact exists |

No pretrained weights have been downloaded or run in any checkout of this
project. That is why the VLM row of `reports/benchmark_v1/REPORT.md` is
marked *pending* and why milestone 4 is not claimed as complete.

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
WMI (the product name says 8 GB; WMI is the conservative number). No torch or
transformers package is installed in this checkout, and no Qwen inference was
run. The current backend supports only `cpu` and `cuda`; it has no Intel XPU
path. Qwen2.5-VL-3B in bf16 needs about 6 GB for weights alone, before vision
activations and runtime overhead. That is marginal on an 8 GB device and
above the 4.29 GB WMI value. CPU float32 needs roughly 12 GB+ for weights and
is likely too slow or memory-tight with the operating system. Therefore local
Qwen2.5-VL-3B support is **unverified and not recommended**. Use a CUDA host
or Colab T4 for Qwen, or SmolVLM-500M on CPU. The default model remains
SmolVLM; Qwen stays the documented GPU candidate and was not silently
replaced.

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

The random-weight smoke test ran against transformers 4.57.6 (recorded in
`experiments/NOTES.md`). This checkout has no torch/transformers install, so
the exact version combination for a pretrained run has not been re-verified
here; record it in `run_config.json` when you do run one. CUDA is never
assumed; `--vlm-device cuda` errors out clearly when CUDA is absent.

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

# Sprint 7 — OCR-first pipeline and Qwen3-VL-2B guide

This guide covers the new OCR pipeline, the Qwen3-VL-2B pilot backend, the
unified CORD evaluator, and the commands needed on the user's laptop.

The implementation is complete and unit-tested. Real OCR development runs
were executed on the 24-document CORD dev subset. **Qwen3-VL-2B weights were
not downloaded, and Qwen inference (on XPU or CPU) has NOT been run yet.**
Intel XPU compatibility for Qwen3-VL-2B is unverified.

## 1. Model facts

| Item | Value |
|---|---|
| Model repository | `Qwen/Qwen3-VL-2B-Instruct` |
| Pinned revision | `89644892e4d85e24eaac8bacfd4f463576704203` |
| License | Apache-2.0 |
| Parameters | 2,127,532,032 (~2.13 B) |
| Architecture / model type | `Qwen3VLForConditionalGeneration` / `qwen3_vl` |
| Weight size | ~4.26 GB in BF16 (safetensors); ~8.5 GB in FP32 |
| Processor | `AutoProcessor` (chat template included in the repo) |
| Model class | `Qwen3VLForConditionalGeneration` (fallback `AutoModelForImageTextToText`) |
| Required Transformers | Qwen3-VL support; model config records `4.57.0.dev0`. Current local environment has `5.15.0`. |
| Local device status | PyTorch `2.14.1+xpu` sees `Intel(R) Arc(TM) 130V GPU (8GB)` |
| Qwen XPU status | **Not verified.** No weights were downloaded during Sprint 7. |

The 4.26 GB BF16 weights are close to the laptop's shared GPU budget (8 GB
product name, 4.29 GB WMI AdapterRAM). Activations, KV cache and image tokens
need extra memory. A fit is possible but not guaranteed.

## 2. Dependencies and installation (Windows)

The project requires Python 3.11+. Tesseract 5.4.0 is a separate system
install, already present on the laptop.

### Existing environment (keep the current XPU PyTorch)

Do **not** install CUDA. From the repository root in PowerShell:

```powershell
# Optional check of what is already installed
python -c "import torch, transformers; print(torch.__version__, torch.xpu.is_available(), transformers.__version__)"

# VLM extra only (torch/transformers already present in this environment)
python -m pip install -e ".[vlm,dev]"
```

If Transformers is older than 5.15, upgrade it explicitly:

```powershell
python -m pip install "transformers>=5.15,<6" "accelerate>=0.30"
```

### Fresh Windows 11 environment

```powershell
cd docket
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
# Intel Arc XPU PyTorch build, not CUDA:
python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/xpu
python -m pip install -e ".[vlm,dev,api]"
```

Confirm PyTorch sees Intel XPU:

```powershell
python -c "import torch; print('torch', torch.__version__); print('xpu', torch.xpu.is_available()); print('device', torch.xpu.get_device_name(0) if torch.xpu.is_available() else 'none')"
```

Git Bash equivalent:

```bash
PYTHONPATH="$PWD" python -c "import torch; print('torch', torch.__version__); print('xpu', torch.xpu.is_available()); print('device', torch.xpu.get_device_name(0) if torch.xpu.is_available() else 'none')"
```

## 3. Download and cache the model manually

Weights are never downloaded by OCR-only runs or by ordinary API startup.
The cache directory is disk-backed and gitignored (`models/`).

Git Bash:

```bash
export HF_HOME="$PWD/models/hf"
hf download Qwen/Qwen3-VL-2B-Instruct --revision 89644892e4d85e24eaac8bacfd4f463576704203
# Older alias, also valid: huggingface-cli download Qwen/Qwen3-VL-2B-Instruct --revision ...
```

PowerShell:

```powershell
$env:HF_HOME = "$PWD\models\hf"
hf download Qwen/Qwen3-VL-2B-Instruct --revision 89644892e4d85e24eaac8bacfd4f463576704203
```

The existing SmolVLM cache (`models/hf/hub/models--HuggingFaceTB--SmolVLM-500M-Instruct`)
must stay untouched. The Qwen download adds a separate cache directory.

Confirm the cache without loading the model:

```bash
ls "$HF_HOME/hub"
ls "$HF_HOME/hub/models--Qwen--Qwen3-VL-2B-Instruct/snapshots/89644892e4d85e24eaac8bacfd4f463576704203"
```

Expected: the snapshot folder contains `config.json`, `preprocessor_config.json`,
`tokenizer.json` and the safetensors weight files. The evaluator and smoke
tool use `local_files_only=True` unless `--vlm-allow-download` /
`--allow-download` is passed explicitly. Without the flag they fail clearly
when the cache is missing.

## 4. Prepare the 24-document development root

The CORD adapter scans every annotation under its root. To keep development
runs from loading validation annotations, build a dev-only root first:

```bash
export PYTHONPATH="$PWD"
python scripts/prepare_cord_split.py --split dev
```

This copies only the 24 dev documents listed in
`reports/sprint5_cord/cord_split_manifest.json` into
`data/raw/cord-dev-only` (48 files: 24 JSON, 24 PNG). The root is gitignored.
`--overwrite` replaces an existing dev-only root.

## 5. XPU smoke test (one synthetic document)

Start with the smallest real check. Use `--preset qwen3_vl` and strict
`--device xpu`; if XPU is unavailable or fails, the error is explicit.

```bash
HF_HOME="$PWD/models/hf" PYTHONPATH="$PWD" python scripts/smoke_vlm.py \
  --preset qwen3_vl \
  --device xpu \
  --image examples/sample_run/sample_receipt.pdf \
  --out artifacts/vlm_smoke/qwen3_vl_smoke.json
```

The JSON artifact records the actual resolved device, revision, generation
time, raw output, parsed fields and peak memory. A successful run proves that
weights load and one generation completes. It does not measure accuracy.

## 6. One-document inference test (CORD dev image)

```bash
HF_HOME="$PWD/models/hf" PYTHONPATH="$PWD" python scripts/evaluate_cord.py \
  --root data/raw/cord-dev-only --split dev --backend qwen3_vl --limit 1 \
  --vlm-device xpu \
  --out-dir reports/sprint7/runs/dev_qwen3_vl_1doc
```

Use a new `--out-dir` each time (or pass `--overwrite`). The run writes
`run_config.json`, `summary.json`, `metrics.json`, `environment.json`,
`predictions.jsonl` and `report.md`.

## 7. Full 24-document development evaluation

Image-only Qwen3-VL:

```bash
HF_HOME="$PWD/models/hf" PYTHONPATH="$PWD" python scripts/evaluate_cord.py \
  --root data/raw/cord-dev-only --split dev --backend qwen3_vl \
  --vlm-device xpu \
  --out-dir reports/sprint7/runs/dev_qwen3_vl
```

OCR + Qwen3-VL evidence-aware fusion (runtime-selected OCR plus VLM; the
deterministic extractor supplies OCR candidates):

```bash
HF_HOME="$PWD/models/hf" PYTHONPATH="$PWD" python scripts/evaluate_cord.py \
  --root data/raw/cord-dev-only --split dev --backend ocr_qwen3_vl \
  --lang eng+ind --ocr-tessdata-dir data/tessdata \
  --vlm-device xpu \
  --out-dir reports/sprint7/runs/dev_ocr_qwen3_vl
```

Existing SmolVLM-500M paths remain available:

```bash
HF_HOME="$PWD/models/hf" PYTHONPATH="$PWD" python scripts/evaluate_cord.py \
  --root data/raw/cord-dev-only --split dev --backend smolvlm \
  --vlm-device xpu \
  --out-dir reports/sprint7/runs/dev_smolvlm

HF_HOME="$PWD/models/hf" PYTHONPATH="$PWD" python scripts/evaluate_cord.py \
  --root data/raw/cord-dev-only --split dev --backend ocr_smolvlm \
  --lang eng+ind --ocr-tessdata-dir data/tessdata \
  --vlm-device xpu \
  --out-dir reports/sprint7/runs/dev_ocr_smolvlm
```

`--vlm-device auto` prefers XPU, then CUDA, then CPU, and records the actual
device. `--vlm-device xpu` is strict and fails clearly when XPU is missing.
Model runs write new artifacts beside earlier runs and never overwrite Sprint
5 or Sprint 6 result folders.

### Final held-out command (do not run until the implementation is frozen)

The frozen `eval` split is refused without `--confirm-held-out`, and the
sealed `test` split is always refused. Prepare an eval-only root and run the
frozen configuration once:

```bash
export PYTHONPATH="$PWD"
python scripts/prepare_cord_split.py --split eval --confirm-held-out
HF_HOME="$PWD/models/hf" python scripts/evaluate_cord.py \
  --root data/raw/cord-eval-only --split eval --confirm-held-out \
  --backend ocr_qwen3_vl \
  --lang eng+ind --ocr-tessdata-dir data/tessdata \
  --vlm-device xpu \
  --out-dir reports/sprint7/runs/final_heldout_ocr_qwen3_vl
```

Do not tune prompts, preprocessing or routing after this run starts. The
30-document held-out set was not prepared or executed during Sprint 7.

## 8. OCR-only evaluation (no model, no network)

These commands run on CPU with Tesseract only. They never load or download a
model, even if `models/` is empty:

```bash
export PYTHONPATH="$PWD"
# All three fast backends: original OCR, runtime-selected preprocessing, deterministic
python scripts/evaluate_cord.py \
  --root data/raw/cord-dev-only --split dev --backend all \
  --lang eng+ind --ocr-tessdata-dir data/tessdata \
  --out-dir reports/sprint7/runs/dev_all_fast

# Or one backend at a time:
python scripts/evaluate_cord.py \
  --root data/raw/cord-dev-only --split dev --backend ocr \
  --out-dir reports/sprint7/runs/dev_ocr_repeat
```

`--backend all` means the three fast CPU backends. Model backends are included
only with `--include-models`, and even then weights download only with
`--vlm-allow-download`.

The committed dev results were produced with the following exact commands
from clean commit `bc55604`. Those three output folders already exist in the
repository; to rerun them, use a new `--out-dir` (for example
`reports/sprint7/repro/dev_ocr`) or copy the artifacts aside first:

```bash
python scripts/evaluate_cord.py --root data/raw/cord-dev-only --split dev --backend ocr --out-dir reports/sprint7/runs/dev_ocr
python scripts/evaluate_cord.py --root data/raw/cord-dev-only --split dev --backend ocr_preprocess --lang eng+ind --ocr-tessdata-dir data/tessdata --out-dir reports/sprint7/runs/dev_ocr_preprocess
python scripts/evaluate_cord.py --root data/raw/cord-dev-only --split dev --backend deterministic --lang eng+ind --ocr-tessdata-dir data/tessdata --out-dir reports/sprint7/runs/dev_deterministic
```

## 9. Saving outputs and logs

Every evaluation writes these files in its `--out-dir`:

- `run_config.json` — commit, dataset, split, model ID/revision, prompt
  version/hash, OCR configuration, policy, arguments, versions.
- `summary.json` — full summary including split IDs and environment.
- `metrics.json` — extraction, evidence, selective-automation and performance
  metrics with explicit denominators.
- `environment.json` — runtime, OCR/model info, device, git state.
- `predictions.jsonl` — one record per document.
- `report.md` — readable report with `n/a` for undefined metrics.

Save console logs separately, for example:

```bash
HF_HOME="$PWD/models/hf" PYTHONPATH="$PWD" python scripts/evaluate_cord.py \
  --root data/raw/cord-dev-only --split dev --backend qwen3_vl \
  --vlm-device xpu \
  --out-dir reports/sprint7/runs/dev_qwen3_vl \
  > reports/sprint7/logs/dev_qwen3_vl.log 2>&1
```

The evaluator never overwrites a non-empty out-dir unless `--overwrite` is
given. Keep `reports/sprint5_cord/`, `reports/sprint6/` and
`reports/sprint6_ocr/` unchanged.

## 10. OOM diagnosis and CPU fallback

Common evidence of a memory problem:

- `RuntimeError` from the VLM loader with `out-of-memory` and the model ID,
  device and phase (model load, device placement or generation).
- The process exits during load when `--vlm-device xpu` is used on a full
  shared GPU budget, or generation fails after some tokens.

Try, in order:

1. Close other GPU-heavy apps and confirm free memory.
2. Use BF16 on XPU: `--vlm-dtype bfloat16` (preset default).
3. Lower the image size: `--vlm-max-image-edge 1024` (or `768`).
4. Lower generation length: `--vlm-max-new-tokens 128`.
5. Use CPU fallback with an explicit flag and CPU-safe dtype:

```bash
HF_HOME="$PWD/models/hf" PYTHONPATH="$PWD" python scripts/evaluate_cord.py \
  --root data/raw/cord-dev-only --split dev --backend qwen3_vl --limit 1 \
  --vlm-device xpu --vlm-cpu-fallback --vlm-dtype float32 \
  --out-dir reports/sprint7/runs/dev_qwen3_vl_cpu_fallback
```

Or run on CPU directly (slower):

```bash
HF_HOME="$PWD/models/hf" PYTHONPATH="$PWD" python scripts/evaluate_cord.py \
  --root data/raw/cord-dev-only --split dev --backend qwen3_vl --limit 1 \
  --vlm-device cpu --vlm-dtype float32 \
  --out-dir reports/sprint7/runs/dev_qwen3_vl_cpu
```

The run record shows the device that was actually used, the loaded model
revision, model load time and peak memory. If Qwen does not fit or does not
work through the installed XPU stack, do not force it. Keep the existing
SmolVLM backend and use `--backend smolvlm` / `--backend ocr_smolvlm` as the
working fallback. The Qwen code path is a clean optional backend; no XPU
compatibility is claimed without a real run.

## 11. API service configuration

The API service reads environment variables (see `configs/sprint7.env.example`
and `docs/service.md`). To use the new backends in the service:

```bash
export DOCKET_EXTRACTOR=deterministic
# or:
export DOCKET_EXTRACTOR=ocr_vlm_fusion
export DOCKET_VLM_PRESET=qwen3_vl
export DOCKET_VLM_DEVICE=xpu
export DOCKET_VLM_CPU_FALLBACK=1        # optional
export DOCKET_VLM_ALLOW_DOWNLOAD=0      # cached weights only
```

Changing `DOCKET_VLM_PRESET` to `smolvlm` (or omitting it and setting
`DOCKET_VLM_MODEL_ID`) selects the existing model without source edits. Model
selection stays lazy: importing or starting the API does not download or load
weights until the first document is processed.

## 12. What was actually executed

| Activity | Status |
|---|---|
| Unit tests for OCR candidates, deterministic extractor, Qwen config/parsing, fusion, evaluator, API wiring | Executed, passing (no weights downloaded) |
| Real OCR dev evaluation (`ocr`, `ocr_preprocess`, `deterministic`) on 24 dev docs | Executed on CPU with Tesseract 5.4.0 |
| Qwen3-VL-2B metadata/config integration check (`Qwen3VLForConditionalGeneration` present in Transformers 5.15.0) | Executed without weights |
| Qwen3-VL-2B pretrained inference on XPU or CPU | **Not executed** |
| Final held-out evaluation | **Not executed**; command prepared |
| Sealed CORD test split or SROIE test split | **Not accessed** |

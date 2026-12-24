# Reproducing the Sprint 8 CORD calibration experiment

This guide covers the frozen experiment reported in
[`reports/sprint8/calibration_experiment.md`](../reports/sprint8/calibration_experiment.md).
It is intentionally separate from the short quickstart in the README: the full
run needs locally prepared CORD v2 data, a VLM build and several extraction
passes.

The experiment is already complete and frozen. Do not tune models, features or
thresholds against `validation_remaining` or `eval`, and never access the
official CORD test split. The scripts refuse `test` and protect `eval` with
write-once guards.

## 1. Environment and local data

```bash
python -m venv .venv
source .venv/bin/activate                 # Windows: .venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -e ".[api,ui,dev,exp]"
# VLM backends:
# install a PyTorch build for your device (CPU / CUDA / Intel XPU), then:
pip install -e ".[vlm]"
```

Tesseract must be on `PATH` (`tesseract --version`). For the VLM runs used in
the report, Qwen3-VL-2B weights were cached locally with:

```bash
export HF_HOME="$PWD/models/hf"
export HF_HUB_OFFLINE=1
```

Prepare CORD v2 locally under `data/raw/cord-v2-local` as described in
[`docs/datasets.md`](datasets.md). Raw data, model weights and generated
outputs are gitignored and are not in this repository. The frozen source
manifest is `reports/sprint5_cord/cord_split_manifest.json` (sha256
`6aab2d5f20e9e992eb67a49330a507b1326aaae89c36df23424549f14aabd2a3`);
it is never modified. The experiment used the already downloaded,
provenance-verified CORD v2 local data (200 official-train + 100
official-validation documents). The official CORD test split was never
downloaded, accessed or evaluated.

## 2. Split manifest

The versioned train/calibration split manifest is committed at
`reports/sprint8/cord_train_calibration_split_manifest.json` (seed 20261223,
70/30 document split of `train_remaining`: 123 train / 53 calibration
documents). The script refuses to overwrite an existing file, so regenerate to
a fresh path under gitignored `data/sprint8/repro/` and compare hashes:

```bash
python scripts/make_cord_train_calibration_split.py \
  --source-manifest reports/sprint5_cord/cord_split_manifest.json \
  --out data/sprint8/repro/cord_train_calibration_split_manifest.json \
  --seed 20261223
```

`dev` (24 documents) was used only for debugging and schema checks, never for
fitting, temperature scaling or threshold selection.

## 3. Extraction runs

All commands run from the repository root. `evaluate_cord.py` defaults to
`--root data/raw/cord-v2-local` and `--split-manifest
reports/sprint5_cord/cord_split_manifest.json`. It refuses `test`; `eval`
requires `--confirm-held-out` and must run only after the freeze. Existing
non-empty output directories are not overwritten unless `--overwrite` is passed.

Fast CPU backends:

```bash
for split in train_remaining validation_remaining; do
  for b in ocr deterministic ocr_preprocess; do
    python scripts/evaluate_cord.py --split "$split" --backend "$b" \
      --out-dir "data/sprint8/runs/${split}_${b}"
  done
done
```

VLM backends (`qwen3_vl` image-only and `ocr_qwen3_vl` OCR-assisted fusion)
with the settings recorded in the report:

```bash
export HF_HOME="$PWD/models/hf"
export HF_HUB_OFFLINE=1
for split in train_remaining validation_remaining; do
  for b in qwen3_vl ocr_qwen3_vl; do
    python scripts/evaluate_cord.py --split "$split" --backend "$b" \
      --vlm-device xpu --vlm-dtype bfloat16 \
      --vlm-max-image-edge 768 --vlm-max-new-tokens 512 \
      --out-dir "data/sprint8/runs/${split}_${b}"
  done
done
```

The VLM flags describe the hardware/session used for the frozen results. On a
CPU-only machine, replace `--vlm-device xpu` (the run will be much slower), or
skip the VLM backends and expect different sample sizes and metrics. The
report's validation run took 67-1633 s per backend for 70 documents on this
machine; eval took 29-585 s per backend for 30 documents.

`eval` (30 documents) is run once, after the freeze and validation record
exist:

```bash
for b in ocr deterministic ocr_preprocess; do
  python scripts/evaluate_cord.py --split eval --confirm-held-out --backend "$b" \
    --out-dir "data/sprint8/runs/eval_${b}"
done
for b in qwen3_vl ocr_qwen3_vl; do
  python scripts/evaluate_cord.py --split eval --confirm-held-out --backend "$b" \
    --vlm-device xpu --vlm-dtype bfloat16 \
    --vlm-max-image-edge 768 --vlm-max-new-tokens 512 \
    --out-dir "data/sprint8/runs/eval_${b}"
done
```

Recorded extraction failures in the frozen run: 8 validation document-runs
(4 documents in each VLM backend) and 2 eval document-runs (1 document in each
VLM backend), all JSON truncation at the 512-token limit. Failed runs are kept
out of eligibility and route to review.

## 4. Datasets

The dataset builder reads `<runs-dir>/<source_split>_<backend>/` and writes all
12 field slots per document-run, including missing, invalid and excluded rows.

```bash
python scripts/build_cord_calibration_dataset.py \
  --source-split train_remaining \
  --backends ocr,ocr_preprocess,deterministic,qwen3_vl,ocr_qwen3_vl \
  --out data/sprint8/datasets/cord_train_remaining_rows.jsonl

python scripts/build_cord_calibration_dataset.py \
  --source-split validation_remaining \
  --backends ocr,ocr_preprocess,deterministic,qwen3_vl,ocr_qwen3_vl \
  --out data/sprint8/datasets/cord_validation_remaining_rows.jsonl

python scripts/build_cord_calibration_dataset.py \
  --source-split eval \
  --backends ocr,ocr_preprocess,deterministic,qwen3_vl,ocr_qwen3_vl \
  --out data/sprint8/datasets/cord_eval_rows.jsonl
```

Expected frozen counts: train_remaining dataset 10,560 rows / 1,259 eligible
rows / 176 documents (900 train-eligible, 359 calibration-eligible);
validation 4,200 rows / 509 eligible / 70 documents; eval 1,800 rows / 209
eligible / 30 documents. The frozen dataset hashes are recorded in
`reports/sprint8/frozen/config.json`,
`reports/sprint8/validation/validation_freeze.json` and
`reports/sprint8/eval/eval_once.json`.

## 5. Fit, freeze and evaluate

The committed `reports/sprint8/frozen/`, `reports/sprint8/validation/` and
`reports/sprint8/eval/` directories already contain the frozen results, and
the scripts refuse to overwrite non-empty frozen/evaluation outputs. For a
clean end-to-end rerun, write everything to a fresh gitignored root such as
`data/sprint8/repro/`:

```bash
REPRO=data/sprint8/repro

# Fit logistic regression, select L2 by document-grouped 5-fold CV on train,
# fit temperature and thresholds on calibration, write frozen artifacts.
python scripts/fit_cord_calibration_model.py \
  --dataset data/sprint8/datasets/cord_train_remaining_rows.jsonl \
  --out-dir "$REPRO/frozen"

# Optional audit export of train/calibration fit predictions.
python scripts/export_cord_fit_predictions.py \
  --frozen-dir "$REPRO/frozen" --out-dir "$REPRO/fit"

# Single validation after freeze (writes validation_freeze.json).
python scripts/evaluate_cord_calibration.py --partition validation \
  --frozen-dir "$REPRO/frozen" \
  --dataset data/sprint8/datasets/cord_validation_remaining_rows.jsonl \
  --out-dir "$REPRO/validation"

# Single eval after validation is frozen. Output directory must not exist.
python scripts/evaluate_cord_calibration.py --partition eval \
  --frozen-dir "$REPRO/frozen" \
  --dataset data/sprint8/datasets/cord_eval_rows.jsonl \
  --validation-freeze "$REPRO/validation/validation_freeze.json" \
  --confirm-eval-once \
  --out-dir "$REPRO/eval"
```

To regenerate the committed Markdown report from the committed artifacts (the
renderer reads fixed `reports/sprint8/` paths; it does not render from
`$REPRO`):

```bash
python scripts/render_cord_calibration_report.py
```

The frozen evaluation script verifies the config fingerprint, frozen code
revision (14 hashed source files), feature allowlist, dataset split/document
sets and SROIE baseline hash. It refuses eval without the validation freeze,
`--confirm-eval-once` and a non-existing output directory. Do not edit the
frozen config, model or those 14 code files after freezing if you want to
re-run the checks.

Frozen fingerprints in this repository: config
`240e23d86c618e93bd24d62ffc08ee8a1bb702306da204dbf9a686ccd8519674`,
code `7d5fd70bceed1bb5a812b2a2b3daacbc3b77e079702a8983a33377dc4477caf0`,
model sha256 `b293f1151616df1a027e7d0cdacf17caa3b903eb6be1b639b34d2014e723c7b1`.
The SROIE baseline `reports/reliability_crossfit_v1/model.json` is never
modified (sha256 `633fd20f8b3e0054bfda5c092a303b9dcffab5e6ea72cf92e307584f6784471d`).

## 6. What is committed and what is generated

Committed under `reports/sprint8/`: the split manifest, frozen model/config,
calibration metrics, fit metrics, validation/eval metrics, freeze/once records,
curated plots, `calibration_experiment.md` and `summary.md`. Raw per-row
predictions (`predictions.jsonl`), dataset rows (`data/sprint8/`) and extraction
runs remain local/gitignored; they can be regenerated with the commands above.

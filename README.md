# Docket

**Evidence-aware document extraction and field-level reliability estimation.**
Docket turns receipts and invoices into validated structured JSON. It estimates which extracted fields are reliable enough to automate, and it blocks approval when a value is not grounded in the source document.

![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white)
![Tests: 914 passed](https://img.shields.io/badge/tests-914%20passed-brightgreen)
![Lint: ruff](https://img.shields.io/badge/lint-ruff-46a758)
![API: FastAPI](https://img.shields.io/badge/API-FastAPI-009688?logo=fastapi&logoColor=white)
![OCR: Tesseract](https://img.shields.io/badge/OCR-Tesseract-334155)
![VLM: Qwen3-VL-2B](https://img.shields.io/badge/VLM-Qwen3--VL--2B-6d28d9)

Docket is a research-grade document intelligence system. It combines OCR, a vision-language model (Qwen3-VL-2B), deterministic extraction, an evidence-grounding gate and a learned field-reliability model. The central question is not "can a model extract text?" It is **"when can an extracted field be trusted enough to accept without a human?"**

The repository contains the full implementation, a frozen CORD v2 calibration experiment, the evaluation code, the FastAPI service and the Streamlit review UI. Results are reported with exact denominators and honest limitations: the reliability estimator improved ranking over several baselines, but the 5% accepted-error target was **not** met.

![Docket architecture](docs/assets/architecture.png)

**Navigate:** [Problem](#the-problem) · [Capabilities](#key-capabilities) · [Architecture](#architecture) · [Design](#technical-design) · [Method](#experimental-methodology) · [Results](#results) · [Visuals](#visual-results) · [Quickstart](#installation-and-quickstart) · [Reproducing](#reproducing-the-cord-experiment) · [Limitations](#limitations-and-future-work) · [Contributing](#contributing-and-license)

---

## The problem

Reading a receipt looks like a text problem. It is really a reliability problem.

- **OCR is noisy.** Low-resolution scans, unusual fonts, skewed pages and receipt layouts cause dropped digits, merged characters and wrong line boundaries.
- **Vision-language models can hallucinate.** A VLM can return well-formed JSON with a plausible supplier name, total or address that does not appear on the document. Valid JSON does not mean valid values.
- **Schema validation checks shape, not truth.** A string can be the right type and still be the wrong supplier, date or amount.
- **Business rules are necessary but incomplete.** Arithmetic checks can catch an inconsistent total, but they cannot prove that every field is grounded or correct.
- **Blanket automation is unsafe.** Accepting every field at high coverage looks good on paper and sends silent errors downstream. Reviewing every field erases the value of automation.

Docket's differentiator is that it treats **trust as a separate, evidence-backed decision**. Every produced value carries provenance and an evidence state. A model estimates field-level reliability. An independent routing gate then decides whether the value can be approved, or must go to human review. A high reliability score can never override missing or unsupported evidence.

---

## Key capabilities

| Capability | What is implemented |
|---|---|
| **Document ingestion** | PDF and image inputs (PNG, JPG, TIFF, BMP, WEBP); magic-byte checks, size/page limits, PDF page rendering with pypdfium2, content hashing; safe local handling. |
| **OCR** | Tesseract integration with bounding boxes, OCR confidences and reading-order normalisation. Runtime OCR preprocessing candidates (`original`, `autocontrast`, `threshold`, `upscale`) plus optional orientation/crop stages. |
| **VLM extraction** | `vlm_json` image-native backend: reads the page image directly with defensive parsing and lazy weight loading. Qwen3-VL-2B (`qwen3_vl`) is the study backend; SmolVLM-500M-Instruct is also supported. Values are not verified against OCR text (`evidence_found = null`). |
| **OCR-assisted VLM** | `vlm_ocr_assisted`: sends only relevant OCR lines plus the page image to the VLM, then verifies each returned value against the actual OCR text (`evidence_found = true / false`). |
| **OCR/VLM fusion** | `ocr_qwen3_vl` (fusion backend `ocr_vlm_fusion`): combines deterministic OCR candidates with Qwen3-VL candidates field by field and applies evidence-aware selection. A preprocessed candidate that original OCR cannot confirm goes to review. |
| **Structured contracts** | Typed field contracts with lifecycle statuses: `missing`, `unreadable`, `extracted`, `extracted_invalid`, `validated`, `needs_review`. Invalid fields keep rejected raw text and never get a typed value. |
| **Numeric and business validation** | Exact Decimal normalisation, arithmetic checks (subtotal, tax, service charge, discount, total), money/currency/date guards, warning and error issue codes. |
| **Evidence and provenance** | Per-field source text, locator, bounding box, OCR confidence, source type and tri-state evidence (`evidence_found = true / false / null`). `null` is never treated as grounded. |
| **Reliability estimation** | Frozen pooled logistic regression over 35 allowlisted serving features with temperature scaling. A pure-Python JSON dot product at serving time (no model server, no pickle). Predicts the probability that a produced value is correct; it is reported as a risk score, not a demonstrated calibrated probability. |
| **Evidence-aware routing** | `app.routing.policy.route()` with four outcomes (`AUTO_APPROVE`, `RETRY_WITH_STRONGER_MODEL`, `HUMAN_REVIEW`, `FAILED`), per-field thresholds, mandatory evidence grounding (`require_evidence=True`), validation gates and required-field checks. |
| **Human review** | FastAPI service with SQLite storage and a Streamlit review UI. Reviewers can accept or correct fields; corrections are type-parsed, and every action appends an immutable audit entry tied to the extraction run. |
| **Evaluation tooling** | Split-aware evaluation CLI, field-level reliability metrics (Brier, ECE10, AUROC, average precision, risk-coverage), selective-automation metrics, bootstrap confidence intervals and reproducible experiment scripts. |
| **API and CLI** | Batch extraction CLI, CORD evaluation runner, split/threshold/report scripts, FastAPI upload/job/extraction/review endpoints. |

Interactive review UI (Streamlit):

```bash
streamlit run ui/review_app.py
```

API endpoints: `GET /health`, `POST /documents`, `GET /jobs/{job_id}`, `GET /documents/{document_id}/extraction`, `GET /review/queue`, `POST /review/{document_id}/decisions`. See [`docs/service.md`](docs/service.md).

---

## Architecture

Docket separates **extraction**, **validation/evidence**, **reliability scoring**, **the independent evidence gate** and **routing**. Keeping these as separate stages is a deliberate safety choice: the learned model never decides whether evidence exists, and routing never accepts an ungrounded value because a score is high.

| Stage | Main code | Responsibility |
|---|---|---|
| Ingestion and OCR | `app/ingestion/`, `app/ingestion/ocr/` | Validate files, render pages, run Tesseract, build OCR documents with boxes and confidences. |
| Extraction backends | `app/extraction/` | `rule_based`, `deterministic`, `vlm_json` (image-only VLM; `qwen3_vl` / `smolvlm` presets), `vlm_ocr_assisted` (OCR-assisted VLM) and `ocr_vlm_fusion` (run as `ocr_qwen3_vl` in the CORD evaluation); all return the same field contract. |
| Contracts and validation | `app/common/contracts.py`, `app/validation/rules.py` | Field statuses, typed values, issue codes, arithmetic and business rules. |
| Evidence and serving metadata | `app/common/contracts.py`, `app/evaluation/serving_metadata.py` | Per-field evidence and the 35-feature serving contract used by the estimator. |
| Reliability estimator | `app/calibration/` | Frozen coefficients, feature allowlist, calibration metrics and cross-fitting utilities. |
| Routing policy | `app/routing/policy.py` | Four decisions, per-field thresholds, error gates and `require_evidence`. |
| Service and review | `app/api/`, `app/review/core.py`, `ui/review_app.py` | Upload → process → extract → review → audit trail. |
| Evaluation and reports | `app/evaluation/`, `scripts/evaluate_cord.py`, `scripts/evaluate_cord_calibration.py` | Ground-truth comparison, metrics, bootstrap intervals, automation metrics and plots. |

### Extraction flow

![Docket extraction flow](docs/assets/extraction-flow.png)

- OCR is the shared front end for OCR-first backends; the image-only VLM reads the page image directly.
- `rule_based` and `deterministic` ground values in OCR text.
- `qwen3_vl` (image-only VLM via `vlm_json`) processes the page image directly. Its values are not independently verified against OCR text, so evidence stays **unchecked** (`evidence_found = null`).
- `vlm_ocr_assisted` supplies the relevant OCR lines alongside the page image and checks each returned value against the OCR text (`evidence_found = true` / `false`).
- `ocr_qwen3_vl` uses OCR/VLM fusion: deterministic OCR candidates are combined with Qwen3-VL candidates and selected per field with evidence-aware rules. A preprocessed candidate that cannot be confirmed by the original OCR stays for review.

### Evidence-aware routing

![Docket evidence-aware routing](docs/assets/evidence-routing.png)

The three decisions are intentionally independent:

1. **The reliability estimator** predicts field reliability from serving features. It outputs a score.
2. **The independent evidence-grounding gate** requires `evidence_found is True`. Unsupported (`false`), unchecked (`null`), `needs_review` and `extracted_invalid` values block approval regardless of score.
3. **The routing policy** combines the score threshold, the evidence gate, validation gates and required fields to approve a field, auto-approve a document, or send it to human review.

Read more: [`docs/routing.md`](docs/routing.md), [`docs/evidence_grounding.md`](docs/evidence_grounding.md), [`docs/calibration_schema.md`](docs/calibration_schema.md).

---

## Technical design

**OCR-first, VLM-assisted.** OCR is cheap, local and gives explicit boxes and confidences. Docket runs OCR first for OCR-based backends and uses the VLM where visual or layout understanding helps. `vlm_ocr_assisted` sends relevant OCR lines with the page image and checks returned values against the OCR text; `ocr_qwen3_vl` fuses deterministic OCR candidates with Qwen3-VL candidates. Image-only `qwen3_vl` is supported, but its values are marked `evidence_found = null` (unchecked), so they are not automatically accepted under the evidence-gated policy.

**Evidence is tri-state, not a probability.** `evidence_found = true` means the value was found in the source text under the backend's check. `false` means a value was produced but not supported. `null` means the check was not done. Missing evidence is never silently converted into confidence.

**Model confidence is not a calibrated probability.** Raw OCR confidence was anti-informative on CORD in this experiment (AUROC 0.433 on calibration, 0.561 on validation). A score can rank errors well and still be poorly calibrated. Docket therefore reports Brier score, ECE10 and populated-bin counts, and checks a pre-registered calibration bar (`ECE10 < 0.05`) before calling a score a calibrated probability. The CORD estimator did **not** meet that bar (validated ECE10 0.088; eval 0.105).

**Validation is not reliability.** Validation checks arithmetic, types, ranges and business rules. Reliability estimates whether a produced value is correct from serving-time signals (status, OCR confidence, source, conflict flags, evidence state and field identity). A validated field can still be wrong; an unvalidated field can still be correct. The two targets are kept separate: `label_value_correct` (value correctness) and `label_automation_safe` (correctness plus extraction/validation eligibility). Evidence grounding is not part of the estimator target; it stays a routing gate.

**Field-level and document-level decisions are evaluated separately.** A field can be accepted even when its document goes to review, and a document is auto-approved only when every produced gating field is approved and no blocking issue exists. Accepted-field error rate and document auto-approval error rate therefore have different denominators; both are reported explicitly.

**No leakage by construction.** Feature construction accepts only the strict 35-feature allowlist. Labels, outcomes, ground truth, raw predicted values, evidence text, identifiers and review decisions are rejected as features. The training/calibration split is document-level; thresholds are selected on calibration cross-fitted scores only. Validation and eval are never used for fitting or threshold selection.

---

## Experimental methodology

The full study is documented in [`reports/sprint8/calibration_experiment.md`](reports/sprint8/calibration_experiment.md) and summarised in [`reports/sprint8/summary.md`](reports/sprint8/summary.md).

![CORD evaluation protocol](docs/assets/evaluation-protocol.png)

- **Dataset:** CORD v2 (receipt understanding), downloaded locally and provenance-verified. Source manifest: `reports/sprint5_cord/cord_split_manifest.json` (200 official-train + 100 official-validation documents). Raw data is not committed; the official CORD **test** split was never downloaded, accessed or evaluated.
- **Partitions:** `dev` (24 documents) was used only for debugging/schema checks and never for fitting or thresholds. `train_remaining` (176 documents) was split deterministically 70/30 into **train** (123 documents) and **calibration** (53 documents), seed `20261223`, document-level only. The new versioned manifest is `reports/sprint8/cord_train_calibration_split_manifest.json`. `validation_remaining` (70 documents) was evaluated once after freeze. `eval` (30 documents) was sealed until the validation decision was frozen, then evaluated exactly once with a write-once guard.
- **Five pooled extraction backends:** `ocr`, `ocr_preprocess`, `deterministic`, `qwen3_vl` and `ocr_qwen3_vl`. All rows are in one pooled model; no per-backend models were fit because sample sizes did not justify them.
- **Row grain:** one row per `(document_id, extraction_run_id, field)`, 12 fields per document-run, all rows retained with explicit eligibility and exclusion reasons. Eligible rows are produced values scored as `correct`, `incorrect` or `false_positive`; `extracted_invalid` rows are retained with `label_value_correct = null` and `label_automation_safe = 0`.
- **Model:** pooled logistic regression on 35 allowlisted serving features. L2 = 3.0 was selected by document-grouped 5-fold cross-validation inside train (out-of-fold log loss). Temperature T = 1.3 was fit on the full calibration split; honest calibration uses document-level 5-fold cross-fitted temperatures inside calibration. Operating thresholds were selected only on calibration cross-fitted scores with the rule: target accepted-field error ≤ 5%, at least 20 accepted fields, maximise accepted fields; when no threshold met the target the lowest-error fallback was frozen and flagged `target_met = false`.
- **Baselines compared on exactly the same eligible rows and documents:**
  1. `ocr_confidence` — raw OCR confidence (0.5 when absent).
  2. `status_validated` — 1 when field status is `validated`, else 0.
  3. `sroie_model` — existing SROIE reliability model (`reports/reliability_crossfit_v1/model.json`) applied without retraining on the shared feature definitions.
- **Selective automation:** every score source runs through the same routing policy with `require_evidence=True`, `required_fields=('total',)`, error-severity validation gates on and operating blocking warnings. Thresholds and code were frozen (config/code/model/split/source hashes) before validation; eval requires the validation freeze record, `--confirm-eval-once` and a non-existing output directory.
- **Uncertainty:** document-level percentile bootstrap with 2,000 resamples and fixed seed `20261212`. Resampling is by document, then all rows/document-runs of the sampled documents are included; paired bootstrap compares the estimator with each baseline on the same resampled documents.
- **Why official CORD test was not accessed:** CORD v2 is small and the study protocol reserved all comparison and tuning for `train_remaining`, `validation_remaining` and `eval`. The official test split remains sealed to preserve a clean, unused benchmark.

---

## Results

### Headline metrics

Frozen model and thresholds; eligible rows only (validation n = 509, eval n = 209). Source: `reports/sprint8/validation/metrics.json` and `reports/sprint8/eval/metrics.json`.

| Metric | Validation estimator | Eval estimator |
|---|---:|---:|
| AUROC | 0.825 | 0.733 |
| Average precision | 0.881 | 0.767 |
| Brier score | 0.154 | 0.220 |
| ECE10 | 0.088 | 0.105 |
| Accepted-field coverage | 16.9% | 12.9% |
| Accepted-field error | 11.6% | 33.3% |

### Baseline comparison (same eligible rows)

**Discrimination and calibration**

| Partition | Source | Brier | ECE10 | Populated bins | AUROC | Average precision |
|---|---|---:|---:|---:|---:|---:|
| Validation | **estimator** | **0.154** | **0.088** | 10 | **0.825** | **0.881** |
| Validation | ocr_confidence | 0.241 | 0.161 | 7 | 0.561 | 0.711 |
| Validation | status_validated | 0.448 | 0.448 | 2 | 0.616 | 0.773 |
| Validation | sroie_model | 0.494 | 0.470 | 9 | 0.519 | 0.676 |
| Eval | **estimator** | **0.220** | 0.105 | 10 | **0.733** | **0.767** |
| Eval | ocr_confidence | 0.257 | **0.091** | 6 | 0.562 | 0.611 |
| Eval | status_validated | 0.450 | 0.450 | 2 | 0.570 | 0.648 |
| Eval | sroie_model | 0.426 | 0.406 | 9 | 0.554 | 0.590 |

Calibration-partition cross-fitted reference (n = 359): estimator Brier 0.199, ECE10 0.083, AUROC 0.718, AP 0.755; ocr_confidence AUROC 0.433; status_validated AUROC 0.552; sroie_model AUROC 0.390.

**Selective automation at the frozen thresholds** (`require_evidence=True`, required `total`):

| Partition | Source | Threshold | Accepted labelled fields | Coverage | Accepted error (95% CI) | Auto-approved docs | Auto doc error |
|---|---|---:|---:|---:|---|---:|---:|
| Validation | **estimator** | 0.64 | 86 | 16.9% | 11.6% [2.6%, 24.6%] | 13/350 | 23.1% |
| Validation | ocr_confidence | 0.90 | 73 | 14.3% | 15.1% [3.8%, 34.1%] | 7/350 | 57.1% |
| Validation | status_validated | 0.00 | 158 | 31.0% | 32.3% [19.2%, 47.5%] | 48/350 | 45.8% |
| Validation | sroie_model | 0.61 | 46 | 9.0% | 23.9% [6.7%, 46.5%] | 1/350 | 0.0% |
| Eval | **estimator** | 0.64 | 27 | 12.9% | 33.3% [10.5%, 60.0%] | 8/150 | 62.5% |
| Eval | ocr_confidence | 0.90 | 28 | 13.4% | 28.6% [4.5%, 87.5%] | 2/150 | 100.0% |
| Eval | status_validated | 0.00 | 51 | 24.4% | 35.3% [16.3%, 63.0%] | 26/150 | 69.2% |
| Eval | sroie_model | 0.61 | 18 | 8.6% | 44.4% [8.3%, 100.0%] | 2/150 | 100.0% |

**What the result means**

- The CORD-trained estimator improves **ranking** over the three baselines on validation: all four paired metric confidence intervals exclude zero against all three baselines. On eval, paired intervals exclude zero against `status_validated` and `sroie_model`; against `ocr_confidence` only AUROC and average precision exclude zero (the Brier difference CI includes zero, and OCR confidence has a slightly lower ECE on eval: 0.091 vs 0.105).
- Good ranking did **not** translate into safe automation. The 5% accepted-field error target was not met on calibration (cross-fitted 28.6% at 21 accepted), validation (11.6% at 86 accepted) or eval (33.3% at 27 accepted). The frozen threshold is the pre-registered fallback, not a target-meeting safe operating point. No acceptable operating point at 5% was demonstrated.
- ECE10 is 0.088 on validation and 0.105 on eval, above the pre-registered 0.05 bar. The estimator is therefore a **learned risk score, not a demonstrated calibrated probability**.
- **Accepted labelled vs unlabelled approved fields:** the 86 (validation) and 27 (eval) accepted-field counts cover labelled, CORD-annotated eligible rows only. The same routing policy also approved **72 validation and 29 eval grounded fields without CORD labels** (mostly `supplier_name`, `supplier_address` and `currency`; validation also includes 4 `gt_unparseable` `discount_total` rows). These are a separate, non-eligible population with no correctness label. They are excluded from accepted-field error numerators and denominators and are tracked separately in `metrics.json` (`accepted_unscoreable_fields`).
- Validation estimator subgroups: AUROC 0.907 on evidence-grounded rows (195 rows), 0.752 on unchecked rows and 0.747 on unsupported rows; the evidence gate limits automation to the grounded subset. Full subgroup and field breakdowns are in the report.

Reproduce the numbers with `python scripts/render_cord_calibration_report.py`; details in [`reports/sprint8/calibration_experiment.md`](reports/sprint8/calibration_experiment.md).

---

## Visual results

### Reliability diagrams

![Validation reliability diagram](docs/assets/reliability-validation.png)

*Validation reliability diagram (ECE10 = 0.088, 10 populated bins). Points show the observed positive rate against the mean predicted score in each bin. The curve is closer to the diagonal than the baselines, but the gap is still visible; the report lists bin counts and gaps.*

![Eval reliability diagram](docs/assets/reliability-eval.png)

*Eval reliability diagram (ECE10 = 0.105, 10 populated bins, 209 eligible rows). Eval is harder and bin counts are small; the reliability curve is noisier and the calibration bar is not met.*

### Risk-coverage curves

![Validation risk-coverage](docs/assets/risk-coverage-validation.png)

*Validation risk-coverage (rows sorted by score). The estimator (blue) keeps the highest accuracy among accepted rows over most of the coverage range, ending at overall eligible accuracy 0.648 (330/509).*

![Eval risk-coverage](docs/assets/risk-coverage-eval.png)

*Eval risk-coverage. The estimator remains above the baselines over most coverage, ending at overall eligible accuracy 0.541 (113/209). High score ranking does not remove the need for the evidence gate and human review.*

Editable diagram sources are in [`docs/diagrams/`](docs/diagrams/README.md); the four experiment plots above are copied unchanged from the frozen outputs under `reports/sprint8/`.

---

## Installation and quickstart

### Requirements

- **Python 3.11+**
- **Tesseract OCR** system binary (`tesseract --version` must work for OCR runs; OCR-dependent tests skip cleanly when it is absent).
- Optional extras from `pyproject.toml`: `api` (FastAPI/uvicorn), `ui` (Streamlit), `exp` (scikit-learn/matplotlib), `dev` (pytest/ruff/httpx/reportlab), `vlm` (torch/transformers/accelerate).
- A VLM backend also needs a compatible PyTorch build (CPU, CUDA or Intel XPU) and cached weights. No weights are downloaded automatically; `models/` is gitignored.

### Setup

```bash
# POSIX
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -e ".[api,ui,dev,exp]"
```

```powershell
# Windows PowerShell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -e ".[api,ui,dev,exp]"
```

Minimal core install (ingestion, OCR, extraction contracts): `pip install -e .`
For VLM backends only, add the optional extra: `pip install -e ".[vlm]"` and install a PyTorch build for your device.

### Quick smoke test (synthetic receipt, no model weights)

```bash
python scripts/process_batch.py \
  --input examples/sample_run/sample_receipt.pdf \
  --out-dir artifacts/sample_run
```

The repository includes a synthetic example receipt and documented real outputs in [`examples/sample_run/`](examples/sample_run/README.md). No dataset is included in Git.

### Run the API and review UI

Copy the environment template and edit values, or export variables in your shell. A `.env` file is **not** loaded automatically; export variables first.

```bash
export DOCKET_DATA=artifacts/api
export DOCKET_KEEP_WORK=1
export DOCKET_EXTRACTOR=deterministic
export DOCKET_ROUTING_POLICY=configs/routing/sroie_rulebased_p95.json
export DOCKET_RELIABILITY_MODEL=reports/reliability_v1/model.json

uvicorn app.api.app:app --port 8000     # API
streamlit run ui/review_app.py          # review UI (same environment)
```

PowerShell example: `$env:DOCKET_EXTRACTOR="deterministic"`. Use `DOCKET_EXTRACTOR=ocr_vlm_fusion` (or `vlm_json` / `vlm_ocr_assisted`) with `DOCKET_VLM_PRESET=qwen3_vl` for VLM runs; see [`configs/sprint7.env.example`](configs/sprint7.env.example) and [`docs/service.md`](docs/service.md). Without `DOCKET_ROUTING_POLICY` / `DOCKET_RELIABILITY_MODEL`, the service falls back to the accept-if-validated baseline.

API endpoints: `GET /health`, `POST /documents`, `GET /jobs/{job_id}`, `GET /documents/{document_id}/extraction`, `GET /review/queue`, `POST /review/{document_id}/decisions`.

### Tests and lint

```bash
python -m pytest -q     # full test suite
ruff check .            # lint (line length 100)
git diff --check        # whitespace check
```

All fixtures are synthetic. Dataset and model downloads are not required to run the unit tests; API tests need the `api` extra.

### Reproducing the CORD experiment

The full experiment is heavier and needs locally prepared CORD v2 data plus cached VLM weights. Frozen results and exact commands are in [`reports/sprint8/calibration_experiment.md`](reports/sprint8/calibration_experiment.md) and [`docs/REPRODUCING.md`](docs/REPRODUCING.md). In brief:

1. Prepare CORD v2 locally (not committed) and use the frozen manifests.
2. Run five extraction backends on `train_remaining` (176 docs), then on `validation_remaining` (70 docs) and `eval` (30 docs, once, with `--confirm-held-out`).
3. Build datasets, fit/calibrate/freeze the estimator, evaluate validation once, then eval once with `--confirm-eval-once`.
4. Render the report with `python scripts/render_cord_calibration_report.py`.

The official CORD test split is refused and must not be accessed. VLM extraction is slow on CPU; the experiment used Qwen3-VL-2B with an Intel Arc XPU. Do not expect CPU timings to match the report.

---

## Project structure

```text
app/
  common/           contracts, normalisation, hashing
  ingestion/        document ingestion, PDF rendering, OCR, dataset adapters, splits
  extraction/       rule_based, deterministic, VLM backends, OCR/VLM fusion
  validation/       numeric and business-rule validation
  evaluation/       metrics, evidence metrics, serving metadata, runners
  calibration/      schema, features, estimator, cross-fit, metrics, experiment helpers
  routing/          routing policy, scoring, thresholds, selective automation
  review/           review semantics and audit trail
  api/              FastAPI app, routes, service layer, SQLite store
  pipeline.py       ingest -> OCR -> extract -> validate orchestrator
ui/                 Streamlit review app and pure UI helpers
scripts/            batch CLI, CORD evaluation, calibration pipeline, reports
configs/            split configs, routing policies, calibration contract, env example
docs/               engineering documentation, diagrams and curated visual assets
  assets/           architecture diagrams and frozen experiment plots
  diagrams/         editable Mermaid diagram sources
reports/            committed experiment results, reports, plots and metadata
  sprint8/          frozen CORD calibration experiment (frozen model/config, metrics, report)
examples/           synthetic receipt + real pipeline output
tests/              unit and integration tests (synthetic fixtures only)
data/               local raw datasets and generated rows (gitignored)
models/             local model weights and caches (gitignored)
```

Important docs:

- [`docs/calibration_schema.md`](docs/calibration_schema.md) — calibration row schema, feature allowlist and leakage contract.
- [`reports/sprint8/calibration_experiment.md`](reports/sprint8/calibration_experiment.md) — full CORD experiment report and [`summary.md`](reports/sprint8/summary.md).
- [`docs/REPRODUCING.md`](docs/REPRODUCING.md) — commands for the frozen CORD experiment.
- [`docs/evidence_grounding.md`](docs/evidence_grounding.md) — evidence model and OCR-assisted extraction.
- [`docs/routing.md`](docs/routing.md) — routing semantics, threshold selection and SROIE results.
- [`docs/numeric_validation.md`](docs/numeric_validation.md) — numeric and arithmetic rules.
- [`docs/ocr.md`](docs/ocr.md) — OCR, preprocessing candidates and quality signals.
- [`docs/evaluation.md`](docs/evaluation.md) — metric definitions and historical CORD/SROIE methodology.
- [`docs/reliability.md`](docs/reliability.md) — earlier SROIE reliability study; [`reports/reliability_crossfit_v1/`](reports/reliability_crossfit_v1/) is the frozen SROIE baseline used above.
- [`docs/service.md`](docs/service.md) — API, review UI, security and retention notes.
- [`docs/datasets.md`](docs/datasets.md), [`docs/models.md`](docs/models.md), [`docs/sprint7.md`](docs/sprint7.md), [`docs/ENGINEERING_AUDIT.md`](docs/ENGINEERING_AUDIT.md), [`docs/colab.md`](docs/colab.md) — dataset setup, model options, historical sprints and GPU notes.

---

## Limitations and future work

Docket is a research-grade system, not a production-ready product. The current evidence:

- **The 5% accepted-error target was not met.** Accepted-field error was 11.6% on validation and 33.3% on eval at the frozen threshold. No acceptable operating point at 5% was demonstrated.
- **Calibration is imperfect.** ECE10 was 0.088 (validation) and 0.105 (eval), above the 0.05 bar; temperature scaling was fitted on 359 calibration rows. Treat scores as risk scores, not calibrated probabilities.
- **Sample sizes are limited.** Validation has 70 documents (509 eligible rows); eval has 30 documents (209 eligible rows). Subgroup estimates are descriptive and confidence intervals are wide. Reporting floors are not statistical power.
- **Extraction quality is the bottleneck.** OCR confidence is anti-informative on CORD, and most accepted grounded fields came from rule-based/OCR backends. A routing score cannot create correct extracted values.
- **VLM JSON truncation caused failures.** Truncated JSON at the 512-token limit caused 8 validation document-runs and 2 eval document-runs to fail. Failed runs produce no fields, are kept out of eligibility and route to review, but they reduce effective VLM sample sizes.
- **Evidence grounding limits automation.** Evidence-grounded values were a small part of eligible rows; unlabelled approved fields (72 validation, 29 eval) have no correctness labels and are excluded from error denominators.
- **No production hardening.** The local FastAPI/SQLite/Streamlit demo has no authentication, no multi-tenant isolation and no formal deployment/retention policy. Results are tied to one OCR engine, one VLM and this hardware session.
- **Official CORD test and other datasets are not covered.** The official CORD test split remains sealed; SROIE/CORD results are separate and not directly comparable across datasets.

Next steps: improve grounded extraction accuracy first, collect more labelled examples on the evidence-grounded subset, fix VLM JSON truncation (stop reasons/retry/schema-constrained decoding), evaluate per-backend reliability only after sample floors are met, and revisit the operating rule with a cost-weighted review budget.

---

## Contributing and license

Contributions are welcome through normal issues and pull requests. This repository has no formal contribution policy, CLA or governance file yet; the practical workflow supported by the existing tooling is:

1. Keep changes focused and add or update tests in `tests/` for logic changes.
2. Run `python -m pytest -q` and `ruff check .`.
3. Do not commit raw datasets, model weights, credentials, private documents or generated prediction/log artefacts.
4. Do not tune models, thresholds or features against `validation_remaining` or `eval`, and never access the sealed official CORD test split.
5. Preserve frozen experiment artifacts unless the task explicitly changes the experiment protocol.

**License:** no standalone `LICENSE` file exists in this repository. `pyproject.toml` declares `license = { text = "MIT" }`. Add a `LICENSE` file before redistributing if you need explicit license terms. (This README reports the repository state; it does not replace legal advice.)

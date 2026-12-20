# Docket

Docket converts invoices and receipts into **validated structured JSON** and
estimates which extracted fields are reliable enough to accept automatically.
OCR and language models can produce syntactically valid but factually wrong
values; Docket estimates field-level correctness, then decides per
field/document whether to **auto-approve**, **retry with a stronger model**,
or **route to human review**.

Research question: *at a specified minimum precision, how much document
extraction can be automated, and what are the resulting quality, latency, and
cost trade-offs?* The system is built to answer this experimentally — no
accuracy target is assumed, and negative results are reported honestly.

> **Honesty policy.** No benchmark number, confidence score, or dataset claim
> appears anywhere in this repo unless it was produced by running the code
> here on real data (or is explicitly labeled as a synthetic fixture/example).

## Project status

| Milestone | Scope | Status |
|---|---|---|
| 0 | Repository reconnaissance | ✅ done (see `experiments/NOTES.md`) |
| 1 | Data contracts, dataset adapters (SROIE, CORD), normalization, reproducible splits | ✅ done |
| 2 | Baseline extraction pipeline: ingest → OCR → rule-based fields → business validation → batch CLI | ✅ done — real end-to-end example in `examples/sample_run/` |
| 3 | Evaluation harness (metrics, experiment format, CLI) + **first real benchmark on SROIE** | ✅ done — honest numbers in `docs/evaluation.md` |
| 4 | VLM extraction backend (`vlm_json`): schema prompts, defensive JSON parsing, deterministic decoding, lazy/gated weight loading | 🔶 pretrained **SmolVLM-500M-Instruct now runs on the Intel Arc XPU** (121.8 s/sample, 2.97 GB peak XPU, artifact in `reports/vlm_smoke_v1/`); 40 mocked tests; no same-split dataset numbers yet |
| 5 | Field-level reliability estimation | ✅ done — real trained estimator on SROIE runs; beats OCR-confidence baseline ~2× (Brier 0.170 vs 0.348); honestly labeled a **risk score** (ECE10 0.068); `docs/reliability.md` + `reports/reliability_v1/` |

| 6 | Routing engine: 4 outcomes, auditable reasons, calibration-selected thresholds, baseline comparison | ✅ done — real validation-split results in `docs/routing.md`: at a 95% precision bar the baseline automates only the date field (accepted-field precision 0.823 vs 0.48/0.47 baselines); the extractor is the bottleneck |
| 7 | Optional LoRA fine-tuning | ⏸ deferred — no GPU/1 GB RAM here (measured); plan of record in `docs/colab.md`; non-blocking by design |
| 8 | FastAPI service + SQLite jobs + Streamlit review UI with audit trail | ✅ done — live demo transcript in `reports/api_demo_v1/`; `docs/service.md` |
| 9 | Final benchmark on the **sealed test split** + release docs | ✅ done — `reports/benchmark_v1/REPORT.md` (test split opened once, recorded in run configs) |

**Final benchmark (sealed test split, 93 docs)** —
[`reports/benchmark_v1/REPORT.md`](reports/benchmark_v1/REPORT.md): baseline
doc exact match **3/93**; field accuracy 0.18–0.75; confidence routing lifts
accepted-field precision **0.49 → 0.925** at the frozen 95%-target policy,
while document-level auto-approval stays ~0 — routing recovers precision but
cannot create it; the extractor is the bottleneck (the VLM now runs locally but
has no same-split numbers yet; nothing fabricated). Architecture:
[`docs/architecture.svg`](docs/architecture.svg).

```mermaid
flowchart LR
  A[Image or PDF] --> B[Ingest and validate]
  B --> C{Extractor}
  C -->|rule_based| D[OCR]
  C -->|vlm_json| E[VLM JSON]
  C -->|vlm_ocr_assisted| K[OCR lines + image]
  K --> E2[VLM JSON + evidence grounding]
  D --> F[Business validation]
  E --> F
  E2 --> F
  F --> G[Field reliability score]
  G --> H[Routing policy]
  H --> I[Auto approve]
  H --> J[Human review]
```

> **Readiness statement.** Docket is a research-grade, locally-run system
> demonstrated on ONE dataset (SROIE receipts) with ONE executed backend.
> It is **not production-ready** and does not claim to be: no auth, no
> invoices, no CORD/invoice evaluation, no same-split VLM numbers yet,
> exact-match metrics on a noisy-GT dataset. What it *is*: an honest, reproducible
> answer to "how much can be automated at a given precision bar" for this
> baseline — with every number traceable to a committed artifact.

## Sprint 7 update: OCR-first pipeline + Qwen3-VL-2B pilot

Sprint 7 adds a stronger OCR-first path and a second VLM pilot. Full setup,
download, smoke, dev and held-out commands: [`docs/sprint7.md`](docs/sprint7.md).

- **OCR:** runtime-selected preprocessing candidates (`original`,
  `autocontrast`, `threshold`, `upscale`) chosen from OCR-only quality
  signals, plus optional `orientation` and `crop_receipt` stages, reading-order
  sorting, duplicate-line removal, source-coordinate mapping metadata, and
  preserved boxes/confidences. Signals never use ground truth; the quality
  score is a heuristic, not a correctness probability.
- **Deterministic extractor (`deterministic`):** context-aware extraction of
  subtotal, tax, total, explicit currency, merchant, receipt number, date and
  address, with cash/change exclusion, separator handling, ambiguity flags,
  alternative candidates and per-field OCR evidence/provenance. Existing
  `rule_based` and `candidate` behavior is unchanged.
- **Qwen3-VL-2B (`qwen3_vl` / `ocr_qwen3_vl`):** `Qwen/Qwen3-VL-2B-Instruct`,
  revision `89644892e4d85e24eaac8bacfd4f463576704203`, Apache-2.0, ~4.26 GB
  BF16. The backend is implemented with a versioned Docket-only JSON prompt,
  schema/truncation diagnostics, device selection, CPU fallback, OOM errors
  and explicit unload. **No weights were downloaded and no Qwen inference was
  run; Intel XPU compatibility is unverified.** SmolVLM-500M remains the
  working cached fallback.
- **Fusion (`ocr_vlm_fusion`):** OCR+VLM agreement with evidence is eligible
  for existing validation; disagreement, ambiguous OCR, and VLM-only values
  go to `needs_review`. Numeric validation and conservative evidence-gated
  routing are unchanged in spirit; a total-only receipt is not promoted.
- **Unified evaluator (`scripts/evaluate_cord.py`):** guarded dev/eval/test
  splits, opt-in model runs, explicit denominators, `n/a` for undefined
  metrics, and machine-readable artifacts. Real dev runs (24 dev docs only,
  clean commit) are in [`reports/sprint7/README.md`](reports/sprint7/README.md):
  exact docs 3/24 → 5/24 → 6/24 and total correct 3/24 → 6/24 → 7/24 for
  original OCR → runtime-selected preprocessing → deterministic extractor.
  Deterministic precision was lower (0.5263) and routing accepted 3 fields at
  precision 1.000; these are small-split development observations.

Quick OCR-only check (no model, no network):

```bash
export PYTHONPATH="$PWD"
python scripts/prepare_cord_split.py --split dev
python scripts/evaluate_cord.py --root data/raw/cord-dev-only --split dev \
    --backend all --lang eng+ind --ocr-tessdata-dir data/tessdata \
    --out-dir reports/sprint7/runs/dev_all_fast
```

## Implemented vs optional/experimental

**Implemented and executed with real results:** data contracts + status
lifecycle; normalization (exact Decimal, ambiguity-flagged dates/amounts/
currency); SROIE + CORD adapters; deterministic leakage-free splits;
ingestion (magic-byte validation, PDF render); tesseract OCR layer;
rule_based extraction; business validation (arithmetic identity incl.
fees/discounts); evaluation harness (denominators everywhere, failure
taxonomy); reliability estimator (trained, frozen, cross-split stable);
threshold selection + routing engine (4 outcomes, auditable); FastAPI +
SQLite service; review flow with immutable audit trail; Streamlit UI;
benchmark report on the sealed test split.

**Implemented and executed with real pretrained weights, but not yet a
benchmark:** `vlm_json` and `vlm_ocr_assisted` backends. SmolVLM-500M-Instruct
(Apache-2.0) runs on the laptop's Intel Arc XPU through Docket's backend,
parsing and validation. On the five synthetic dev receipts (exploratory,
invented documents): image-only gets **0/5 documents exact, field accuracy
0.862**, OCR-assisted gets **1/5 and 0.862** but flags all 9 unprinted candidate
values as `needs_review` and accepts 25 grounded fields at precision 1.000
under the evidence-gated routing policy; OCR baseline gets **3/5 and 1.000**.
Real-receipt accuracy is unknown; no same-split run exists. Evidence and exact
numbers: `reports/vlm_smoke_v1/`, `reports/sprint4_evidence_grounding/`,
`docs/evidence_grounding.md`, `docs/models.md`.

**Optional / experimental / deferred:** LoRA fine-tuning (M7 — plan of
record in `docs/colab.md`, blocked on GPU, non-blocking by design);
line-item extraction; CORD end-to-end run (adapter ready, data not
downloaded here); retry outcomes (no stronger backend runnable in-sandbox);
invoice document type.

## Repository layout (current)

```
docket/
  app/
    common/
      contracts.py        # Pydantic data contracts (ExtractedDocument, FieldValue, ...)
      normalization.py    # dates / money / currency / text — exact Decimal, no guessing
      hashing.py          # streaming sha256
    ingestion/
      documents.py        # input validation (magic bytes, size, pages) + PDF rendering
      ocr/                # OCR result models, engine ABC + registry, tesseract engine
      datasets/           # SROIE & CORD ground-truth adapters, adapter registry
      splits.py           # deterministic, dedup-aware, leakage-free split generator
    extraction/
      base.py             # ExtractionBackend interface + registry
      rule_based.py       # deterministic keyword/regex baseline extractor
      vlm/                # VLM JSON backend: prompts, defensive parser, HF runtime (lazy)
    validation/
      rules.py            # arithmetic consistency, warnings, status promotion
    evaluation/
      normalizers.py      # documented per-field comparison normalization
      metrics.py          # outcome taxonomy, P/R/EM with explicit denominators
      runner.py           # (GT, prediction) pairs -> JSONL + summary
    calibration/
      features.py         # prediction records -> reliability training rows
      estimator.py        # logistic model: sklearn to train, JSON+dot-product to run
      metrics.py          # Brier / ECE / reliability bins / coverage-risk
    routing/
      policy.py           # the 4 decisions, gates, per-field thresholds, reasons
      scoring.py          # serving + offline views (skew-proof by construction)
      thresholds.py       # calibration-split threshold selection
      evaluate.py         # coverage / field precision / doc error rate
    review/core.py        # accept/correct semantics + append-only audit entries
    api/                  # FastAPI routes, service layer, SQLite store
    pipeline.py           # ingest -> ocr -> extract -> validate orchestration
  scripts/
    make_splits.py        # dataset root -> split manifest JSON
    process_batch.py      # batch extraction CLI
    run_evaluation.py     # split-aware evaluation CLI (test split sealed)
    train_estimator.py    # fit/evaluate reliability model (leakage-guarded)
    select_thresholds.py  # routing thresholds from calibration split only
    evaluate_routing.py   # routing vs baselines on a held-out split
    make_sample_receipt.py# synthetic example receipt generator (reportlab)
    smoke_vlm.py          # VLM run + JSON evidence (pretrained or --tiny-random)
  configs/splits/         # example split configs (seed, proportions)
  examples/sample_run/    # SYNTHETIC receipt + REAL pipeline output (documented)
  tests/                  # unit + integration; fixtures are SYNTHETIC
  docs/datasets.md        # field mappings, conventions, dataset limitations
  docs/evaluation.md      # metric definitions, experiment format, first real results
  docs/models.md          # verified model licenses/revisions, setup, memory constraints
  docs/reliability.md     # M5 estimand, features, real results, honest verdict
  docs/routing.md         # M6 policy semantics + real routing results
  docs/service.md         # API/UI setup, endpoints, security & retention policy
  docs/colab.md           # GPU runs: M4 VLM comparison + M7 LoRA plan
  docs/architecture.svg   # system diagram (as built)
  ui/review_app.py        # Streamlit review UI (thin shell over ui_helpers)
  reports/                # REAL artifacts: benchmark_v1/ (final report), reliability_v1/,
                          # routing_v1{,_p85}/, api_demo_v1/
  configs/routing/        # threshold-selected routing policies (from calibration)
  experiments/NOTES.md    # verified facts, decisions, test log
  experiments/runs/       # real evaluation artifacts (gitignored; reproducible)
```

## Installation

Requires **Python 3.11+**. Python deps are CPU-only; no model weights are
downloaded by anything in Milestones 1–2. The OCR engine is a *system*
binary, installed separately and only needed when you actually run OCR.

### Optional extras

Core installation stays light. Each extra is declared in `pyproject.toml` and
adds only packages that part of the project actually imports:

| Extra | Adds | Needed for |
|---|---|---|
| `.[api]` | fastapi, uvicorn, python-multipart | FastAPI service (`app.api`) |
| `.[ui]` | streamlit | review UI (`ui/review_app.py`) |
| `.[exp]` | scikit-learn, matplotlib | fitting the reliability model; optional plots |
| `.[vlm]` | torch, transformers, accelerate | VLM backend (installing it downloads no weights) |
| `.[dev]` | pytest, ruff, httpx, reportlab | tests, lint, synthetic fixtures |

Extras are additive: `pip install -e ".[dev,api,ui,exp]"` installs everything
the full test suite covers. Without an extra, only that part's tests skip
(API tests without fastapi, estimator tests without sklearn).

### Windows 11 (PowerShell)

```powershell
cd docket
py -3.11 -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -e ".[dev]"

# Tesseract OCR binary (needed for pipeline runs, NOT for the test suite):
winget install UB-Mannheim.TesseractOCR   # or download from
                                          # https://github.com/UB-Mannheim/tesseract/wiki
# ensure `tesseract --version` works (installer offers PATH option)

python -m pytest -q     # full suite, no network, runs without tesseract
ruff check .
```

### Linux / macOS

```bash
cd docket
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
sudo apt install tesseract-ocr    # Debian/Ubuntu; brew install tesseract on macOS
python -m pytest -q
```

### Google Colab (free tier)

```python
!apt-get -qq install tesseract-ocr
# Get the repo onto the notebook (pick one):
#   from google.colab import drive; drive.mount('/content/drive')   # repo in Drive, or
!git clone <your-fork-url> docket                                  # your fork
%cd docket
!pip install -e ".[dev]"
!python -m pytest -q
# Milestones 1-2 need no GPU. Colab GPUs become relevant at Milestone 4+ (VLM
# backends) and Milestone 7 (LoRA); model downloads there are explicit.
```

### Dependency rationale (each added for a concrete reason)

| Package | Why | Notes |
|---|---|---|
| `pydantic>=2.7,<3` | data contracts with enforced invariants | core |
| `pillow` | image validation/handling in ingestion | core |
| `pypdfium2` | PDF → page images | Apache/BSD licensed (PyMuPDF is AGPL); no system binaries (unlike pdf2image/poppler) |
| `pytesseract` | thin wrapper for the tesseract binary | pure python; binary is a documented system install; lazy-imported |
| `pytest`, `ruff` | tests + lint | dev extra |
| `httpx` | FastAPI `TestClient` used by the API tests | dev extra |
| `reportlab` | synthetic fixture/example receipt generation | dev extra only |
| `fastapi`, `uvicorn`, `python-multipart` | API routes, ASGI server, multipart upload parsing | api extra |
| `streamlit` | review UI | ui extra |
| `scikit-learn` | fitting the reliability model (serving uses JSON coefficients) | exp extra |
| `matplotlib` | coverage/risk plots in experiment scripts (optional at run time) | exp extra |

Core installs do not pull in torch or transformers. The explicit `vlm` extra
adds them for the image-native backend; installing it never downloads model
weights. Downloads stay opt-in (`--vlm-allow-download`) and `models/` is
gitignored.

## Usage

### Batch extraction CLI (Milestone 2)

```bash
# single file or a directory of receipts
python scripts/process_batch.py --input path/to/receipts/ --out-dir artifacts/run1 --dpi 300

# outputs:
#   artifacts/run1/results.jsonl                  per-file status/fields/timings (no doc text)
#   artifacts/run1/summary.json                   counts, engine info, config echo
#   artifacts/run1/documents/<id>.extraction.json validated ExtractedDocument + evidence
#   artifacts/run1/documents/<id>.ocr.json        normalized OCR (words, boxes, confidences)
#   artifacts/run1/documents/<id>.diagnostics.json candidates, per-stage timings
# exit codes: 0 all completed | 1 some failed (recorded) | 2 usage/environment error
```

Privacy: extraction outputs contain extracted values and field-level text
evidence — `artifacts/` is gitignored; never commit outputs derived from
private documents. Rendered PDF pages are temporary and deleted after
processing unless `--keep-work` (documented temp-file policy).

A complete real run on a synthetic receipt, with all outputs committed and
explained, lives in [`examples/sample_run/`](examples/sample_run/README.md).

### Evaluation (Milestone 3)

```bash
# 1) download SROIE mirror into gitignored data/raw (see docs/datasets.md), then:
python scripts/make_splits.py --config configs/splits/sroie_default.json \
    --root data/raw/sroie-mirror/data \
    --out experiments/splits/sroie_v1.manifest.json

# 2) evaluate on the VALIDATION split (the 'test' split requires
#    --allow-test-split and records that you used it):
python scripts/run_evaluation.py --dataset sroie \
    --root data/raw/sroie-mirror/data \
    --split-manifest experiments/splits/sroie_v1.manifest.json \
    --split validation --out-dir experiments/runs/my_run
# writes run_config.json + predictions.jsonl + summary.json (format and
# metric definitions: docs/evaluation.md)
```

### Python API

```python
from app.pipeline import PipelineConfig, process_document
from app.ingestion.ocr import get_ocr_engine

config = PipelineConfig(ocr_engine=get_ocr_engine("tesseract"))
result = process_document("receipt.pdf", "work/", config=config)
if result.status.value == "completed":
    doc = result.document
    print(doc.total.status, doc.total.value, doc.total.evidence.source_text)
else:
    print(result.failure_stage, result.failure_reason)  # failures stay failures
```

### Data contracts, adapters, splits (Milestone 1)

See the sections below and [`docs/datasets.md`](docs/datasets.md).

<details>
<summary>Milestone 1 usage examples</summary>

```python
from app.ingestion.datasets import get_adapter

adapter = get_adapter("sroie")            # or "cord"
records = adapter.load_all("data/raw/sroie-mirror/data")   # raw data stays OUTSIDE git
```

```bash
python scripts/make_splits.py \
  --config configs/splits/sroie_default.json \
  --root data/raw/sroie-mirror/data \
  --out experiments/splits/sroie_v1.manifest.json
```

Every field carries a lifecycle status — `MISSING`, `UNREADABLE`, `EXTRACTED`,
`EXTRACTED_INVALID`, `VALIDATED`, `NEEDS_REVIEW` — enforced by the schema
(e.g. an invalid field must keep its rejected raw text and cannot carry a
typed value). Unknown values are never replaced with plausible guesses.
Splits are deterministic for fixed (data, seed, proportions), deduplicate
byte-identical documents with an audit trail, and never leak documents across
splits. **The test split is final** — no estimator training, threshold tuning,
or model selection may touch it.

</details>

## Testing

```bash
pip install -e ".[dev,exp]"   # httpx + sklearn: nothing skips for lack of Python deps
python -m pytest -q           # full suite; fastapi/tesseract tests skip when absent
python -m pytest tests/unit -q
ruff check .                  # lint (line-length 100)
```

The API tests also need `.[api]`; the review UI is browser-side and is not
driven by the suite (its helpers are unit-tested).

- All fixtures are **synthetic** (see `tests/fixtures/datasets/README.md`).
- OCR-binary-dependent tests self-skip when tesseract is unavailable; the
  logic is covered deterministically with a stub engine and mocked
  pytesseract calls (they live in `tests/`, never in `app/`).
- Real-engine tests assert *structure* only — OCR output varies across
  engine versions/platforms, so exact-value assertions belong to the
  deterministic stub tests. This keeps the suite honest and non-flaky.

## Data & privacy rules

- Raw datasets, uploads, run artifacts, weights and caches are gitignored.
  Dataset download pointers and licenses: `docs/datasets.md` (SROIE research
  use; CORD v2 CC BY 4.0; FUNSD non-commercial).
- Documents are untrusted input: magic-byte type checks, size/page limits, no
  execution of document content, OCR text treated as data (prompt-injection
  hardening becomes critical again at Milestone 4).
- `results.jsonl`/`summary.json` never contain document text; full text lives
  only in per-document artifacts under your (gitignored) out-dir.

### VLM backend (Milestone 4)

```bash
# Intel Arc (XPU) build of torch; use the /whl/cpu index on machines without Arc.
pip install torch --index-url https://download.pytorch.org/whl/xpu
pip install -e ".[vlm]"                                              # explicit optional extra
python scripts/smoke_vlm.py --tiny-random --allow-download           # mechanics check, no weights
# Real model (weights download is explicit; HF_HOME should be disk-backed):
export HF_HOME=$PWD/models/hf
python scripts/smoke_vlm.py --device auto --allow-download \
    --image examples/sample_run/sample_receipt.pdf --capture-logprobs
```

`--device` accepts `cpu`, `xpu`, `cuda` and `auto` (auto prefers XPU, then
CUDA, then CPU, and records what it used). The smoke script writes a JSON
artifact with the raw output, parsed fields, latency and peak memory.

Model licenses were verified from primary sources: SmolVLM-500M and
SmolVLM2-2.2B are Apache-2.0; **Qwen2.5-VL-3B-Instruct is under the
non-commercial Qwen RESEARCH license** (fine for this project's
research/evaluation scope; never bundle it commercially). SmolVLM-500M was
measured on the Intel Arc 130V: 2.97 GB peak XPU memory, 121.8 s for one
111-token sample in fp32. Qwen2.5-VL-3B needs about 7.5 GB in bf16 and was not
run locally. Full comparison, setup and measured evidence:
[`docs/models.md`](docs/models.md), [`reports/vlm_smoke_v1/`](reports/vlm_smoke_v1/).

### API + review UI (Milestone 8)

```bash
pip install -e ".[api,ui]"
export DOCKET_DATA=artifacts/api \
       DOCKET_ROUTING_POLICY=configs/routing/sroie_rulebased_p95.json \
       DOCKET_RELIABILITY_MODEL=reports/reliability_v1/model.json \
       DOCKET_KEEP_WORK=1
uvicorn app.api.app:app --port 8000     # API (docs at /docs)
streamlit run ui/review_app.py          # review UI on the same SQLite
```

Full lifecycle demo transcript (upload → job → extraction → routing with
real risk scores → review queue → correction with audit trail → rejections):
`reports/api_demo_v1/`. Security/retention policy: `docs/service.md`.

## Roadmap (next)

Milestone 9 is reported in `reports/benchmark_v1/REPORT.md`; the test split
was opened once for it and stays sealed. Open work, in order of value:

1. **Pretrained VLM comparison on a real split** — the backend now runs
   SmolVLM-500M on the Intel Arc XPU, but only synthetic samples have been
   evaluated. Run it on the SROIE validation split (commands in
   `docs/models.md`) before any comparison claim; the benchmark row stays
   *pending*.
2. **CORD end-to-end evaluation** — the adapter and tests exist; the data is
   not downloaded in this checkout.
3. **Line-item extraction and an invoice document type** — both out of the
   current baseline.
4. **LoRA fine-tuning (Milestone 7)** — deferred, plan of record in
   `docs/colab.md`, blocked on GPU.

Routing and reliability are frozen inputs for all of these; no threshold or
model selection may touch the test split again.

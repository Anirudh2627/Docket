# Docket engineering audit (Phase 0)

Date: 2026-12-12
Commit audited: `fafc766` ("Docket commit"), branch `freebuff/9036f648798591874af4b0f8`
Auditor environment: Linux cloud VM, Python 3.12.3, 2 vCPU, 4 GB RAM, 8 GB
workspace, no `tesseract` binary, no `torch`, no `scikit-learn`, no dataset
downloads. Python deps installed from `pyproject.toml` only
(`pydantic`, `pillow`, `pypdfium2`, `pytesseract`, `pytest`, `ruff`,
`reportlab`).

This document is deliberately critical. Its job is to separate four different
states that the existing documentation often blends together:

1. **Implemented** — code exists in the committed tree.
2. **Unit-tested** — a test exercises the code.
3. **Experimentally validated** — a real run on real data produced a
   committed, traceable artifact.
4. **Reproducible** — another person can re-run that experiment from the
   repository and the documented data sources.

A class, an interface, or a mock proves (1) and sometimes (2). It never proves
(3). A valid JSON file is not evidence of a correct extraction.

---

## 0. Method

What was inspected:

- All 74 Python files under `app/`, `scripts/`, `tests/`, `ui/`.
- `README.md`, `pyproject.toml`, `.gitignore`, every file in `docs/`,
  `experiments/NOTES.md`, every file in `reports/`, `examples/sample_run/`,
  and all committed configs.
- Git status, branch, full commit list (`git log`), tracked file list
  (`git ls-files`), and the `.gitignore` rules.
- Artifact contents: `model.json`, `metrics.json`, `routing_summary.json`,
  `decisions.jsonl`, reliability metrics.

What was executed:

```text
python3 -m pytest -q                      -> 3 collection errors, interrupted
python3 -m pytest -q --ignore=<3 broken modules>
                                          -> 1 failed, 359 passed, 9 skipped, 5 errors
python3 -m pytest --collect-only -q ...   -> 373 tests collected (broken modules excluded)
python3 -m ruff check .                   -> 5 errors (import ordering)
```

Additional probes:

- `process_document(..., extractor_name="nope")` **raises** `ValueError`
  instead of returning `FAILED` (see BUG-03).
- p95 index check: the implementation uses
  `round(0.95 * (n - 1))`; nearest-rank p95 for n=93 is one position higher
  (see BUG-04).

What could not be checked here:

- Anything requiring SROIE or CORD data (not present, not downloaded).
- Real OCR runs (no tesseract binary).
- The pretrained VLM path (no torch; hardware insufficient).
- The API/UI live path (optional extras `fastapi`, `streamlit` not installed).
- Whether the missing files exist on the author's private machine. The audit
  judges the repository as committed.

---

## 1. Repository integrity: the blocking finding

**The committed tree is not a complete copy of the code the documentation
describes.** Two entire directories are referenced by code, docs, and tests,
but are not tracked in git:

| Referenced path | Referenced by | Present in `git ls-files`? |
|---|---|---|
| `app/ingestion/datasets/` (`__init__.py`, `base.py`, `sroie.py`, `cord.py`) | `scripts/make_splits.py`, `scripts/run_evaluation.py`, 3 test modules, README, docs/datasets.md | **No** |
| `tests/fixtures/datasets/` (fixture roots + README) | `tests/conftest.py` (`FIXTURE_ROOT`), integration tests | **No** |

Consequences, measured:

- `python -m pytest -q` stops at collection:
  `ModuleNotFoundError: No module named 'app.ingestion.datasets'` in
  `tests/unit/test_sroie_adapter.py`, `tests/unit/test_cord_adapter.py`,
  `tests/integration/test_run_evaluation_cli.py`.
- `tests/integration/test_make_splits_script.py` has 5 errors and 1 failure
  because the CLI it launches crashes on the same import.
- `python scripts/make_splits.py` and `python scripts/run_evaluation.py`
  cannot start. Therefore **every SROIE number in the repository is currently
  unreproducible from the repository**, even with the dataset downloaded.
- The claimed "441 tests" cannot be verified. The collected count for the
  remaining modules is 373; the three broken modules would add roughly 30–40
  more, which is still short of 441.

**Root cause (found during implementation, 2026-12-12):** `.gitignore` line 20
was `datasets/` with no leading slash. Git treats such a pattern as matching a
directory named `datasets` at *any* depth, so both `app/ingestion/datasets/`
and `tests/fixtures/datasets/` were silently ignored. The files were never
committed. The fix anchors the raw-data rule (`/datasets/`, `/data/`); the
adapter package and fixtures were then added explicitly.

**Verdict:** release blocker. Until this is fixed, Docket is a collection of
well-written modules plus unverifiable historical numbers, not a reproducible
research system.

---

## 2. What is genuinely implemented

The code that *is* present is mostly careful and internally consistent. The
following claims are supported by code and (where noted) by real tests.

### 2.1 Data contracts and normalization

- `app/common/contracts.py`: Pydantic v2 `FieldValue[T]` with a six-state
  lifecycle (`MISSING`, `UNREADABLE`, `EXTRACTED`, `EXTRACTED_INVALID`,
  `VALIDATED`, `NEEDS_REVIEW`), enforced status/value coherence, `Decimal`
  money, evidence with OCR confidence and bounding boxes. 26 tests.
- `app/common/normalization.py`: exact `Decimal` money parsing with explicit
  separator policies, zero-decimal currencies, ambiguity flags; date parsing
  with an ordered format list, year-plausibility window, ambiguity
  recording; currency parsing that refuses to resolve `$`/`¥`. 82 tests.
- This module is the strongest part of the repository. It is deterministic,
  documented, and tested against real observed shapes (the notes record a
  real-data bug: 17/626 SROIE GT dates were unparseable until month-name and
  compact-date formats were added).

### 2.2 Ingestion and OCR

- `app/ingestion/documents.py`: content-based validation (PDF magic bytes,
  Pillow format detection, size/page limits), single images passed through,
  PDFs rendered page-by-page with `pypdfium2`, deterministic content-hash
  document id. 18 tests.
- `app/ingestion/ocr/base.py` + `tesseract.py`: engine ABC, lazy imports,
  page→line→word objects with pixel boxes and normalized confidence,
  deterministic line assembly from `(block, paragraph, line)` keys.
  15 tests; real-engine tests self-skip and assert structure only.

### 2.3 Baseline extraction

- `app/extraction/rule_based.py`: 647 lines of documented keyword/regex
  heuristics for totals, subtotal, tax, service, discount, receipt number,
  date, supplier name/address, currency. Conservative: MISSING unless a
  keyword and a parseable value co-occur. Candidate diagnostics and field
  evidence are retained. 29 tests.
- Line items are explicitly not extracted.

### 2.4 Validation

- `app/validation/rules.py`: arithmetic identity
  `total ≈ subtotal + tax + service_charge + other_adjustments − discount`,
  configured tolerances, `ARITHMETIC_UNVERIFIED` when the identity is known
  to be incomplete, negative/future-date warnings, status promotion
  `EXTRACTED → VALIDATED` unless an error references the field. Never edits
  values. 22 tests.

### 2.5 Evaluation harness

- Outcome taxonomy with explicit MISS reasons, GT-unparseable accounting,
  FALSE_POSITIVE/CORRECT_ABSENT semantics, pipeline failures scored as
  MISSED, per-field denominators. 26 tests.
- Latency mean/p50/p95 per stage; cost is `None` for local CPU (honest).
- Normalization policy is run metadata.

### 2.6 Reliability estimator

- `app/calibration/features.py`: 8 base features (OCR confidence and its
  missingness, validation status, field ambiguity, document arithmetic
  error, document issue count, raw length, is-money) plus 12 field
  one-hots. One feature builder shared by training and serving.
- `app/calibration/estimator.py`: logistic regression fitted with sklearn,
  exported as JSON coefficients, temperature scaling on the calibration
  split, pure-Python inference. No pickle.
- `app/calibration/metrics.py`: Brier, equal-width ECE, reliability bins,
  coverage-risk curve, precision/recall points.
- Leakage guards by document-id sets, disjointness assertion, sealed-test
  friction. 26 tests (2 require sklearn and skip here).

### 2.7 Routing

- `app/routing/policy.py`: four outcomes, per-field decisions with reasons,
  mandatory validation gates, required fields, approval-field gating,
  retry band, boundary semantics (`score >= threshold`).
- `thresholds.py`: per-field threshold selection on calibration data only,
  `TARGET UNREACHABLE` flagged.
- `scoring.py`: serving and offline views built from the same feature
  builder.
- `evaluate.py`: accepted-field precision and approved-document error rate
  with separate denominators. 37 tests.

### 2.8 API, review, UI

- `app/api/`: FastAPI app, routes, SQLite store (stdlib sqlite3, WAL),
  service layer with a processing lock, content-hash upload naming,
  append-only review audit entries.
- `app/review/core.py`: accept/correct semantics, reviewer attribution.
- `ui/`: Streamlit shell with testable pure helpers (7 tests).
- The API tests (30) skip here because `fastapi` is not installed; they are
  not evidence of a live service in this environment.

### 2.9 VLM backend

- `app/extraction/vlm/`: prompts, defensive JSON parsing, HF runtime with
  gated downloads, device/dtype selection, deterministic greedy decoding,
  optional log-probability capture, no silent fallback. 31 tests, all
  mocked. Code presence is real; pretrained execution is not.

---

## 3. What is experimentally validated (with artifacts)

Only numbers that can be traced to a committed artifact are listed. "Claim"
means the number appears in documentation but its generating artifact is not
in the repository.

| Claim | Value | Artifact in repo | Traceable? |
|---|---|---|---|
| SROIE test doc exact match | 3/93 | not present | **No** — `predictions.jsonl`/`summary.json` absent |
| Test field accuracy name/address/date/total | 0.333/0.183/0.753/0.366 | not present | **No** — only implicitly reconstructable from routing `decisions.jsonl` outcomes |
| Test accepted-field precision @p95 | 0.9247 (86/93 scoreable; 97 accepted, 4 unscoreable) | `reports/benchmark_v1/routing_test_p95/routing_summary.json` | **Yes** |
| Test doc auto-approval coverage | 0.000 (0/93 approved) | same | **Yes** |
| Test accepted-field precision @p85 | 0.907 | `reports/benchmark_v1/routing_test_p85/routing_summary.json` | **Yes** |
| Test reliability Brier / ECE10 | 0.1696 / 0.0689 (n=314) | `reports/benchmark_v1/reliability_test/metrics.json` | **Yes** |
| Validation accepted-field precision @p95 | 0.8226 (51/62) | `reports/routing_v1/routing_summary.json` | **Yes** |
| Validation reliability Brier / ECE10 | 0.1704 / 0.0679 (n=214) | `reports/reliability_v1/metrics.json` | **Yes** |
| Validation split manifest hash | `613599c1…adc2` | recorded in routing summaries; manifest file absent | **Partially** — hash identifies an artifact that is not stored |
| OCR latency mean/p95 on test | 3927 ms / 7304 ms | not present | **No** — no per-run `summary.json` |
| Run wall time 6 m 09 s | — | not present | **No** |
| VLM comparison | none | none | correctly marked pending |
| CORD results | none | none | correctly absent, but adapter code is also absent |

Important semantic caveat on the routing result: **all 93 test documents were
sent to `HUMAN_REVIEW`.** The 97 "accepted" fields are fields the policy
*would* approve inside documents that a human still reviews. Therefore 0.925
is a conditional field-level selection metric, not a measure of fully
automated document output. The report does say document auto-approval is
0.000, but the headline "routing lifts accepted-field precision to 0.925"
can be misread. It should always be paired with "and automates no document
end-to-end".

The historical test split has now been opened. It can be reported, but it
cannot be reused for model selection, threshold tuning, or as independent
evidence for a new backend in this project.

---

## 4. What is incomplete or misleading

### 4.1 Missing implementation

- Dataset adapter package (SROIE + CORD) — see Section 1. Without it, neither
  dataset can be loaded, split, or evaluated.
- Test fixtures for adapters and split CLI.
- No CORD evaluation, no invoice document type, no line-item extraction.
- Retry outcomes are unmeasured; `RETRY_WITH_STRONGER_MODEL` has never run
  end-to-end against a second backend.
- VLM pretrained comparison has never executed. The docs are honest about
  this, but the code and the "pending" row cannot be separated from a
  believable result without a real run.

### 4.2 Missing experiment records

The final benchmark report says its directory contains "run configs,
decision logs, metrics, plots". The actual directory contains:

```text
reports/benchmark_v1/reliability_test/metrics.json
reports/benchmark_v1/routing_test_p85/{decisions.jsonl,routing_summary.json}
reports/benchmark_v1/routing_test_p95/{decisions.jsonl,routing_summary.json}
```

There is no `run_config.json`, no `predictions.jsonl`, no `summary.json`, no
`failure_analysis.json`, no `environment.json`, and no plot anywhere in the
repository. `docs/reliability.md` links to `reliability.png` and
`coverage_risk.png`; neither exists.

`run_config.json` is written by `run_evaluation.py` into
`experiments/runs/...`, but that whole directory is gitignored. So the only
committed experiment records are routing summaries and metrics files.
Pipeline identity (tesseract version, psm, dpi), per-document timings, and
the split manifest itself are absent.

### 4.3 Missing dependencies and install path

`pyproject.toml` defines only `dev` as an optional extra (pytest, ruff,
reportlab). The docs and the training script tell the user to install
`.[dev,exp]` for sklearn/matplotlib, but **no `exp` extra exists**. A fresh
user cannot retrain the reliability model or make plots with the documented
command. `fastapi`/`streamlit` are used by `app/api` and `ui/` but are not
declared in any extra, so `pip install -e ".[api,ui]"` from the README is
also undefined.

### 4.4 Claims that outrun evidence

- "**Real trained estimator**" is true in the sense that a JSON model exists
  with `n_train=1258`; the training data (`predictions.jsonl`) is not in the
  repository, so the fit itself cannot be checked. The stored model
  coefficients and metrics are internally consistent, but the provenance
  chain stops at a gitignored directory.
- "Determinism: retraining reproduced frozen coefficients exactly" is a
  claim with no committed log or script output.
- "441 tests" cannot be reproduced; the current tree cannot even collect.
- "An honest, reproducible answer" is not yet true under the definition in
  Section 0 because the data path is broken.
- The README's milestone table is broken by a blank line before milestone 6,
  so it renders as two tables. The "Roadmap (next)" section still says
  Milestone 9 is next, while the table above says it is done.

### 4.5 Evaluation semantics that need tightening

- "Accepted-field precision" is computed over documents that all went to
  review. Keep it, but name it precisely: *conditional field precision among
  values the policy would accept*.
- Per-field thresholds were selected with `min_accepted=5`. `total` reached
  its 0.95 target on 1 accepted calibration field and was still marked
  `TARGET UNREACHABLE` only because of the minimum sample count. Thresholds
  from 1–12 examples are noise; report intervals or refuse to freeze them.
- Reliability labels are exact-match labels. SROIE GT contains transcription
  quirks (documented in the notes), so labels contain noise. The report says
  accuracy is a lower bound; the reliability model is trained on those same
  noisy labels, which is a separate limitation and is not yet discussed.
- The estimator's field-identity one-hots learn "which fields this baseline
  happens to get right on SROIE". That is legitimate for routing but should
  be stated as dataset-specific, not as a general correctness model.
- No AUROC, no bootstrap confidence intervals, no paired model comparison,
  no risk-coverage curve artifact. The user's Phase 7 requirements are
  entirely unmet.

---

## 5. Bugs found

Each bug includes how it was found, severity, and the regression test that
should accompany the fix.

### BUG-01 — Missing dataset package (blocker)

- Found by: `pytest` collection, `git ls-files`.
- Effect: 3 test modules fail to import; both data CLIs crash; no benchmark
  is reproducible.
- Fix: restore/commit `app/ingestion/datasets/` and its tests. If the code is
  lost, rewrite the SROIE and CORD adapters against `docs/datasets.md`
  (JSON/`gt_parse` shapes are documented and were verified from primary
  sources in the notes).
- Test: adapter round-trips on synthetic fixtures; `make_splits.py` and
  `run_evaluation.py --help` subprocess tests; full collection must be clean.

### BUG-02 — Missing test fixtures (blocker)

- Found by: `tests/conftest.py` points at `tests/fixtures/datasets`;
  directory absent; `test_make_splits_script` errors.
- Effect: adapter/split tests cannot run even if BUG-01 is fixed.
- Fix: commit the synthetic fixture tree described in the notes
  (`sroie_sample`, `cord_sample`), or generate it in `conftest.py`.
- Test: `pytest --collect-only` with zero errors, then the split CLI
  integration tests.

### BUG-03 — Pipeline lets configuration errors escape (high)

- Found by: direct probe. `process_document` with
  `extractor_name="nope"` raises `ValueError` out of the function.
- Cause: extractor/engine construction happens inside the big `try`, but
  only stage-specific `try/except` blocks catch failures. `get_extractor` /
  `get_ocr_engine` `ValueError`s are not converted to a `FAILED` result.
- Effect: violates the documented failure contract ("a failed stage returns
  FAILED with a reason"); a batch caller can crash on one bad name.
- Fix: wrap construction and return `_failure(path, "extract"/"ocr", ...)`;
  preserve the pipeline contract.
- Test: parametrized test for unknown extractor/engine names asserting
  `status=failed` and a reason, never an exception.

### BUG-04 — Non-standard p95 index (low, metric definition)

- Found by: inspection of `latency_stats`.
- Current: `values[round(0.95 * (n - 1))]` → for n=93, index 87 (88th
  value). Nearest-rank p95 is `ceil(0.95 * n)` → index 88 (89th value).
- Effect: reported p95 can differ from the standard definition by one rank;
  not wrong, but undocumented and inconsistent with how most systems define
  p95.
- Fix: implement nearest-rank or the "lower interpolation" method, document
  it in `docs/evaluation.md`, add a hand-computed unit test for small n.

### BUG-05 — PDF render errors escape and leak page files (medium)

- Found by: inspection of `_ingest_pdf`.
- `page.render(...)` / `pil.save(...)` are not wrapped; only document open is
  wrapped into `IngestionError`. A render failure raises a pypdfium or PIL
  exception out of `process_document` (the ingest handler catches only
  `IngestionError` and `OSError`). Pages already written stay on disk
  because `ingested` was never returned and cleanup never runs.
- Fix: catch `Exception` per page, raise `IngestionError("pdf_render_failed:…")`,
  and delete already-rendered page files before raising.
- Test: monkeypatch `page.render` to raise; assert `FAILED(stage="ingest")`
  and that the work directory is empty.

### BUG-06 — `run_config.json` does not record a passed flag (low)

- Found by: inspection of `run_evaluation.py`.
- It records `allow_test_split_used = (args.split == "test")`, not whether
  `--allow-test-split` was actually passed. Passing the flag on validation is
  invisible; the documented statement "usage of the flag is recorded" is not
  exact.
- Fix: record both `allow_test_split_flag` and `split`, or make the field
  mean what its name says.
- Test: run the CLI on validation with and without the flag and assert the
  recorded values.

### BUG-07 — `missing_records` can contain duplicates (low)

- Found by: inspection of `run_evaluation.py`.
- A split id absent from `records` is appended, then the loop continues; a
  present record without an image is appended again in the second pass. The
  list is only diagnostic, but it is used as an audit signal.
- Fix: build a set, or record `missing_record` and `missing_image` separately.
- Test: fixture with one absent id and one image-less record.

### BUG-08 — `ruff` is red on a clean checkout (low, release hygiene)

- Found by: `ruff check .` → 5 import-order errors, mostly caused by imports
  from the missing package. After BUG-01 the errors may change, but the
  suite must be run again; do not assume green.

---

## 6. Evaluation weaknesses

These are design-level issues, not typos.

1. **No artifact-level reconstruction.** Extraction metrics (EM, field
   precision/recall) have no committed prediction file. They can only be
   partially inferred from routing decision logs, which is not the same
   artifact.
2. **No uncertainty.** 93 documents and 314 field rows; every rate is
   reported as a point estimate. No Wilson/Clopper-Pearson interval, no
   document-level bootstrap, no paired comparison with the baselines.
3. **Test-set reuse risk.** The test split has been opened. Any new model
   (VLM, CORD, recalibration) needs a genuinely independent evaluation set
   or a new held-out collection. Reusing this split is no longer evidence of
   generalization.
4. **Automation metric ambiguity.** Accepted-field precision on fully
   reviewed documents is not automation coverage. Report a joint table
   (document coverage × accepted-field precision × review rate) and state
   the conditioning.
5. **Threshold sample sizes.** Per-field thresholds from 1–12 accepted
   examples are unstable. Use pooled thresholds, empirical-Bayes shrinkage,
   or a minimum sample rule with documented consequences.
6. **Label noise.** SROIE GT transcription quirks are acknowledged for
   accuracy but not propagated to the reliability label analysis. A noisy
   label ceiling matters for both Brier and ECE.
7. **Single OCR configuration.** One tesseract version, one psm/lang, one
   dpi (200 in the final run; the README example says 300). No OCR
   sensitivity study, no multi-page real document test.
8. **No failure taxonomy artifact.** `failure_analysis.json` does not exist;
   failure claims are prose in a report.
9. **No environment record.** No `environment.json`; OS, CPU, RAM, package
   versions, and tesseract build are only in prose.
10. **Latency is not the target hardware.** Measured on a ~1 GB Linux
    sandbox; the project's primary machine is a 16 GB Intel laptop. The
    report says this, but no hardware-normalized measurement exists.
11. **AUROC absent.** Required by the task, meaningful for the ranking
    claim, and easy to compute. Average precision is already implemented.
12. **CORD field fairness is untested.** No CORD run; the adapter is gone.
    Fields such as supplier name/address are not annotated in CORD and must
    be excluded, not scored as missing.

---

## 7. Documentation inaccuracies

| File | Claim | Reality |
|---|---|---|
| `README.md` | "441 tests" | Cannot collect; 359 pass with 3 modules excluded |
| `README.md` | Layout lists `app/ingestion/datasets/`, `tests/fixtures/` | Not in git |
| `README.md` | `reports/` contains benchmark, reliability, routing artifacts | Partially; no run configs, predictions, plots |
| `README.md` | `pip install -e ".[api,ui]"` | No `api`/`ui` extras exist |
| `README.md` | Milestone table | Broken by a blank line before row 6 |
| `README.md` | "Roadmap (next): Milestone 9" | Milestone 9 is marked done above |
| `docs/evaluation.md` | Manifest `sroie_v1` hash pins reproduction | Manifest file is not committed |
| `docs/evaluation.md` | p95 latency definition | Index rule is not the usual nearest-rank |
| `docs/reliability.md` | `reliability.png`, `coverage_risk.png` | Files do not exist |
| `docs/routing.md` | Retry outcomes unmeasured | Correct, but no explicit "0 retries because no backend" artifact |
| `reports/benchmark_v1/REPORT.md` | "each with run configs, … plots" | Only routing summaries + decisions + one metrics file exist |
| `reports/benchmark_v1/REPORT.md` | `pip install -e ".[dev,exp]"` | No `exp` extra |
| `docs/models.md` | Tiny-random smoke executed | No committed log or artifact; plausible but unverified |
| `experiments/NOTES.md` | Test counts per milestone | Historical; cannot be checked against current tree |

The honesty policy in the README is good. The problem is that the release
artifacts do not meet the policy's own standard.

---

## 8. Reproducibility gaps, in dependency order

1. **Source completeness** — missing adapters and fixtures (BUG-01/02).
2. **Data availability** — no dataset pointer pinning an exact snapshot
   (commit SHA for the SROIE mirror, dataset revision for CORD). The notes
   mention mirrors but there is no download lock file.
3. **Split manifest** — generated files are gitignored; only hashes survive.
   A split manifest is research data, not a build artifact. It should be
   committed (ids + exclusions, no images) or regenerated with a pinned
   adapter version and verified by hash.
4. **Predictions** — `predictions.jsonl` for every reported run is absent.
5. **Run config / environment** — absent for the final run.
6. **Model provenance** — reliability model has training metadata but no
   hash of its input predictions or feature-matrix digest.
7. **Code identity** — reported runs do not record the git commit SHA.
8. **Dependency lock** — no lockfile; `pyproject.toml` uses ranges, and the
   trained model names `sklearn 1.9.1`, which may not be installable
   everywhere.
9. **Hardware envelope** — no machine-readable environment record.
10. **Sealed split process** — the audit trail is a prose statement; the
    flag record is not exact (BUG-06).

---

## 9. Prioritized implementation plan

### P0 — Make the repository runnable and honest (must precede new experiments)

| ID | Work | Files | Acceptance |
|---|---|---|---|
| P0-1 | Restore/commit dataset adapters and fixtures | `app/ingestion/datasets/*`, `tests/fixtures/datasets/*` | `python -m pytest -q` collects with 0 errors; adapter + split CLI tests pass |
| P0-2 | Fix failure contract and PDF temp cleanup | `app/pipeline.py`, `app/ingestion/documents.py` | New regression tests for BUG-03 and BUG-05 pass; no exception escapes `process_document` |
| P0-3 | Make the suite and lint green | affected tests, imports | `pytest -q` green, `ruff check .` green, no skipped adapter tests |
| P0-4 | Correct documentation claims | README, docs, REPORT | Every claimed test count and artifact path matches the tree |
| P0-5 | Declare missing extras or remove instructions | `pyproject.toml` | `.[dev,exp]`, `.[api,ui]` either exist and install, or docs stop referencing them |

### P1 — Trustworthy benchmark infrastructure

| ID | Work | Acceptance |
|---|---|---|
| P1-1 | Commit the SROIE split manifest (ids + hashes + exclusions, no images) | Manifest hash matches `613599c1…adc2` or the difference is documented |
| P1-2 | Adopt `experiments/runs/<id>/` schema: `run_config.json`, `predictions.jsonl`, `summary.json`, `metrics.json`, `failure_analysis.json`, `environment.json` | Generator script produces all six from a run; schema validated |
| P1-3 | Commit the final run's predictions/run config/environment | REPORT numbers regenerate from artifacts |
| P1-4 | Fix p95 definition + add AUROC, confidence intervals, bootstrap | Unit tests with hand-computed values; report generator emits them |
| P1-5 | Add a report generator (md from artifacts) | No hand-entered metric in `REPORT.md` |

### P2 — Research upgrades

| ID | Work | Acceptance |
|---|---|---|
| P2-1 | CORD adapter + split + evaluation with fair field mapping | Documented annotated-field map; no unfair field comparisons |
| P2-2 | SmolVLM-500M smoke test, then same-split comparison | Pinned revision, prompt hash, deterministic decoding, real numbers or a documented blocker |
| P2-3 | Reliability alternatives (GBM/RF/heuristic) on held-out data | Same rows, same splits, Brier/ECE/AP/AUROC comparison |
| P2-4 | Retry/escalation executed end-to-end | Retry rate and post-retry precision measured, not simulated |
| P2-5 | Statistical comparison | Document-level bootstrap CIs, paired differences |

### Deferred (document, do not fake)

- LoRA fine-tuning (no GPU in the audited environment).
- Invoice-specific extraction and line items.
- Production hardening (auth, queue, monitoring) — explicitly out of scope
  until the research stack is reproducible.

---

## 10. The exact first two implementation tasks

### Task 1 — Restore repository integrity (P0-1 + P0-2 + P0-3)

**Problem:** the committed tree cannot import its own data layer, so no test
suite, no split generation, and no benchmark can run.

**Files:**
`app/ingestion/datasets/{__init__,base,sroie,cord}.py`,
`tests/fixtures/datasets/**`,
`tests/unit/test_sroie_adapter.py`,
`tests/unit/test_cord_adapter.py`,
`tests/integration/test_make_splits_script.py`,
`tests/integration/test_run_evaluation_cli.py`,
`app/pipeline.py`,
`app/ingestion/documents.py`.

**Steps:**
1. Recover the original adapter code if it exists; otherwise implement the
   SROIE JSON/TXT and CORD `gt_parse` adapters to the contracts in
   `docs/datasets.md`.
2. Commit synthetic fixtures matching the documented shapes (including the
   duplicate-image pair and the image-less record).
3. Fix BUG-03 (pipeline construction failures) and BUG-05 (PDF render
   cleanup) with regression tests.
4. Run `python -m pytest -q` and `ruff check .`; both must be green with no
   ignored modules.
5. Reconcile the README test count with the actual collected count.

**Definition of done:** a clean clone can run the full suite offline and the
two data CLIs can print `--help` and process the synthetic fixtures.

### Task 2 — Make the historical benchmark traceable and reproducible (P1-1 + P1-2 + P1-3)

**Problem:** the reported SROIE numbers cannot be regenerated from committed
artifacts; the manifest, predictions, environment, and run config are absent.

**Files:**
`experiments/splits/sroie_v1.manifest.json` (new, committed),
`scripts/run_evaluation.py`,
`scripts/evaluate_routing.py`,
`scripts/train_estimator.py`,
`app/evaluation/runner.py`,
`reports/benchmark_v1/**`,
`docs/evaluation.md`.

**Steps:**
1. Regenerate the SROIE split manifest from the pinned dataset snapshot and
   verify `assignment_hash == 613599c1…adc2`. If it differs, stop and
   document why; do not silently accept a new split.
2. Extend the run writer to emit `run_config.json`, `predictions.jsonl`,
   `summary.json`, `metrics.json`, `failure_analysis.json`, and
   `environment.json` with a schema version and git SHA.
3. Re-run (or restore) the final test evaluation, commit the derived
   artifacts that are safe (no raw document text; predictions contain
   extracted values, so review the privacy policy first — if values cannot be
   committed, commit hashes plus a regeneration script and document that
   limitation explicitly).
4. Regenerate every table in `reports/benchmark_v1/REPORT.md` from those
   artifacts with a script; remove hand-entered numbers.
5. Record actual denominators (documents, produced fields, scoreable fields,
   accepted fields) beside each metric.

**Definition of done:** a reader can take `run_config.json`, see the dataset
snapshot, manifest hash, commit SHA, and backend config, and reproduce the
report's numbers with one documented command. Until raw predictions can be
committed, the report must say which part is artifact-backed and which part
is derived.

---

## 11. Estimated compute and dataset requirements

Measured in this audit environment: 2 vCPU, 4 GB RAM, 8 GB disk, no GPU, no
tesseract. The project's target machine is an Intel Core Ultra 5 226V /
Arc 130V / 16 GB RAM laptop.

| Work | Compute | Time estimate | Data / disk |
|---|---|---|---|
| Restore adapters, fixtures, green suite | CPU only | 0.5–1 day engineering; tests < 1 min | None |
| SROIE split + validation evaluation | CPU, tesseract | ~4 min per 62 docs at 200 dpi (historical measurement); full 626-doc sweep ~35–40 min | SROIE mirror ~633 MB (626 records) |
| Final test evaluation | CPU, tesseract | ~6 min per 93 docs | same |
| Reliability retrain + bootstrap | CPU, sklearn | < 1 min per fit; 1k bootstrap resamples ~minutes | predictions JSONL, few MB |
| CORD evaluation | CPU, tesseract | comparable per document; 1,000 receipts → ~40–60 min | CORD v2 ~1–2 GB depending on image format |
| SmolVLM-500M-Instruct comparison | GPU strongly preferred; CPU possible but slow | Weights ~1–2 GB; 500M fp32 needs ~2 GB just for weights. On a 16 GB CPU machine: minutes per document; on a T4: seconds per document. Full 62-doc validation run: hours on CPU, tens of minutes on GPU | Model cache 1–2 GB |
| Qwen2.5-VL-3B-Instruct comparison | GPU, ≥ 8 GB VRAM (bf16 with pixel cap) | ~7 GB weights; T4 run: tens of minutes to a few hours for 62–93 docs | Model cache ~7 GB |
| LoRA fine-tuning (deferred) | GPU, ≥ 12–16 GB VRAM | Multi-hour; out of scope for the audited hardware | Training data + adapters |
| CORD recalibration study | CPU | < 1 hour after predictions | CORD predictions |

Practical constraints:

- Do not attempt the 500M VLM on the audited 4 GB VM; the notes record a
  1 GB sandbox failure from an earlier session. A 16 GB laptop with disk-backed
  `HF_HOME` is the minimum for CPU inference.
- Do not download datasets or weights into git. Keep `data/`, `models/`,
  `experiments/runs/` ignored; commit only manifests, configs, predictions
  (if privacy-reviewed), metrics, and reports.
- A reproducible benchmark does not need a GPU. A credible VLM claim does.
  Until a GPU (local Arc XPU, Colab T4, or Kaggle) is available, the VLM row
  must stay "not executed", not "implemented and therefore better".

---

## 12. Bottom line

Docket contains a genuinely thoughtful evaluation and reliability design.
It does not yet contain a reproducible system: the committed tree is missing
its data layer, the headline benchmark has no predictions or run config, the
test count is unverifiable, and the install path for training is broken.

The fastest path to credibility is not another model. It is:

1. restore the missing adapters and fixtures and make the suite green;
2. make one SROIE run fully traceable from a committed manifest and a
   committed run record;
3. then, and only then, add CORD, a VLM comparison, and statistical
   uncertainty.

Everything else in the requested roadmap depends on those three steps.

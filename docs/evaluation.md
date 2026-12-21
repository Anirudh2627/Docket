# Evaluation harness (Milestone 3)

How Docket scores extraction results, the exact metric definitions with their
denominators, the experiment record format, and the first real benchmark of
the Milestone-2 baseline on SROIE.

## Sprint 7 unified CORD evaluator

`scripts/evaluate_cord.py` runs one explicitly selected backend on the CORD
v2 split manifest. It never runs expensive models by default:

```bash
python scripts/evaluate_cord.py --split dev --backend ocr
python scripts/evaluate_cord.py --split dev --backend ocr_preprocess
python scripts/evaluate_cord.py --split dev --backend deterministic
python scripts/evaluate_cord.py --split dev --backend smolvlm
python scripts/evaluate_cord.py --split dev --backend qwen3_vl
python scripts/evaluate_cord.py --split dev --backend ocr_smolvlm
python scripts/evaluate_cord.py --split dev --backend ocr_qwen3_vl
python scripts/evaluate_cord.py --split dev --backend fusion --fusion-vlm qwen3_vl
python scripts/evaluate_cord.py --split dev --backend all
```

`ocr_qwen3_vl` and `fusion` both use `OcrVlmFusionExtractor`; the selected
backend name and the concrete extractor implementation are recorded separately
in each run. Both enable runtime OCR candidate selection. The selected OCR is
used for fusion, while original-image OCR is retained for comparison. A
preprocessed field candidate that cannot be confirmed by original OCR is kept
for review, not accepted automatically.

Safety and boundaries:

- `--backend all` means the three fast CPU backends (`ocr`, `ocr_preprocess`,
  `deterministic`). Model backends need `--include-models`; weights download
  only with `--vlm-allow-download`.
- `test` is always refused. `eval` is refused unless `--confirm-held-out` is
  passed, and is meant to run only after the implementation is frozen.
- Existing non-empty out-dirs are not overwritten unless `--overwrite`.
- Ground truth never enters extraction code; it is used only for comparison.
- Build a split-only root with `scripts/prepare_cord_split.py --split dev`
  (or `--split eval --confirm-held-out`) so the adapter never loads the other
  split's annotations. The dev-only root is `data/raw/cord-dev-only`.

New metrics and denominators:

- Extraction: exact-document accuracy, GT-present field precision/recall/
  accuracy, all-slot accuracy (explicitly noted as inflated by
  correct-absent slots), missing/incorrect/false-positive/hallucination counts,
  and per-field rows for subtotal, tax and total.
- Evidence: produced fields, evidence-supported candidates, unsupported
  candidates, unresolved candidates, evidence match rate and OCR/VLM
  disagreement count. Each rate reports its denominator. Undefined rates are
  `null` in JSON and `n/a` in reports, never zero. See
  `app/evaluation/evidence_metrics.py`.
- Automation: accepted fields, accepted-field precision, GT-present field
  coverage (all scoreable GT-present fields, including missed ones), human
  review rate, auto-approved documents and auto-approved document error rate.
- Performance: mean/median/P95 total latency with `n`, model load time, peak
  process RSS, accelerator peak memory when a device reports it, and wall time.

Each run writes `run_config.json`, `summary.json`, `metrics.json`,
`environment.json`, `predictions.jsonl` and `report.md`. The run config pins
git commit, dataset/manifest hashes, split, backend, model ID/revision,
preprocessing/OCR settings, prompt version/hash, policy, arguments, packages
and device. Real Sprint 7 development artifacts (24 dev docs, clean commit)
are in `reports/sprint7/`, with the summary in `reports/sprint7/README.md`.

## Sprint 6 development-only methodology (CORD v2)

Sprint 6 keeps the Sprint 5 evaluation boundary:

- The 30-document held-out comparison subset (`eval`, official validation
  stride) was **not used** for Sprint 6 prompt, OCR or routing work.
- All Sprint 6 iteration used the 24-document development subset (`dev`,
  official train shard 0). A dev-only adapter root
  (`data/raw/cord-dev-only`, containing hardlinks/copies of only the 24 dev
  documents) was created for the new runs so validation annotations were not
  loaded by the dev-only driver.
- The official CORD test split remains sealed and was not downloaded or read.
- Sprint 5 results and run artifacts are unchanged. Sprint 6 artifacts live in
  `reports/sprint6/` and `reports/sprint6_ocr/`.

New scripts:

- `scripts/eval_ocr_preprocess_dev.py`: OCR sweep with CER/WER vs CORD
  `valid_line` text, money-field accuracy, total accuracy, latency. No date
  accuracy because CORD does not annotate dates.
- `scripts/probe_vlm_schema_dev.py`: raw SmolVLM generations for baseline,
  strict flat, JSON total-only and plain total-only prompts on two dev docs.

All new runs record `run_config.json`, `environment.json`, `predictions.jsonl`
and `summary.json` under `reports/sprint6/runs/<run>/`. Metrics are computed by
`scripts/eval_real_split.py`; denominators are explicit in every summary.
Development results are not generalization results.

Golden rules:

- **Valid JSON is not evidence of correctness.** Only comparison against
  dataset ground truth produces metrics.
- **A field absent from ground truth is not an error.** Fields outside
  `metadata.annotated_fields` are SKIPPED and appear in no denominator.
- **Dataset quality problems are reported, never absorbed.** Unparseable GT
  values are counted as `gt_unparseable` and excluded from correctness rates.
- **Failures stay visible.** Pipeline failures score every GT-present field
  as MISSED (reason `pipeline_failure`) and are counted separately.
- **The `test` split is sealed.** `scripts/run_evaluation.py` refuses to run
  on it without `--allow-test-split`, and using the flag is recorded in the
  run config. Thresholds and model selection use `calibration`/`validation`.

## Outcome taxonomy (per field, per document)

| Outcome | Condition |
|---|---|
| `correct` | pred has a value and matches GT after documented normalization |
| `incorrect` | pred has a value, GT has a value, they differ |
| `missed` | GT has a value, pred produced none. Reason: `not_extracted`, `unreadable`, `invalid`, `needs_review_no_value`, `pipeline_failure` |
| `false_positive` | GT annotated **absent**, pred produced a value |
| `correct_absent` | GT annotated absent, pred produced none |
| `gt_unparseable` | GT annotation itself failed to parse (dataset quality); excluded from rates, counted |
| `skipped` | field not annotated by the dataset, or line items in M3 (fair matcher not implemented yet — we do not measure what we cannot compare fairly) |

## Comparison normalization (documented policy)

Configured per run (`--normalization`, `--amount-tolerance`) and echoed in
`summary.json`:

- Text fields (supplier name/address, receipt number): Unicode NFKC +
  whitespace collapse + casefold (`casefold_whitespace`, default);
  alternatives: `exact`, `casefold_nopunct`.
- Dates: exact ISO calendar-date equality (parsing happened at extraction).
- Money: exact `Decimal` equality by default; optional absolute epsilon.
- Currency: case-insensitive ISO code equality.

## Metrics and denominators

Per field, with TP=`correct`, TN=`correct_absent`, FP=`false_positive`,
INC=`incorrect`, MISS=`missed`:

- `n_scored = TP+TN+FP+INC+MISS`
- `accuracy = (TP+TN)/n_scored`
- `precision = TP/(TP+INC+FP)` — denominator reported alongside
- `recall = TP/(TP+INC+MISS)` — denominator reported alongside
- `f1 = 2PR/(P+R)` (null when P+R=0; rates are `null`, never 0/0)
- `coverage = (TP+INC)/(TP+INC+MISS)` — share of GT-present fields where a
  value was produced
- `missed_by_reason` — failure categorization
- Field precision and document-level error rates are **not** interchangeable;
  both are always reported.

Document level:

- `exact_match`: no `incorrect`/`missed`/`false_positive` among scoreable
  fields; documents whose only blemish is `gt_unparseable` are not penalized
  for dataset quality (flagged via `has_gt_unparseable`).
- `em_rate = n_exact_match / n_em_scoreable` (denominator reported).
- `n_pipeline_failures` counted separately.

Latency: measured per-stage pipeline timings → mean/p50/p95 per stage. The
current p95 is the value at 0-based index `round(0.95 * (n - 1))` after
sorting (interpolated-rank style). This differs by one position from the
nearest-rank definition (`ceil(0.95 * n)`); the implementation and this text
agree, and the alternative is recorded as an open issue in the audit.
Cost: `cost_per_document.usd` is `null` for local CPU inference with an
explicit note — populated only when actual pricing exists. No fabricated
cost numbers, ever.

## Statistical evaluation

`app/evaluation/statistics.py` computes intervals and ranking metrics from
`predictions.jsonl`; `scripts/run_evaluation.py` adds them to `metrics.json`
and the report renderer prints them.

- **Resampling unit is the document.** The bootstrap draws whole documents
  with replacement and recomputes field rates inside each replicate. Fields
  inside one receipt are dependent (shared OCR, shared document), so field
  rows are never treated as independent observations.
- **Deterministic and configurable.** `--bootstrap-resamples` (default 2000)
  and `--bootstrap-seed` (default 20261212) are recorded in `run_config.json`.
  Intervals are percentile intervals at the recorded confidence level (0.95).
  Replicates with a zero denominator are discarded and the usable count is
  reported.
- **Missing fields stay out.** `skipped` and `gt_unparseable` are never in a
  denominator; a field that is never scored reports `null` with a reason.
- **Correctness prediction uses a recorded score.** AUROC, average precision,
  Brier score, ECE, reliability bins, and risk-coverage use the OCR engine
  confidence stored in `inference.fields.<name>.evidence.ocr_confidence`. That
  is text-recognition confidence, not a calibrated correctness probability;
  the output says so in `score_source` and `score_note`. With no score (for
  example a backend that supplies none), the section is unavailable with a
  reason.
- **Paired comparisons need the same documents.**
  `statistics.compare_runs` rejects different document sets, resamples paired
  documents, and reports the difference in exact-match rate with a bootstrap
  interval, a paired bootstrap p-value, and an exact McNemar test on
  discordant document pairs. A p-value is never reported without its method.

```json
"statistics": {
  "schema_version": "docket-statistics/1.0",
  "bootstrap": {"n_resamples": 2000, "seed": 20261212, "unit": "document",
                "documents": {"exact_match_rate": {"point": 0.048, "ci_low": ...,
                                                     "ci_high": ...}},
                "fields": {"total": {"accuracy": {"point": ..., "ci_low": ...,
                                                   "ci_high": ...}}}},
  "correctness_prediction": {"available": true, "score_source": "ocr_confidence",
                             "overall": {"auroc": ..., "average_precision": ...}}
}
```

## Experiment record format

One directory per run (`experiments/runs/<experiment_id>/`). The writer in
`app/evaluation/artifacts.py` produces all six files from one execution, using
atomic writes and sorted-key JSON so identical inputs give identical bytes.
Each file carries `schema_version: docket-experiment/1.0`.

```
run_config.json      experiment id, dataset/split/manifest identity, seed,
                     extractor + OCR config, evaluation normalization,
                     threshold configuration, git commit, wall time
predictions.jsonl    one record per document:
                     { document_id,
                       pipeline: {status, stage, reason, timings_ms},
                       inference: {fields: {name: {status, value, raw_value,
                                                   evidence, confidence,
                                                   routing_decision}}},
                       ground_truth: {fields: {status, value, raw_value}},
                       fields: {name: {outcome, pred_raw, gt_raw, ...}} }
summary.json         aggregate extraction metrics, latency, cost
metrics.json         extraction + reliability + routing sections, with
                     explicit denominators; unavailable sections say why
failure_analysis.json categories, pipeline failures by stage, missing and
                     incorrect fields, normalization mismatches, OCR and
                     extraction failures, routing errors
environment.json     python, OS, dependencies, OCR version, model id and
                     revision, hardware, device, git commit
```

**Inference and labels are separate.** `inference` contains only data derived
from the prediction; it never contains ground truth or outcome labels, so
code that consumes it cannot tune on evaluation labels. `ground_truth` and
`fields` (the comparison) are separate top-level sections.

**No fabrication.** A metric that was not computed is present with
`available: false` and a reason (for example reliability when no model was
loaded, or routing when no policy was supplied). Numeric placeholders are
never written.

Generate a Markdown report for any experiment directory:

```bash
python scripts/generate_report.py --run-dir experiments/runs/<experiment_id>
```

The renderer reads only the six artifacts; it does not accept metric values
on the command line.

## Running an evaluation

```bash
# 1. prepare data (outside git) and generate the split manifest
python scripts/make_splits.py --config configs/splits/sroie_default.json \
    --root data/raw/sroie-mirror/ICDAR-2019-SROIE-27be4271b251c256f695acbade9a801bffe85994/data \
    --out experiments/splits/sroie_v1.manifest.json

# 2. evaluate a backend on the VALIDATION split (test stays sealed)
python scripts/run_evaluation.py --dataset sroie \
    --root data/raw/sroie-mirror/ICDAR-2019-SROIE-27be4271b251c256f695acbade9a801bffe85994/data \
    --split-manifest experiments/splits/sroie_v1.manifest.json \
    --split validation --out-dir experiments/runs/<run_id>
```

## First real benchmark: rule_based + tesseract on SROIE validation split

Run `sroie_val_rulebased_v1`, 2026-10-16, this repository's code, real data.
**Status:** historical result — the predictions and run config for this run
were not committed, so the numbers below cannot be regenerated from the
repository. The split manifest is now committed and its hash verified.
Environment: Linux sandbox, CPU, tesseract 5.3.0 (psm 3, eng), 200 dpi
config (images pass through at native resolution), validation split = 62
documents (manifest `sroie_v1`, seed 42, assignment_hash
`613599c19523ba64e4a8cfd60079cb85190ac8cbcbf53705a2f63520abcfadc2`).
The manifest is committed at `experiments/splits/sroie_v1.manifest.json`;
`experiments/splits/README.md` records the pinned mirror commit, snapshot
hash, and counts. Reproduce with the commands above (`--out-dir` of your
choice).

| Field | n | accuracy | precision | recall | coverage |
|---|---|---|---|---|---|
| supplier_name | 62 | 0.290 | 0.300 | 0.290 | 0.968 |
| supplier_address | 62 | 0.194 | 0.235 | 0.194 | 0.823 |
| document_date | 62 | 0.677 | 0.857 | 0.677 | 0.790 |
| total | 62 | 0.452 | 0.519 | 0.452 | 0.871 |

Document-level exact match: **4/62 (0.065)**. Pipeline failures: 0.
`gt_unparseable`: 0 on this split. Latency (measured): OCR mean 3768 ms
(p95 7958), extraction 2.2 ms, ingest 3.1 ms, validation 0.1 ms. Cost: local
CPU, no API pricing.

### Failure analysis (62 documents)

- **total** (34 not correct): 17 wrong value/line (heuristic picked an
  interim total, an item price, or a line whose keyword OCR corrupted;
  e.g. pred 3.12 vs GT 55.10), 9 near-miss digit errors (OCR misreads),
  8 not extracted (keyword line lost to OCR noise).
- **document_date**: 13 not extracted, 7 incorrect; precision (0.857) far
  above recall — when a date is found it is usually right.
- **supplier_name**: dominated by OCR character noise ("tkano"↔"ikano",
  dropped first characters) and occasional wrong-line picks; at least one
  "incorrect" case is a **GT quality artifact** (GT "ted heng" vs OCR "teo
  heng" on a clean scan) — SROIE GT contains transcription quirks, so
  measured text-field accuracy is a *lower bound* w.r.t. a perfect human
  transcription.
- **supplier_address**: hardest field — multi-line GT strings vs OCR line
  fragmentation; joining heuristics rarely reproduce GT exactly.

Interpretation: an untuned OCR+rules baseline automates very little at exact
match on real scans. This is the honest starting point that Milestones 4–6
must beat — and it already shows where reliability estimation has signal to
work with (OCR confidence, ambiguity flags, arithmetic checks).

## Verified validation benchmark (2026-12-12, tesseract 5.4.0)

Experiment `sroie_val_rule_based_tess540_20261212` ran on 2026-12-12 on the
primary laptop from commit `55c36a4` with a clean working tree. This is the
first benchmark whose six artifacts were produced by one execution with the
snapshot hash below. It is **validation** performance, not test performance;
the test split was not opened and no threshold was tuned on these results.

| Item | Value |
|---|---|
| Dataset snapshot | archive SHA-256 `48563eb9472b5774512aaca716d789f29ef407fb19fe47a4771e8646abb9593a` (mirror commit `27be4271`) |
| Split | `validation`, 62 documents, manifest `sroie_v1` (seed 42) |
| Assignment hash | `613599c19523ba64e4a8cfd60079cb85190ac8cbcbf53705a2f63520abcfadc2` |
| Extractor | `rule_based` v0.1.0 |
| OCR | tesseract 5.4.0.20240606, `eng`, psm 3, 200 dpi |
| Environment | Windows 10 (10.0.26300), Python 3.11.15, 8 logical CPUs, 15.58 GB RAM, device `cpu` |
| Git commit | `55c36a4` (clean) |
| Artifacts | `experiments/runs/sroie_val_rule_based_tess540/` (local, not committed) |
| Hashes | `reports/validation_tess540/ARTIFACTS.sha256` |
| Report | `reports/validation_tess540/REPORT.md` |

All 62 validation documents ran; 0 pipeline failures; no document was
omitted. `gt_unparseable` is 0 on this split.

| Field | n | exact match | precision | recall | F1 | coverage |
|---|---|---|---|---|---|---|
| supplier_name | 62 | 0.3065 | 0.3167 | 0.3065 | 0.3115 | 0.9677 |
| supplier_address | 62 | 0.1935 | 0.2400 | 0.1935 | 0.2143 | 0.8065 |
| document_date | 62 | 0.6613 | 0.8542 | 0.6613 | 0.7455 | 0.7742 |
| total | 62 | 0.4194 | 0.4815 | 0.4194 | 0.4483 | 0.8710 |

Document-level exact match: **3/62 = 0.0484**, 95% document-bootstrap CI
**[0.0000, 0.1129]** (2000 resamples, seed 20261212). Field accuracy CIs:
total [0.2903, 0.5323], document_date [0.5323, 0.7742], supplier_name
[0.1935, 0.4194], supplier_address [0.0968, 0.2903].

Failure counts: 114 incorrect fields (supplier_address 38, supplier_name 41,
total 28, document_date 7) and 36 missed fields (document_date 14,
supplier_address 12, total 8, supplier_name 2). No false positives and no
normalization mismatches.

Correctness prediction from OCR confidence (212 of 248 scored fields carry
a score): AUROC 0.648, average precision 0.646, Brier 0.353, ECE 0.346.
Per field: supplier_name AUROC 0.856, supplier_address 0.807, document_date
0.780, total 0.657. OCR confidence ranks correctness better than chance but
is badly calibrated as a probability, so it must not be reported as one.
Risk-coverage: the top 10% of scored fields are 81.8% correct, all fields
46.2%.

Latency (measured, 62 documents): OCR mean 1093 ms, p50 807 ms, p95 3089 ms;
ingest 2.7 ms; extract 2.1 ms; validate 0.08 ms. These are CPU times on the
laptop; no GPU or XPU runtime was installed, and no per-document API price
applies.

Reproduce with the commands above using the snapshot root, then:

```bash
python scripts/generate_report.py \
    --run-dir experiments/runs/sroie_val_rule_based_tess540
```

## Second extraction baseline: candidate scoring (2026-12-12)

`app/extraction/candidate.py` is a second, explainable backend. It builds all
plausible candidates per field and selects the highest weighted score from
keyword strength, vertical position, right alignment, OCR confidence, and
company/address hints. It is not a variant of the rule order: it never picks
"the last keyword line". Every score is recorded in run diagnostics.

Run `sroie_val_candidate_tess540_20261212` used the same 62 validation
documents, manifest, tesseract build, and 200 dpi settings as the rule_based
run. The rule_based baseline was not changed.

| Field | rule_based acc | candidate acc | rule_based F1 | candidate F1 |
|---|---|---|---|---|
| supplier_name | 0.3065 | 0.3387 | 0.3115 | 0.3443 |
| supplier_address | 0.1935 | 0.1774 | 0.2143 | 0.2000 |
| document_date | 0.6613 | 0.6613 | 0.7455 | 0.7455 |
| total | 0.4194 | 0.4677 | 0.4483 | 0.4715 |

Document exact match is **3/62 for both** backends. The paired document-level
bootstrap difference is 0.0000 (95% CI [0.0000, 0.0000]); McNemar has no
discordant documents, so its p-value is undefined. This is not evidence that
the candidate backend is better or worse at the document level; on this small
split it changes some field-level outcomes without changing any document's
all-fields-correct status.

### Field-level paired comparison

Document exact match is a blunt instrument, so the two runs are also
compared per field with a document-clustered bootstrap (2000 resamples,
seed 20261212). Whole documents are resampled; fields of one document are
dependent and never split. Differences are `rule_based - candidate`.

| field | accuracy diff | 95% CI | McNemar p (discordant) | coverage diff |
|---|---|---|---|---|
| supplier_name | -0.0323 | [-0.0806, 0.0000] | 0.500 (2) | 0.0000 |
| supplier_address | +0.0161 | [0.0000, 0.0484] | 1.000 (1) | +0.0323 |
| document_date | 0.0000 | [0.0000, 0.0000] | undefined (0) | 0.0000 |
| total | -0.0484 | [-0.1452, 0.0323] | 0.453 (7) | -0.1129 |

The largest accuracy difference is the total field, and its interval crosses
zero. Every field has fewer than 10 discordant documents, so all tests are
underpowered; `document_date` has none, so McNemar is undefined there. The
total-field coverage difference is the only interval that excludes zero
(-0.1129, 95% CI [-0.1935, -0.0484]): the candidate produced more total
values, which is a coverage change, not an accuracy improvement.

Artifacts: `reports/field_comparison_v1/{field_comparison.json,
FIELD_COMPARISON.md}`. Reproduce with:

```bash
python scripts/compare_fields.py \
    --run-a experiments/runs/sroie_val_rule_based_tess540 --label-a rule_based \
    --run-b experiments/runs/sroie_val_candidate_tess540 --label-b candidate \
    --out-dir reports/field_comparison_v1
```

Artifacts: `experiments/runs/sroie_val_candidate_tess540/` (local) and
`reports/validation_candidate/{REPORT.md, ARTIFACTS.sha256}`. The paired
document-level comparison is `reports/comparison_candidate_v1/{COMPARISON.md,
comparison.json}`, generated by:

```bash
python scripts/compare_runs.py \
    --run-a experiments/runs/sroie_val_rule_based_tess540 --label-a rule_based \
    --run-b experiments/runs/sroie_val_candidate_tess540 --label-b candidate \
    --out-dir reports/comparison_candidate_v1
```

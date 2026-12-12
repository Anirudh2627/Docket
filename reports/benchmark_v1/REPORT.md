# Docket benchmark v1 — SROIE, sealed test split

Date: 2026-10-18. Everything below was produced by running this repository's
code; commands to reproduce are at the end. The `test` split (93 documents)
was opened **once**, for this report, after model, thresholds, and policies
were frozen on train/calibration/validation.

**Artifact status (updated 2026-12-12):** the historical run configs and
predictions are **not in the repository**, so the numbers in this report are
historical and cannot be regenerated from committed artifacts. The split
manifest is now committed and verified: seed 42, 621 documents, assignment
hash `613599c19523ba64e4a8cfd60079cb85190ac8cbcbf53705a2f63520abcfadc2`
(see `experiments/splits/README.md`). New runs write six artifacts and are
reported by `scripts/generate_report.py`; this file is not yet generated from
those artifacts. A fully artifact-backed validation run (not test) is
reported in `reports/validation_tess540/REPORT.md`.

## TL;DR

- A deterministic OCR+rules baseline on real scanned receipts reaches
  **3/93 document exact match** and 0.18–0.75 field accuracy. Most errors
  are OCR character noise and wrong-line amount selection.
- Business validation + a trained reliability risk score + threshold routing
  lift **accepted-field precision from ~0.49 (naive baselines) to 0.925**
  at the frozen 95%-target policy — but document-level auto-approval
  coverage stays ~0: at high precision bars, this baseline automates fields,
  not documents.
- **Answer to the research question at this stage:** at a 95% field-precision
  bar, automation covers ~29% of produced field values (97/336 accepted
  incl. unannotated) with 92.5% realized precision; at the document level,
  ~0%. The extraction backend, not the routing stack, is the bottleneck.
- A stronger VLM backend is implemented and unit-verified but was **not
  executed** for this report (no GPU / 1 GB-RAM sandbox — measured); its
  comparison row below is marked *pending*, with ready-to-run commands.
  No numbers were invented for it.

## Setup

| Item | Value |
|---|---|
| Dataset | SROIE (ICDAR-2019), mirror `zzzDavid/ICDAR-2019-SROIE`, 626 records |
| Split manifest | `sroie_v1` committed and hash-verified: seed 42, 60/15/10/15, 5 duplicate scans excluded, assignment_hash `613599c19523ba64e4a8cfd60079cb85190ac8cbcbf53705a2f63520abcfadc2` |
| Test split | 93 documents, sealed until this run |
| Extraction | `rule_based` v0.1.0 + tesseract 5.3.0 (psm 3, eng), pypdfium2 render 200 dpi (images pass through) |
| Reliability model | `reports/reliability_v1/model.json` — logistic, trained on train (1258 rows), T=0.95 on calibration (304), **frozen** |
| Routing policies | `configs/routing/sroie_rulebased_p95.json` (primary) and `_p85.json`, thresholds selected on calibration only |
| Environment | Linux sandbox, CPU, ~1 GB RAM (measured); full run wall times below |

## 1–5. Approach comparison (test split, 93 docs, identical documents)

| # | Approach | Field acc (name/addr/date/total) | Doc EM | Accepted-field precision | Doc auto-cov | Approved-doc error rate |
|---|---|---|---|---|---|---|
| 1 | Baseline extraction (rule_based) | 0.333 / 0.183 / 0.753 / 0.366 | 3/93 | — (no acceptance) | — | — |
| 2 | Stronger backend (VLM `vlm_json`) | *pending GPU run — commands in docs/colab.md; not fabricated* | | | | |
| 3 | Baseline + validation (accept-if-validated) | same values as (1); validation gates, never edits | 3/93 | 0.492 | 0.634 | 0.949 |
| 3b | accept-everything baseline | same | 3/93 | 0.484 | 1.000 | 0.968 |
| 4 | Confidence routing, p95 policy (frozen) | — | — | **0.925** (86/93 scoreable accepted) | 0.000 | n/a |
| 4b | Confidence routing, p85 policy | — | — | 0.907 | 0.000 (strict) / 0.011 (business gating, 1 doc, 1 dirty) | 1.000 (n=1) |
| 5 | Fine-tuned extraction | not implemented — deferred with plan (docs/colab.md); non-blocking by design | | | | |

Denominators: accepted-field precision counts accepted fields with scoreable
GT outcomes (p95: 93 = 86 correct + 7 incorrect; 4 accepted fields had no GT
annotation and are excluded, never counted as correct). Approved-doc error
rate counts auto-approved documents (p95: zero approved → n/a, not 0%).
Review rate at p95: 1.000 of documents; retry rate 0.000 (no retry floor in
the frozen policies); pipeline failures 0/93.

## Extraction detail (approach 1/3, test split)

| Field | n | correct | incorrect | missed | coverage | precision |
|---|---|---|---|---|---|---|
| supplier_name | 93 | 31 | 62 | 0 | 1.000 | 0.333 |
| supplier_address | 93 | 17 | 55 | 21 | 0.774 | 0.236 |
| document_date | 93 | 70 | 5 | 18 | 0.806 | 0.933 |
| total | 93 | 34 | 40 | 19 | 0.796 | 0.459 |

All misses are `not_extracted` (no candidate found in OCR text). Date
precision 0.933 — when a date is found it is almost always right; totals are
the coin-flip that motivates routing. Validation layer: arithmetic identity
(subtotal+tax+…) is rarely checkable on SROIE (only `total` is annotated), so
its main test-split effect is status promotion feeding the accept-if-validated
baseline; on CORD-shaped data it is exact (identity verified on real samples).

## Reliability model on test (frozen; 314 produced field values)

| Metric | test | validation (M5) |
|---|---|---|
| Brier | **0.1696** | 0.1704 |
| ECE10 (equal-width, 10 bins) | **0.0689** | 0.0679 |
| precision @50% coverage | 0.726 | 0.692 |
| verdict (pre-registered rule ECE10<0.05) | risk score, **not** a calibrated probability | same |

Stability across splits is good; the calibration verdict does not change.
Baselines on the same rows (validation): OCR-confidence Brier 0.348,
fixed-rule 0.505 — the learned score is ~2× better and ranks materially
better (AP 0.80 vs 0.66).

## Latency & cost (measured, test split, sandbox CPU)

| Stage | mean ms | p95 ms |
|---|---|---|
| ingest | 3.2 | 8.4 |
| **ocr (tesseract)** | **3927** | **7304** |
| extract (rules) | 2.8 | 3.3 |
| validate | 0.1 | 0.1 |
| end-to-end per doc | ~4.0 s | ~7.4 s |

93-document run wall time: 6 m 09 s. Cost per document: **$0 API cost**
(local CPU); the honest resource figure is the latency above on a ~1 GB-RAM
Linux sandbox — a 16 GB Windows machine should be comparable or faster for
tesseract. VLM backends would change this picture entirely (minutes/doc on
CPU, ~seconds on T4) — unmeasured, not estimated here.

## Representative failures (real test-split documents)

1. **`sroie:012` — wrong-line total + OCR char noise in address.**
   `total`: predicted `24` vs GT `15.90` (the heuristic grabbed an
   item-line number; the true total line's keyword was likely OCR-damaged).
   `supplier_address`: pred `nq.113g & 115g, jalan setia gembilang u13/gg …
   40770` vs GT `no.113g … u13/bg … 40170` — **three single-character OCR
   errors** (`nq/no`, `gg/bg`, `7/1`) each independently fatal under exact
   match. This one document illustrates both dominant failure modes.
2. **`sroie:014` — missed date + wrong total.** GT date `22/12/2017` present
   on the receipt but no date-shaped token survived OCR (`not_extracted`);
   total pred `1.65` vs GT `32.70` (unit-price line selected).
3. **Aggregate pattern** (test): totals — 40 incorrect vs 34 correct,
   dominated by wrong-line selection on dense receipts and digit-level OCR
   errors; addresses — exact-match is brutal against multi-line GT plus OCR
   noise (55 incorrect); dates — the success story (70/93), consistent with
   routing auto-accepting mostly dates.
4. **GT-quality caveat** (observed on validation, applies to test too):
   SROIE GT contains transcription quirks (e.g. a legible "teo heng" scanned
   against GT "ted heng"), so measured text-field accuracy is a lower bound
   relative to perfect human transcription.

## Limitations / readiness statement

- **Not production-ready, and this report does not claim it.** One dataset
  (SROIE receipts), one document type, one OCR engine, English/Malay print,
  scanned quality; exact-match metrics with documented normalization.
- CORD evaluation not run (dataset not downloaded here); invoices not
  evaluated anywhere; **no calibration or accuracy claim transfers** to those
  domains (dataset-shift probes were limited to cross-split stability).
- The 95%-precision operating point automates ~0 documents: the honest
  conclusion is that routing recovers precision but cannot create it.
- Retry outcomes unmeasured (no stronger backend executable in-sandbox);
  line items not extracted by the baseline; currency never learned on SROIE
  (unannotated → routed to review, by design).
- Small-n uncertainty: 93 docs / 314 field rows ⇒ ±few points on every rate.

## Reproduce

```bash
pip install -e ".[dev,exp]"          # + system tesseract (README)
# data: git clone --depth 1 https://github.com/zzzDavid/ICDAR-2019-SROIE data/raw/sroie-mirror
python scripts/make_splits.py --config configs/splits/sroie_default.json \
    --root data/raw/sroie-mirror/data --out experiments/splits/sroie_v1.manifest.json
python scripts/run_evaluation.py --dataset sroie --root data/raw/sroie-mirror/data \
    --split-manifest experiments/splits/sroie_v1.manifest.json \
    --split test --allow-test-split --out-dir experiments/runs/sroie_test_rulebased_final
python scripts/evaluate_routing.py --manifest experiments/splits/sroie_v1.manifest.json \
    --split test --allow-test-split \
    --pred experiments/runs/sroie_test_rulebased_final/predictions.jsonl \
    --model reports/reliability_v1/model.json \
    --policy configs/routing/sroie_rulebased_p95.json \
    --approval-fields supplier_name,supplier_address,document_date,total \
    --out-dir reports/benchmark_v1/routing_test_p95
python scripts/train_estimator.py --manifest experiments/splits/sroie_v1.manifest.json \
    --eval-split test --allow-test-split --eval-only \
    --model reports/reliability_v1/model.json \
    --eval-pred experiments/runs/sroie_test_rulebased_final/predictions.jsonl \
    --out-dir reports/benchmark_v1/reliability_test
```

Artifacts in this directory: `routing_test_p95/` and `routing_test_p85/`
(routing summaries + decision logs) and `reliability_test/` (metrics only).
They do **not** contain run configs, predictions, plots, or environment
records. Those are required for new experiments (six files per run) and this
historical report cannot be rebuilt from what is committed.
Determinism spot-check: retraining the estimator on the same inputs
reproduced the frozen coefficients exactly (seeded sklearn, fixed data).

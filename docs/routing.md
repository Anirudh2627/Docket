# Routing engine (Milestone 6)

Policy-driven routing of extracted documents into four outcomes:
`AUTO_APPROVE`, `RETRY_WITH_STRONGER_MODEL`, `HUMAN_REVIEW`, `FAILED`.
Every decision writes machine-readable reasons; nothing is hard-coded to
claim "this confidence means correct".

## How a decision is made (`app/routing/policy.py`)

Per field:
- value produced and score ≥ field threshold → `approve`
- produced, score in `[retry_floor, threshold)` and retries remain → `retry`
- produced, below → `review` (reason carries the exact score/threshold)
- `extracted_invalid` → `invalid_value` (human eyes; never auto-accepted)
- required field without value → `missing_required`
- optional field without value → `not_produced` (neutral)

Per document:
- pipeline failed → `FAILED`
- **error-severity validation issues always block auto-approval** (mandatory
  gate; `retry_on_validation_error` can route to retry instead of review)
- warnings block only if listed in `blocking_warning_codes` (business choice)
- any gating-field review/retry/missing → `HUMAN_REVIEW` / `RETRY...`
- else → `AUTO_APPROVE`

Gating set: `approval_fields` (business decision — which fields matter),
always unioned with `required_fields`; default `None` = every produced field
gates. Boundary semantics: score == threshold approves (documented, tested).
Baselines run through the same code path with `scores=None`: threshold 0 =
accept-all, otherwise accept-only-`validated`.

## Threshold selection (calibration split only)

`scripts/select_thresholds.py` picks, per field, the lowest score threshold
whose accepted-precision on the **calibration** split meets the target
(grid 0.05–0.99, min 5 accepted). When no threshold reaches the target it
says `TARGET UNREACHABLE` in the policy file and keeps the most precise
operating point — an unreachable target is recorded as a finding, never
papered over. The `test` split is refused without `--allow-test-split`.

## Numeric validation gate (Sprint 6)

Money fields are promoted to `VALIDATED` only when the arithmetic check
succeeds and the field has no non-valid numeric finding. A total with no
subtotal stays `EXTRACTED` (`insufficient_evidence`), so baseline routing does
not accept it just because OCR detected it and evidence matched. Policies may
block warnings via `blocking_warning_codes`, e.g. `zero_total`,
`ambiguous_amount`, `arithmetic_unverified`, `negative_amount`,
`date_implausible`. See `docs/numeric_validation.md`. Development-only results
are in `reports/sprint6/README.md`; the Sprint 6 runs used only the 24-document
development subset.

## Results on SROIE validation (62 docs, real runs, 2026-10-16)

Two pre-registered operating points (targets fixed before looking at
validation), thresholds from calibration only:

| policy | doc auto-cov | accepted-field precision | approved-doc error rate | review |
|---|---|---|---|---|
| scored @95% target (strict) | 0.000 | **0.823** | n/a (nothing approved) | 1.000 |
| scored @95% (business gating¹) | 0.000 | 0.823 | n/a | 1.000 |
| scored @85% target (strict) | 0.016 | 0.829 | 0.000 (1 doc) | 0.984 |
| scored @85% (business gating) | 0.048 | 0.829 | 0.667 (3 docs) | 0.952 |
| baseline accept_validated | 0.742 | 0.481 | 0.913 | 0.258 |
| baseline accept_all | 1.000 | 0.467 | 0.935 | 0.000 |

¹ gating on the four SROIE-annotated fields (dataset field map = config
knowledge, not labels).

Denominators (they matter — field precision and document error rates are
different quantities): accepted-field precision counts accepted fields with
scoreable outcomes (n=62 @95%); approved-doc error rate counts auto-approved
documents (n=1 and n=3 @85%); full counts in `routing_summary.json`.

Calibration-side selections at the 95% target: date t=0.05 (prec 0.986,
n=72), total/supplier fields **TARGET UNREACHABLE**; pooled default t=0.64
(prec 0.987, n=79).

Threshold sweep (uniform t, gates on, validation):

| t | doc auto-cov | approved-doc err | field precision | fields accepted |
|---|---|---|---|---|
| 0.00 | 0.742 | 0.913 | 0.467 | 336 |
| 0.20 | 0.306 | 0.842 | 0.576 | 267 |
| 0.40 | 0.081 | 0.800 | 0.678 | 185 |
| 0.60 | 0.000 | — | 0.857 | 75 |
| 0.95 | 0.000 | — | 0.864 | 22 |

## What this actually answers

The research question — "at a specified minimum precision, how much can be
automated?" — for the M2 baseline on SROIE:

- **At 95% precision: essentially nothing at document level; only the date
  field is automatable** (~79% of produced dates accepted, realized
  precision 0.857 — itself below target on validation, see caveats).
- At 85%: a few percent of documents, ~83% realized field precision.
- Score-based routing beats both baselines on accepted-field precision by
  ~35 points, at the cost of coverage. The router works; **the extractor is
  the bottleneck.** The lever for M9 is a stronger backend (M4 VLM on GPU),
  not routing cleverness.

Caveats, plainly:
- n=62 documents / 214 produced fields — treat every number as ±few points.
- Realized validation precision (0.82–0.86) came in **below** calibration
  selections (0.85/0.95 targets): small-sample shift. This is exactly why
  thresholds live on calibration and the test split stays sealed.
- `approved-doc error rate` counts *any* scoreable field error (including
  fields the system never produced) while approval only requires
  `required_fields` present + gating produced-fields accepted. If the
  business needs every annotated field present, put them in
  `required_fields` — the knob exists and is tested.
- RETRY_WITH_STRONGER_MODEL is exercised in unit tests and reported as a
  rate (0 here: no retry floor in the selected policies), but no stronger
  backend was executable in the sandbox (M4 hardware limit), so retry
  *outcomes* are unmeasured. When a VLM backend runs, retried documents
  re-enter the same router.

## Evidence-gated routing (Sprint 4, 2026-12-15)

Evidence quality is now a routing input. Rules added to `app/routing/policy.py`:

- A field with status `needs_review` (an uncertain candidate value kept for
  audit) always gets field decision `review`, whatever its score is. A value
  is not accepted because JSON parsed, because the model sounded confident,
  or because the type check passed.
- `RoutingPolicy.require_evidence` (default `true`) makes grounded evidence
  (`evidence_found=True`) a gate for acceptance. Values with
  `evidence_found=false` or `null` (not checked) go to review. Explicit
  baseline policies can set `require_evidence=False` to keep the legacy
  status-only behaviour.
- Error-severity validation issues still block the whole document as before.

What is NOT claimed:
- `mean_token_logprob` is a raw generation signal from the VLM. It is not a
  calibrated correctness probability and is not used as a routing score.
- The existing reliability model was trained on `rule_based` SROIE calibration
  features. It is not calibrated for VLM outputs; applying it to VLM fields
  would be an untested transfer, not a validated probability. The Sprint 4
  dev-set routing comparison therefore uses no reliability model (scores
  absent): acceptance requires a validated value with grounded evidence.
- The 5-document synthetic dev evaluation is exploratory. It shows the
  mechanism works and how it behaves on invented receipts, not real-world
  accuracy.

## Field-level partial automation (2026-12-12)

Task: accept fields individually instead of waiting for a whole document.
The components stay separate: extractor, reliability estimator, business
validation, routing policy. Business configuration
(`configs/business/sroie_fields.json`) declares the expected fields, the
mandatory field (`total`), and the document approval gate (`total`) BEFORE
evaluation. None of this was inferred from validation outcomes.

The frozen policy (`configs/routing/sroie_crossfit_p95.json`) was selected
from CROSS-FITTED calibration scores (document-level 5-fold), target 0.95,
minimum 5 accepted values per field:

| field | threshold | cross-fitted cal precision | cal accepted | reachable |
|---|---|---|---|---|
| document_date | 0.05 | 0.972 | 72 | yes |
| supplier_name | 0.47 | 1.000 | 13 | yes |
| supplier_address | 0.40 | 0.750 | 4 | **no** |
| total | 0.62 | 0.750 | 16 | **no** |
| pooled default | 0.68 | 0.961 | 76 | yes |

Validation result (62 documents, 2000 document-level resamples, seed
20261212):

| metric | value | 95% CI | counts |
|---|---|---|---|
| accepted-field precision | 0.831 | [0.742, 0.912] | 59 / 71 accepted scoreable |
| coverage over produced values | 0.335 | [0.278, 0.402] | 71 / 212 produced |
| coverage over expected fields | 0.286 | [0.234, 0.347] | 71 / 248 GT-present |
| human-review rate (fields) | 0.665 | [0.597, 0.722] | 141 reviewed |
| rejection rate (fields) | 0.000 | [0.000, 0.000] | 0 invalid values |
| missing-field rate | 0.145 | [0.093, 0.206] | 36 missing expected |
| document completion | 0.871 | [0.774, 0.952] | 54 / 62 |
| mandatory-field satisfaction | 0.145 | [0.065, 0.242] | 9 / 62 |
| document auto-approval | 0.145 | [0.065, 0.242] | 9 documents |

Per field: name 0.750 precision (12 accepted), address 1.000 (2 accepted),
date 0.854 (48 accepted), total 0.778 (9 accepted). Missing counts are
largely address (12) and date (14): those were never produced, so no score
could accept them.

**The 95% accepted-field precision target was NOT demonstrated**: point
precision is 0.831 and the interval lower bound is 0.742, and no per-field
check passed either. Comparison with baselines: accept-everything gives
0.462 precision at full coverage and 0.871 document auto-approval;
accept-validated gives 0.480 precision at 0.962 coverage and 0.742 document
auto-approval. The frozen policy trades most of that coverage for a much
higher precision, but it does not reach the target.

Note the two coverage numbers answer different questions: 0.335 is the share
of values the pipeline PRODUCED that were auto-accepted; 0.286 is the share
of all expected (ground-truth-present) fields that were auto-accepted. The
gap comes from fields never produced at all. Document completion (0.871) is
about producing a total at all; mandatory satisfaction (0.145) additionally
requires that total to be accepted. Routing changes acceptance, not
extraction accuracy.

Artifacts: `reports/partial_automation_v1/{automation_metrics.json,
PARTIAL_AUTOMATION.md, decisions.jsonl}`. Reproduce with
`scripts/evaluate_partial_automation.py`, then render the report from the
JSON artifact with `scripts/render_partial_report.py`.

## Calibration-only selective evaluation (2026-12-12, superseded)

This earlier section selected thresholds from a calibrator fitted on the same
calibration labels. It is kept for provenance; the cross-fitted policy above
supersedes it.

A second evaluation uses the estimator that was fit on the calibration split
only (`reports/reliability_calibration_v1/model.json`). Thresholds are
selected by `scripts/select_thresholds.py` on the calibration split with a
fixed objective: the LOWEST threshold whose accepted-field precision on
calibration reaches 0.95, with at least 5 accepted values. If no threshold
reaches the target, that field is flagged `TARGET UNREACHABLE` and keeps its
most precise operating point. The policy is written to
`configs/routing/sroie_rulebased_calonly_p95.json` and frozen before the
validation split is scored. The evaluator refuses a policy that was not
selected on calibration, or whose recorded model hash differs.

Selected thresholds (calibration only, 306 produced values):

| field | threshold | cal precision | cal accepted | target reachable |
|---|---|---|---|---|
| document_date | 0.05 | 0.972 | 72 | yes |
| supplier_name | 0.43 | 1.000 | 13 | yes |
| supplier_address | 0.48 | 1.000 | 1 | **no** |
| total | 0.61 | 0.818 | 22 | **no** |
| pooled default | 0.88 | 0.959 | 74 | yes |

Validation result (62 documents, 2000 document-level resamples, seed
20261212), gating on the four annotated fields:

| metric | value | 95% CI |
|---|---|---|
| accepted-field precision | 0.800 | [0.714, 0.882] |
| field automation coverage | 0.302 | [0.250, 0.363] |
| field review rate | 0.659 | [0.593, 0.716] |
| field rejection rate (invalid/missing) | 0.036 | [0.013, 0.065] |
| document auto-approval coverage | 0.000 | [0.000, 0.000] |
| document review rate | 1.000 | [1.000, 1.000] |

Per field: date 0.854 precision (48 accepted, CI [0.745, 0.955]); name 0.692
(13 accepted, CI [0.417, 0.929]); total 0.714 (14 accepted, CI [0.429,
0.929]); address accepted nothing (threshold 0.48, calibrated on n=1).

**The 95% accepted-field precision target was NOT demonstrated.** Point
precision is 0.800 and the interval lower bound is 0.714, both below 0.95.
The target could only be demonstrated with a point estimate AND an interval
lower bound at or above 0.95 with at least 30 accepted fields. The earlier
strict policy reached 0.855 point precision on this split, still short of
the target and with 0.250 field coverage.

Comparison (validation, same 62 documents):

| policy | doc auto | doc review | accepted precision | field coverage | accepted n |
|---|---|---|---|---|---|
| calibration-only policy | 0.000 | 1.000 | 0.800 | 0.302 | 75 |
| accept_validated (current gate) | 0.742 | 0.258 | 0.480 | 0.823 | 204 |
| accept_all | 1.000 | 0.000 | 0.462 | 0.855 | 212 |
| previous p95 policy, new model (reference) | 0.016 | 0.984 | 0.855 | 0.250 | 62 |

Zero documents are auto-approved under the strict four-field gate because at
least one gating field always falls below its threshold. That is a routing
outcome, not an extraction improvement. A business-gating variant (only
`total` gates approval) is reported in `routing_evaluation.json` as
`selected_total_gates`; it uses the same thresholds and changes only which
fields block document approval.

Caveats:
- Calibration support is thin for two fields: address threshold rests on ONE
  accepted calibration value and the target was unreachable for address and
  total, so those thresholds are not defensible 95% choices. They are
  recorded as findings, not as successes.
- Validation realized precision (0.800) is below calibration selections
  again — the same small-sample shift seen before. This is why the test
  split stays sealed.
- Routing does not change extraction. It decides which produced values are
  accepted; the extractor's accuracy is unchanged.

## Reproduce

```bash
python scripts/select_thresholds.py \
    --manifest experiments/splits/sroie_v1.manifest.json --split calibration \
    --pred experiments/runs/sroie_cal_rule_based_tess540/predictions.jsonl \
    --model reports/reliability_calibration_v1/model.json --target-precision 0.95 \
    --out configs/routing/sroie_rulebased_calonly_p95.json

python scripts/evaluate_selective_routing.py \
    --manifest experiments/splits/sroie_v1.manifest.json --split validation \
    --calib-pred experiments/runs/sroie_cal_rule_based_tess540/predictions.jsonl \
    --pred experiments/runs/sroie_val_rule_based_tess540/predictions.jsonl \
    --model reports/reliability_calibration_v1/model.json \
    --policy configs/routing/sroie_rulebased_calonly_p95.json \
    --previous-policy configs/routing/sroie_rulebased_p95.json \
    --out-dir reports/selective_routing_v1

# earlier (historical) policy selection, kept unchanged:
python scripts/select_thresholds.py \
    --manifest experiments/splits/sroie_v1.manifest.json --split calibration \
    --pred experiments/runs/sroie_cal_rulebased_v1/predictions.jsonl \
    --model reports/reliability_v1/model.json --target-precision 0.95 \
    --out configs/routing/sroie_rulebased_p95.json

python scripts/evaluate_routing.py \
    --manifest experiments/splits/sroie_v1.manifest.json --split validation \
    --pred experiments/runs/sroie_val_rulebased_v2/predictions.jsonl \
    --model reports/reliability_v1/model.json \
    --policy configs/routing/sroie_rulebased_p95.json \
    --approval-fields supplier_name,supplier_address,document_date,total \
    --out-dir reports/routing_v1
```

Outputs: `decisions.jsonl` (per-document audit: decision, reasons, per-field
decisions/scores/outcomes), `routing_summary.json` (all metrics +
denominators + sweep), `routing_coverage_risk.png` (written locally when
matplotlib is installed; not committed).

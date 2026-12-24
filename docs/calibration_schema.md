# Field-level calibration contract (Sprint 8, Milestone 1)

Version: `docket-field-calibration/1.0`
Machine-readable file: `configs/calibration/cord_field_calibration_v1.json`
Python loader and guards: `app/calibration/schema.py`

This milestone defines the contract only. It builds no rows, no manifest and
no model. No CORD inference was run.

## What one row is

One row is one field slot: `(document_id, extraction_run_id, field)`.

The row exists whether or not the run produced a value. Difficult and
excluded slots stay in the dataset with `estimator_eligible = false` and an
`exclusion_reason`, so every denominator can be reconstructed.

## Two separate targets

| Target | Meaning |
|---|---|
| `label_value_correct` | 1 when the produced value matches documented ground truth, 0 when a value was produced and differs, null when there is nothing to score. |
| `label_automation_safe` | 1 only when the value is correct **and** passes extraction/validation eligibility. |

`label_automation_safe` is 1 when all of these hold:

1. `label_value_correct` is 1.
2. Field status is `extracted` or `validated` (a typed value exists).
3. The document has no error-severity validation issue.
4. The field does not carry `field_assignment_mismatch`.

It is 0 when a candidate value exists but cannot be automated: an incorrect
value, `extracted_invalid`, `needs_review`, a document error issue, or a
misassigned field.

It is null when there is no candidate value (`missing`, `unreadable`) or no
correctness label.

### Evidence grounding is not part of the estimator target

The estimator does not enforce evidence grounding. `evidence_found` and the
evidence-quality issue codes are separate features, so the model can learn
from them. They are not label conditions.

Routing still requires grounded evidence as an independent, mandatory gate.
A value with `evidence_found = null` or `false` goes to human review, whatever
its reliability score is. A model score can never override that gate, and no
feature can bypass it.

Score thresholds and policy warning choices are evaluation-only choices. They
are not part of this label.

Never treat OCR confidence as a correctness probability. `ocr_conf` is a
feature, not a label.

## Routing gate stays independent

`RoutingPolicy.require_evidence` defaults to `True`. A produced field is
approved only when `evidence_found is True`, or when an authoritative human
review record accepted it. The estimator cannot grant that approval.

The contract keeps the two jobs apart:

- the estimator predicts correctness from serving-time evidence features;
- routing refuses every ungrounded value, no matter what score it has.

`tests/unit/test_calibration_schema.py` checks this pairing: a correct value
with unchecked evidence gets a positive estimator target and still routes to
human review.

## Column roles

| Group | Columns | In features? |
|---|---|---|
| Provenance / grouping | `document_id`, `extraction_run_id`, `extraction_version`, `backend`, `split` | No. `backend` and `split` are grouping keys for reporting only. |
| Serving-time features | `ocr_conf`, `status`, `field_issue_codes`, `doc_issue_codes`, `doc_error_issue_count`, `raw_len`, `evidence_found`, `source_type`, `preprocess_applied`, `field` | Yes, through the allowlist. |
| Labels | `label_value_correct`, `label_automation_safe` | No. |
| Evaluation only | `outcome`, `miss_reason`, `skip_reason`, `gt_*`, `pred_*`, `evidence_source_text`, `comparison_policy`, `routing_decision` | No. |
| Exclusion metadata | `estimator_eligible`, `exclusion_reason`, `has_value_correct_label`, `has_automation_safe_label` | No. |

The model never sees document IDs, run IDs, ground-truth values, raw
prediction values, evidence source text or outcome labels. It sees only the
serving-time feature allowlist.

`field` appears in two roles on purpose: it is a grouping column and the source
of the `f_<field>` one-hot features. It is the only provenance column with a
feature role.

## Label-generation rules

| Slot condition | `label_value_correct` | `estimator_eligible` | `exclusion_reason` |
|---|---|---|---|
| Correct prediction | 1 | true | – |
| Incorrect prediction | 0 | true | – |
| False positive (GT absent, value produced) | 0 | true | – |
| Missing (no value produced) | null | false | `no_produced_value` |
| Unreadable | null | false | `no_produced_value` |
| Extracted-invalid | null | false | `no_typed_value` |
| Missed (GT present, nothing produced) | null | false | `no_produced_value` |
| Correct-absent (GT absent, nothing produced) | null | false | `no_produced_value` |
| Unsupported VLM prediction | Label from GT, same as any produced value | true | – |
| Needs review with a value | Label from GT | true | – |
| Ambiguous or unparseable GT | null | false | `gt_unparseable` |
| Skipped field or `line_items` | null | false | `field_not_scored` |
| Unknown outcome | null | false | `invalid_outcome` |

An unsupported VLM prediction is labelled by ground truth, like any produced
value. It is reported in the evidence-unsupported subgroup. Image-only VLM
output (`evidence_found = null`) is reported in the evidence-unchecked
subgroup. Neither subgroup is excluded, and evidence state is not part of
`label_automation_safe`.

`extracted_invalid` keeps its raw text in the row and keeps
`label_value_correct = null`, because no typed value exists to accept. Its
`label_automation_safe` is always 0, even when the rejected raw text matches
ground truth. Textual agreement stays visible in the evaluation-only
`pred_raw` and `gt_raw` columns, so textual correctness and automation
eligibility stay distinct.

`line_items` stays out of the labels until a fair matcher exists.

## Tri-state evidence

`evidence_found` has three values and three flags:

| `evidence_found` | `evidence_grounded` | `evidence_unsupported` | `evidence_unchecked` |
|---|---|---|---|
| `true` | 1 | 0 | 0 |
| `false` | 0 | 1 | 0 |
| `null` | 0 | 0 | 1 |

Exactly one flag is 1. Null means "not checked". Null is never grounded.

## Feature allowlist

35 features: 12 shared with the SROIE model, plus CORD evidence, source,
preprocessing and issue features.

Shared with SROIE, same meaning: `ocr_conf`, `has_conf`, `status_validated`,
`field_ambiguous`, `doc_arith_error`, `doc_issue_count`, `raw_len`,
`is_money`, and the `f_<field>` one-hots.

New: `status_extracted`, `status_needs_review`, `doc_error_issue_count`,
`evidence_grounded`, `evidence_unsupported`, `evidence_unchecked`,
`source_ocr`, `source_deterministic`, `source_vlm`, `source_ocr_assisted_vlm`,
`preprocess_applied`, `ocr_vlm_conflict`, `field_assignment_mismatch`,
`vlm_only_unverified`, `ocr_preprocess_unconfirmed`.

`backend` is a subgroup key, not a feature, in this version. A later milestone
can add backend one-hots to a model; the contract does not assume them.

The full ordered list and each definition live in the JSON file. The Python
module loads them and fails at import if an allowlisted feature has no
definition or if the allowlist overlaps the forbidden list.

## Leakage contract

`build_features_v2(serving)` reads serving-time columns only. It fails closed:

- a forbidden column raises `LeakageError`;
- an unknown column raises `LeakageError`;
- an unknown `field` or `status` value raises `ValueError`.

Nothing is silently dropped. `evidence_found` must be `True`, `False` or
`None`; a numeric stand-in is rejected, so `0` cannot smuggle in as grounded.

Regression tests in `tests/unit/test_calibration_schema.py` cover:

- ground-truth columns cannot enter feature construction;
- outcome and label columns cannot enter feature construction;
- document/run identifiers cannot enter feature construction;
- raw prediction and evidence source text cannot enter feature construction;
- tri-state evidence is encoded without treating null as grounded;
- the old SROIE feature definitions in `app/calibration/features.py` are
  unchanged, and shared feature names keep the same values.

## Serving metadata mapping (Sprint 8, Milestone 2)

Persisted prediction records now carry `inference.serving`, built by
`app/evaluation/serving_metadata.py` with version
`docket-serving-metadata/1.0`. It is a prediction-only projection: no ground
truth, outcome, label or evidence text.

| Feature | Source in the serving block | Reconstructable? |
|---|---|---|
| `ocr_conf` | `fields.<f>.ocr_confidence` | Yes when the OCR engine gives a confidence; `-1`/`has_conf=0` when it does not. |
| `has_conf` | `fields.<f>.has_ocr_confidence` | Yes. |
| `status_validated` | `fields.<f>.status` | Yes. |
| `status_extracted` | `fields.<f>.status` | Yes. |
| `status_needs_review` | `fields.<f>.status` | Yes. |
| `field_ambiguous` | `fields.<f>.issue_codes` | Yes. |
| `doc_arith_error` | `validation.issue_codes` | Yes. |
| `doc_issue_count` | `validation.issue_codes` (distinct) | Yes. |
| `doc_error_issue_count` | `validation.error_count` | Yes. |
| `raw_len` | `fields.<f>.raw_len` | Yes. The text itself is not stored. |
| `is_money` | Schema constant + field name | Yes. |
| `evidence_grounded` | `fields.<f>.evidence_found is true` | Yes. |
| `evidence_unsupported` | `fields.<f>.evidence_found is false` | Yes. |
| `evidence_unchecked` | `fields.<f>.evidence_found is null` | Yes. Also exposed as `evidence_checked`. |
| `source_ocr` | `fields.<f>.source_type` | Yes. |
| `source_deterministic` | `fields.<f>.source_type` | Yes. |
| `source_vlm` | `fields.<f>.source_type` | Yes. |
| `source_ocr_assisted_vlm` | `fields.<f>.source_type` | Yes. |
| `preprocess_applied` | `preprocess.selected_candidates` | Yes for backends that record candidate selection (`ocr`, `ocr_preprocess`, `deterministic`, `fusion`). Null for image-only VLM runs. |
| `ocr_vlm_conflict` | `fields.<f>.issue_codes` | Yes. |
| `field_assignment_mismatch` | `fields.<f>.issue_codes` | Yes. |
| `vlm_only_unverified` | `fields.<f>.issue_codes` | Yes. |
| `ocr_preprocess_unconfirmed` | `fields.<f>.issue_codes` | Yes. |
| `f_<field>` (12) | Field name | Yes. |

Extra serving fields that are not model features: backend name and version,
OCR engine and line counts, fusion counts, `review_reason` per field,
`alternatives_count`, and preprocessing corroboration booleans.

### Caveats and gaps

- `preprocess_applied` is null when the backend records no selected candidate.
  It is not guessed. Image-only VLM runs have no OCR preprocessing.
- A missing OCR confidence is real missingness, not low confidence. It stays
  `ocr_conf = -1` with `has_conf = 0`.
- `alternatives_count` counts preserved candidates. It is not evidence that
  any alternative is correct.
- Evidence source text and prediction values are never copied into the
  serving block. They stay in the evaluation-only sections.
- `backend` is still a grouping column, not a feature.

### Legacy records

`serving_metadata_from_record()` reads `inference.serving`. A record written
before this version has no block, so it returns `available: false` with a
reason and the missing key. `serving_feature_inputs()` raises `ValueError` for
such a record, so a caller cannot silently treat absent metadata as a value.

### Compatibility

- Old prediction records and old API responses still parse. The new block is
  additive.
- The API store already persists the whole `ExtractedDocument`, including
  `metadata.extra` and full evidence. It needed no format change.
- Extraction decisions, routing policy and calibration targets are unchanged.
  The only extractor change is recording the selected OCR candidate in
  `metadata.extra`; nothing reads it to make a decision.

## Minimum reporting floors

Report these counts for every slice: field-row counts, distinct document
counts, positive and negative label counts, positive and negative document
counts.

| Scope | Eligible rows | Documents | Positive labels | Negative labels |
|---|---|---|---|---|
| Overall | 100 | 30 | 20 | 20 |
| Field or backend subgroup | 30 | 20 | 10 | 10 |

`check_reporting_sufficiency()` compares counts against these floors.

These floors permit reporting only. They do not establish statistical power
or calibration. The pre-registered calibration bar stays ECE10 < 0.05 on
clean data, with the sample floor met.

## Compatibility

- The frozen CORD manifest is unchanged.
- Existing SROIE models and reports are unchanged. `app/calibration/features.py`
  keeps its definitions; the new module does not import or replace it.
- Extraction architecture and routing behavior are unchanged.
- The Sprint 8 experiment later implemented this contract: the versioned split
  manifest, frozen model/config, metrics and plots live under `reports/sprint8/`;
  generated dataset rows live under gitignored `data/sprint8/`. The schema file
  and the original SROIE artifacts are unchanged.

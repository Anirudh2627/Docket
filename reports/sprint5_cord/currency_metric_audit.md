# Currency and denominator audit (Task 6)

## Sprint 4 report

Sprint 4 reported, for OCR-only on the five synthetic receipts:

- field accuracy `1.000`;
- accepted-field precision `0.935`;
- two currency mismatches (`RM` printed, ground truth `null`, prediction `MYR`).

## Findings

1. **Different denominators were used.**
   - `field_accuracy_overall` divided correct predictions by GT-present slots
     only. It excluded GT-null slots entirely, including the two currency
     false positives.
   - `accepted_field_precision` divided correct accepted fields by all accepted
     fields, including accepted values on GT-null slots.
   - Both numbers were arithmetically correct for their own definitions, but
     they described different populations. The headline `1.000` hid two
     false positives.

2. **Currency normalization was not inconsistent.**
   - `normalize_currency("RM")` correctly returns `MYR`.
   - The synthetic ground truth deliberately leaves `currency` null even when
     `RM` is printed. That is a dataset convention, not a parser bug.
   - The rule-based extractor derives `MYR` from the printed `RM` token; the
     evaluator correctly counts that as a false positive against the null GT.

3. **Null ground truth was handled correctly in the outcome taxonomy, but not
   in the headline denominator.**
   - `not_printed` (no prediction, GT null) and `false_positive` (prediction,
     GT null) are distinct outcomes.
   - The old field accuracy ignored both GT-null outcomes; the corrected
     all-slot accuracy counts `not_printed` as correct and `false_positive` as
     wrong.

4. **Accepted fields included fields outside the old accuracy denominator.**
   - The two accepted currency values were in the precision denominator but
     not in the field-accuracy denominator. This is the same denominator
     mismatch, not a separate bug.

## Fix

- `scripts/eval_dev_set.py` now reports:
  - `field_accuracy_overall` = `(correct + correct_absent) / all annotated slots`;
  - `field_accuracy_present_only` = the old Sprint 4 convention, kept for
    comparison and clearly labelled;
  - `field_precision_overall` = `correct / (GT-present + false-positive)`;
  - explicit denominators in `field_denominators`.
- Regression tests: `tests/unit/test_eval_dev_set_metrics.py`.
- CORD: `currency` is **not** in `annotated_fields` because CORD does not
  annotate currency per document. The adapter keeps `IDR` as a documented
  dataset-level hint (`metadata.extra["dataset_level_currency"]`), but
  evaluation skips it. This avoids inventing per-document ground truth.
- Regression tests: `tests/unit/test_cord_adapter.py`.

## Re-run of the synthetic OCR-only baseline

Command:

```bash
python scripts/eval_dev_set.py --extractor rule_based \
  --out artifacts/sprint5_metric_audit/rule_based
```

Result (synthetic, unchanged inputs):

| Metric | Value |
|---|---|
| Exact documents | 3/5 |
| Field accuracy, all annotated slots | **0.950** |
| Field accuracy, GT-present only (old) | 1.000 |
| Field precision, all produced values | 0.935 |
| Hallucination rate | 0.182 (2/11) |
| Missing-field rate | 0.000 (0/29) |
| Accepted fields | 31 (29 correct, 2 wrong) |
| Accepted-field precision | 0.935 |

The two wrong accepted fields are the currency false positives. The corrected
all-slot accuracy and accepted precision now agree on the same errors.

## What was not changed

- Ground truth was not edited.
- `normalize_currency` was not changed for this issue.
- Sprint 4 artifacts under `reports/sprint4_evidence_grounding/` were not
  modified.

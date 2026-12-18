# Field-level error analysis

This analysis uses the pre-registered development subset (24 official-train
documents). The held-out `eval` results are summarised in `README.md` and
`runs/eval_*/summary.json`; this file identifies failure modes, not tuned
exceptions. Document IDs are CORD local IDs; no private data is reproduced.

## 1. OCR recognition errors (OCR-only)

Tesseract `eng` (the only installed language data) returned **0 text lines on
6/24 development documents** and very few lines on several others. CORD
receipts are photographs with patterned backgrounds and low-contrast thermal
print, which the current OCR path does not preprocess.

Examples:

| Document | Field | Observation |
|---|---|---|
| `cord:cord_train_s0_00000` | `total`, `subtotal`, `tax` | OCR returned 0 lines; all GT values (`1,591,600`, `1,346,000`, `144,695`) were missed. |
| `cord:cord_train_s0_00008` | `total` | OCR ran but did not yield a parseable total; GT `36.000` missed. |
| `cord:cord_train_s0_00033` | `total`, `subtotal` | GT `10,200` missed for both fields. |
| `cord:cord_train_s0_00150` | `subtotal` | GT annotation is a list (`["20,000", "20,000"]`); adapter marks it GT-unparseable. |

On the held-out `eval` subset, OCR-only produced 6 field values in total
across 30 documents (52/58 GT-present fields missed). The field-level results
show the same failure: total recall is 2/30, while `correct_absent` dominates
the field accuracy because most CORD documents do not have
service/discount annotations. The full validation OCR-only supplement (100
documents) has 6/100 exact documents and total recall 8/100, so the subset
result is consistent with the full split.

## 2. VLM semantic/schema errors (image-only and OCR-assisted)

Both SmolVLM-500M approaches frequently returned a **CORD-style `menu`
object** instead of Docket's requested eight-field JSON schema, even though
the prompt lists the exact keys. This is a schema-adherence failure, not a
parser bug.

Development subset (24 documents):

- **Image-only:** 5/24 pipeline failures. Failure reasons were
  `VlmOutputParseError:unbalanced_json_possibly_truncated` (5/5) with raw
  prefixes starting with `{"menu": [...]`.
- **OCR-assisted:** 5/24 pipeline failures: 4 truncated `menu` JSON and 1
  invalid JSON (`Expecting ',' delimiter`, raw prefix `{"menu": {...`).
- The remaining 19/24 documents per approach completed with all Docket fields
  `MISSING`; only one image-only document (`cord:cord_train_s0_00175`)
  produced Docket fields: `subtotal = 25,000` (GT null, false positive) and
  `total = 32,000` (GT `18,000`, incorrect).
- The pattern is consistent with possible CORD-format exposure during model
  training, but that is a hypothesis. What is verified is that the pretrained
  model did not follow the Docket schema on these receipts.

Concrete failures:

| Document | Approach | Failure / observation |
|---|---|---|
| `cord:cord_train_s0_00000` | image-only and OCR-assisted | Output starts with `{"menu": [{"nm": "Nasi Campur Bali", ...` and is truncated at 256 new tokens. |
| `cord:cord_train_s0_00016` | OCR-assisted | Invalid JSON starting with `{"menu": {"nm": "TICKET CP"...`; pipeline failed at extract. |
| `cord:cord_train_s0_00175` | image-only | Produced `subtotal` false positive and wrong `total`; not schema-valid. |

Held-out `eval` subset (30 documents):

- Image-only: 2/30 pipeline failures, both truncated `menu` JSON
  (`cord:cord_valid_s0_00026`, `cord:cord_valid_s0_00093`). 28 completed; 9
  produced fields (including unannotated fields). Scored outcomes: correct
  `total` on `cord:cord_valid_s0_00066` (`7.000`), `cord:cord_valid_s0_00076`
  (`99.000`), `cord:cord_valid_s0_00096` (`12.750`); wrong `subtotal` on
  `cord:cord_valid_s0_00063` (`43.636` vs `51,636`); false-positive
  `subtotal`/`tax` on `cord:cord_valid_s0_00066` (`7.000` each); false-positive
  `subtotal` on `cord:cord_valid_s0_00076` (`99.000`).
- OCR-assisted: 2/30 pipeline failures, same two truncated `menu` JSONs. Only
  `cord:cord_valid_s0_00063` produced Docket fields: `subtotal = 51.686` vs
  `51,636` (incorrect), `tax = 5.164` and `total = 56,800` (correct) — all
  `needs_review` because `evidence_found=False`, except `supplier_name`
  (`evidence_found=True`, unannotated). No value was accepted.

## 3. Evidence and field-assignment errors

- When the rule-based extractor did produce a value, `evidence_found=True`
  meant the value was found in the OCR text. It did **not** mean the OCR text
  was correct.
- Example: `cord:cord_valid_s0_00006` (`eval` subset) — OCR-only approved
  `total = 123,00` against GT `123,000`. The value matched the OCR line, so
  evidence grounding passed, but OCR recognition was wrong.
- Example: `cord:cord_valid_s0_00090` (`eval` subset) — OCR-only approved
  `total = 00` against GT `70000.00`; the document was auto-approved.
- Example: `cord:cord_valid_s0_00063` (`eval` subset) — OCR-assisted VLM
  returned `subtotal = 51.686` instead of `51,636`; OCR grounding correctly
  flagged it unsupported (`evidence_found=False`), so it stayed in review.
- These are incorrect field assignments / OCR recognition errors, not
  evidence-grounding bugs. They show why evidence-gated automation still needs
  a calibrated correctness signal or OCR quality control.

## 4. Routing mistakes

On the held-out `eval` subset, OCR-only auto-approved 4 documents; 3 of those
4 had at least one wrong or missed field (auto-approved document error rate
0.75). The evidence gate accepted values that were grounded in OCR text but
numerically wrong. On the full 100-document validation OCR-only supplement,
14 documents were auto-approved and 9/14 had an error (0.6429). No VLM document
was auto-approved because no VLM field passed the evidence/validation gates.

## 5. Layout and performance failures

- Large CORD images (e.g. `cord:cord_train_s0_00066`, 2304x4096) dominate
  latency; one image-only run reached 22.4 s P95 and OCR-assisted 35.5 s P95 on
  the development subset.
- CORD includes laid-out receipts with multi-line menus, submenus (`sub_*`),
  discounts (`discountprice`), and payment lines (`cashprice`, `changeprice`).
  Docket currently maps only the money fields and line-item object; `sub_*`,
  `discountprice`, `num`, and `vatyn` are preserved in `line_items[].raw`
  and flagged, not modelled as separate fields.

## 6. What was not changed

No CORD-specific output parser, no prompt hack, and no OCR crop heuristic was
added for the evaluation. Those would tune to the dataset and risk hiding the
schema-adherence failure. The only inference-adjacent changes in Sprint 5 are
generic data-normalization fixes that were verified against real annotations
(single-object `menu`, `Rp.` punctuation, explicit `.00` amounts) with
regression tests.

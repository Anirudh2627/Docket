# Datasets: field mappings, conventions, and limitations

Status: Milestone 1. All format claims below were **verified against primary
sources on 2026-10-16** (see `experiments/NOTES.md` for the exact evidence).
Raw datasets are never committed to Git (`data/`, `datasets/` are gitignored).

| Dataset | Task | Size | License | Adapter | Status |
|---|---|---|---|---|---|
| SROIE (ICDAR 2019) | Receipt key-information extraction | 1000 images (600 train / 400 test); the widely used corrected mirror has 973 usable receipts | Competition data, research use; mirror code MIT | `SroieAdapter` | implemented, fixture-tested |
| CORD v2 | Receipt post-OCR parsing | 1000 receipts (800 train / 100 valid / 100 test) | **CC BY 4.0** (attribution required) | `CordAdapter` | implemented, fixture-tested, audited on 300 real documents |
| FUNSD | Form understanding | 199 forms | Non-commercial research/educational use only | — | deferred (separate experiment, not receipt extraction) |
| DocILE | Invoice key-information + line items | 6,680 annotated + 100k synthetic + ~1M unlabeled | Research access request; competition rules | — | deferred (access/token, invoice focus) |
| MIDD | Multi-layout invoice NER | 630 invoice PDFs | CC BY 4.0 | — | deferred (PDF invoices, not receipts) |

Sources:
- SROIE: https://rrc.cvc.uab.es/?ch=13 ; mirror: https://github.com/zzzDavid/ICDAR-2019-SROIE ; Kaggle mirror "sroie datasetv2" (973 receipts)
- CORD: https://github.com/clovaai/cord ; HF mirror `naver-clova-ix/cord-v2`
- FUNSD: https://guillaumejaume.github.io/FUNSD/
- DocILE: https://docile.rossum.ai/ (dataset access request; research purposes)
- MIDD: https://doi.org/10.5281/zenodo.5113009 (CC BY 4.0)

---

## Internal schema (recap)

Every field is a `FieldValue` with a lifecycle status; see
`app/common/contracts.py`. Two kinds of "missing" are distinguished:

- Field **in** `metadata.annotated_fields` + status `MISSING` → the dataset
  annotates this field and the document genuinely lacks it (or GT is empty).
- Field **not in** `metadata.annotated_fields` → the dataset does not annotate
  it at all. Evaluation must skip such fields (absence of ground truth is not
  evidence of incorrectness).

Ground-truth records produced by adapters have `metadata.is_ground_truth=True`
and must never be mixed with model predictions except through the evaluation
harness (Milestone 3).

## SROIE field mapping

Annotated fields: `supplier_name`, `supplier_address`, `document_date`, `total`.

| SROIE GT key | Docket field | Parsing rule |
|---|---|---|
| `company` | `supplier_name` | whitespace-normalized text; empty ⇒ MISSING |
| `address` | `supplier_address` | whitespace-normalized text; empty ⇒ MISSING |
| `date` | `document_date` | `parse_date`, day-first convention (see below); unparseable ⇒ EXTRACTED_INVALID + issue; ambiguous ⇒ VALIDATED + warning issue |
| `total` | `total` | label stripping (`TOTAL:`, `**`, …) then `parse_money` with western policy (`.` decimal, `,` thousands); unparseable ⇒ EXTRACTED_INVALID + issue |

Not annotated (stay MISSING, excluded from evaluation): invoice/receipt
number, currency, subtotal, tax, service charge, discounts, line items.
If a total string contains a currency symbol (e.g. `RM`), it is recorded in
`total.raw_value`/evidence but the `currency` field is **not** populated —
SROIE does not annotate currency.

Supported GT file formats (auto-detected per file):
1. **JSON** (official mirror `data/key/*.json`): `{"company", "date", "address", "total"}`.
2. **4-line positional TXT** (some mirrors): line order
   `company, date, address, total` — configurable via
   `SroieAdapter(txt_field_order=...)` because mirror conventions vary;
   verify yours before use.
   ICDAR box-annotation TXT files (coordinate lines, `box/` directories) are
   detected and skipped.

Known limitations:
- Duplicate scans exist in the dataset (byte-identical GT files were observed
  in the official mirror). The adapter records `duplicate_key` = sha256 of
  image bytes; the split generator deduplicates on it.
- GT strings can be messy: labels embedded in totals, mixed date formats,
  occasional empty fields. The adapter preserves raw values and flags issues
  instead of guessing.
- Dates like `03/08/2019` are genuinely ambiguous; the documented DD/MM/YYYY
  competition convention resolves them and a warning issue records that fact.

## CORD field mapping

Annotated fields: `subtotal`, `tax`, `service_charge`, `discount_total`,
`other_adjustments`, `total`, `line_items`. CORD does **not** annotate currency
per document; `currency = "IDR"` is kept as a dataset-level hint with evidence
`method="dataset_documentation"`, but it is **not** in `annotated_fields` and
evaluation skips it. Supplier, address, date, and receipt number are also
unannotated and stay outside the scored fields.

| CORD `gt_parse` path | Docket field | Notes |
|---|---|---|
| `menu` (list **or** single object) | `line_items` | Real CORD uses a list for multi-item receipts and a single object for one-item receipts; both are valid. |
| `menu[].nm` | `line_items[].description` | |
| `menu[].cnt` | `line_items[].quantity` | `"1 x"` / `"1x"` → `1`; unparseable ⇒ None + warning issue |
| `menu[].unitprice` | `line_items[].unit_price` | when present |
| `menu[].price` | `line_items[].line_total` | falls back to `itemsubtotal` if `price` absent |
| `sub_total.subtotal_price` | `subtotal` | |
| `sub_total.tax_price` | `tax` | |
| `sub_total.service_price` | `service_charge` | |
| `sub_total.discount_price` | `discount_total` | |
| `sub_total.etc` | `other_adjustments` | signed as annotated (e.g. `-45`) |
| `total.total_price` | `total` | |
| (dataset documentation) | `currency = "IDR"` | evidence `method="dataset_documentation"`; kept as a hint, **not** scored as per-document ground truth. |

Arithmetic identity verified on a real sample during reconnaissance:
`subtotal + service_price + tax_price + etc == total_price`. The Milestone 2
arithmetic validator must therefore include `service_charge` and
`other_adjustments`, not just subtotal+tax.

Preserved-but-unmapped annotations (audit trail in `metadata.extra` +
warning issues):
- `menu[].discountprice`, `menu[].num`, `menu[].vatyn`, `menu[].sub` →
  preserved in `line_items[].raw`; keys are listed in
  `extra["unmapped_menu_entry_keys"]` with a warning. Submenus are not
  expanded into separate line items.
- `void_menu` → `extra["void_menu"]` (cancelled items; excluded from
  `line_items` so they cannot pollute subtotal arithmetic).
- `sub_total.othersvc_price` → `extra["unmapped_sub_total"]`. It is an
  arithmetic component; Milestone 2 must treat documents carrying it as
  "arithmetic not fully modeled" rather than reporting a false mismatch.
- `total.cashprice/changeprice/...` → `extra["total_extras"]` (payment info).
- `menu[].sub_*` (CORD v2 submenu hierarchy) → counted in
  `extra["menu_entries_with_subitems"]`; submenus are **not** expanded into
  separate line items (documented limitation).
- Unknown `gt_parse` keys → `extra["unmapped_gt_parse_keys"]` + warning.

Known limitations:
- **No supplier name, address, date, or receipt number**: `store_info` and
  `payment_info` classes were removed from the public release for legal
  reasons. Those fields stay MISSING and outside `annotated_fields`.
- Amounts are IDR strings with `,` or `.` thousands separators and **no minor
  unit**; real data contains artifacts like `"40,000."`, `"Rp. 35.000"`,
  `"58000.00"`, and malformed `"Rp 57,0000"`. The zero-decimal IDR parse
  policy handles the first three (a `.00` fraction is exact zero minor units)
  and *rejects* rather than guesses non-zero fractions (`"29.50"`) and
  inconsistent grouping.
- Some `total_price` annotations are lists (`["55,834", "55,800"]`) or absent
  while `cashprice`/`changeprice` exist. The adapter marks these GT values
  invalid or missing; evaluation reports them as GT-unparseable or
  annotated-absent, never as a guessed total.
- The original train/valid/test split is recorded in
  `metadata.extra["original_split"]` for reference. Sprint 5 preserves the
  official split: official train is development, official validation is
  held-out evaluation, and the official test split is sealed and not
  downloaded. See `reports/sprint5_cord/README.md`.
- Images are PNG; annotation JSONs pair with images by file stem in any
  directory nesting.

## Normalization conventions (matching policy)

Implemented in `app/common/normalization.py`, fully unit-tested:

- **Whitespace/text**: Unicode NFKC, collapse runs, strip. Comparison-time
  normalization (casefolding, punctuation) is a separate, explicit function —
  stored values keep their original form.
- **Dates**: candidate-format list with day-first (`%d/%m/%Y`) before
  month-first; ISO first of all. Implausible years (<1900 or >2100) are
  rejected so `%Y` cannot silently swallow 2-digit years. Ambiguity is
  reported via `ambiguous=True` + alternatives, never hidden.
- **Money**: exact `Decimal` end to end. Separator roles come from an explicit
  `MoneyParsePolicy` (western for SROIE; zero-decimal IDR for CORD) or are
  inferred in `auto` mode with `ambiguous=True` flags. Accounting negatives
  `(1.50)` and trailing minus supported. Indian lakh-style grouping
  (`12,34,567`) is rejected as inconsistent, not reinterpreted.
- **Currency**: symbols/codes map to ISO 4217; `$` and `¥` alone are
  **ambiguous and never guessed** (a documented dataset-level hint may resolve
  them, recorded as such).

## Splits

Generated by `scripts/make_splits.py` (see README). Guarantees:

- Deterministic for fixed (dataset contents, seed, proportions): group keys
  sorted, then `random.Random(seed).sample`, then contiguous slices sized by
  largest-remainder rounding.
- Deduplication on `duplicate_key` (image content hash): only the first
  document (sorted by id) is kept; exclusions are recorded with
  `duplicate_of`.
- `group_id` support keeps multi-page documents in one split (no leakage).
- Defaults: `train 0.60 / calibration 0.15 / validation 0.10 / test 0.15`,
  seed 42. The **test split is final**: it must not be used for estimator
  training, threshold tuning, or model selection (enforced in Milestones 5–6).
- Manifest records dataset identity/license, seed, proportions, counts,
  exclusions, and content hashes for auditability.

## Preparing data locally

Raw data goes under `data/raw/` (gitignored). Examples:

```powershell
# SROIE (corrected mirror, research use — check terms before redistributing)
git clone https://github.com/zzzDavid/ICDAR-2019-SROIE data/raw/sroie-mirror

# CORD v2 — download from Hugging Face (CC BY 4.0), extract under data/raw/cord-v2
# e.g. via:  pip install "huggingface_hub[cli]"
#   hf download naver-clova-ix/cord-v2 --repo-type dataset --local-dir data/raw/cord-v2
```

Then generate splits:

```powershell
python scripts/make_splits.py --config configs/splits/sroie_default.json `
    --root data/raw/sroie-mirror/data --out experiments/splits/sroie_v1.manifest.json
```

**Never commit** anything under `data/`. Manifests under `experiments/splits/`
are gitignored by default; commit a manifest deliberately when publishing an
experiment so others can verify the exact document set (it contains ids and
hashes only, no document content).

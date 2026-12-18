# Sprint 5 — real-world document evaluation (CORD v2)

Status: completed exploratory evaluation. This directory holds the dataset
audit, provenance, split manifest, ground-truth mapping, commands,
machine-readable results (`results.md`, `runs/*/summary.json`), currency audit
(`currency_metric_audit.md`), and field-level error analysis
(`error_analysis.md`).

Headline (held-out `eval`, 30 official-validation documents): OCR-only 1/30
exact; image-only SmolVLM 0/30 exact; OCR-assisted SmolVLM 0/30 exact. Both
VLM approaches mostly returned CORD-style `menu` JSON instead of Docket's
schema. See `results.md` for all metrics and denominators.

## 1. Dataset audit and selection

| Dataset | Task | Size | Licence / access | Official splits | Adapter | Decision |
|---|---|---|---|---|---|---|
| **CORD v2** | Indonesian receipt post-OCR parsing | 1,000 receipts | **CC BY 4.0**; public HF mirror | 800 train / 100 validation / 100 test | `CordAdapter` | **selected** |
| FUNSD | Form understanding | 199 forms | Non-commercial research/education only | official train/test | — | deferred: form entities, not receipt fields |
| SROIE (ICDAR 2019) | Receipt key information | 1,000 receipts (600/400) | Competition data, research use | official train/test; test sealed in this project | `SroieAdapter` | not selected: test restrictions, existing manifest |
| DocILE | Invoice key information + line items | 6,680 annotated + 100k synthetic + ~1M unlabeled | Research access request; competition rules | annotated train/val, test | — | deferred: access/token and invoice focus |
| MIDD | Multi-layout invoice NER | 630 PDFs | CC BY 4.0 | author-defined | — | deferred: PDF invoices, not receipts |

CORD was selected because it is public, CC BY 4.0, receipt-shaped, has
official splits, and its annotation structure (`gt_parse`) maps to Docket's
money fields. It is **not** a production benchmark: it is 1,000 Indonesian
receipts with post-OCR annotations, and the official test split is sealed.

Sources:
- CORD paper/code: https://github.com/clovaai/cord
- CORD HF mirror: https://huggingface.co/datasets/naver-clova-ix/cord-v2
- FUNSD: https://guillaumejaume.github.io/FUNSD/
- SROIE: https://rrc.cvc.uab.es/?ch=13
- DocILE: https://docile.rossum.ai/
- MIDD: https://doi.org/10.5281/zenodo.5113009

## 2. Provenance and integrity

- HF dataset revision: `7f0115a4b758a71d6473b8d085751692da2fef98`
  (last modified 2022-07-19).
- Downloaded parquet shards (never committed; `data/` is gitignored):
  - `train-00000-of-00004-b4aaeceff1d90ecb.parquet`
    SHA-256 `da3994eee1bf9bd3c57f0d53a72c3a6812c8696c5ba26245987949ddf73483cc`,
    490,224,630 bytes, 200 rows.
  - `validation-00000-of-00001-cc3c5779fe22e8ca.parquet`
    SHA-256 `0d0f6dac11fdcc549de2746aa9f53136a3bc22a2a1aff2b0b847f7622ad60c15`,
    242,080,800 bytes, 100 rows.
- The official **test** parquet (`test-00000-of-00001-9c204eb3f4e11791.parquet`,
  234,202,795 bytes) was **not downloaded and not accessed**.
- Local conversion: `scripts/prepare_cord_parquet.py` writes one JSON
  annotation and one PNG per row under `data/raw/cord-v2-local/`, plus
  `provenance.json` with per-document image/annotation SHA-256 and row IDs.
  300 documents were prepared: 200 official train (shard 0) + 100 official
  validation.
- Split manifest: `reports/sprint5_cord/cord_split_manifest.json` (IDs and
  hashes only; no document content). It preserves official membership and
  defines deterministic stride subsets:
  - `dev`: 24 official-train documents, `floor(i*200/24)` over sorted IDs.
  - `eval`: 30 official-validation documents, `floor(i*100/30)` over sorted IDs.
  - `train` / `validation`: full downloaded official splits (aliases).
  - `train_remaining` / `validation_remaining`: the rest.
- The `eval` subset was fixed before any model result was inspected. No prompt
  or heuristic is tuned on it. The official test split is never used.

## 3. Ground-truth mapping

CORD `gt_parse` → Docket:

| CORD path | Docket field | Rule |
|---|---|---|
| `menu` (list or single object) | `line_items` | both shapes accepted; `nm` description, `cnt` quantity, `unitprice`, `price`/`itemsubtotal` |
| `sub_total.subtotal_price` | `subtotal` | zero-decimal IDR |
| `sub_total.tax_price` | `tax` | zero-decimal IDR |
| `sub_total.service_price` | `service_charge` | zero-decimal IDR |
| `sub_total.discount_price` | `discount_total` | signed; unparseable values flagged |
| `sub_total.etc` | `other_adjustments` | signed |
| `total.total_price` | `total` | zero-decimal IDR |
| dataset documentation | `currency = IDR` | hint only; **not** scored |

Not annotated by CORD: supplier name, supplier address, document date,
invoice/receipt number. They stay `MISSING` and outside `annotated_fields`.
`line_items` is mapped but the current comparison harness skips it
(`LINE_ITEMS_SKIP_REASON`); it is not part of field accuracy.

Normalization:
- IDR has no minor unit; `,` and `.` are thousands separators.
- Handles `40,000.`, `Rp. 35.000`, `58000.00` (explicit zero minor units).
- Rejects non-zero fractions (`29.50`) and inconsistent grouping
  (`Rp 57,0000`) instead of guessing.
- GT values that are lists (`["55,834", "55,800"]`) or absent while
  `cashprice` exists are reported as GT-unparseable or annotated-absent.
- Missing keys for mapped fields are scored as annotated-absent; this is a
  dataset limitation, not a model error to hide.

## 4. Reproducible commands

```bash
# 1. Download only the official validation and one train shard (never test).
python - <<'PY'
from huggingface_hub import hf_hub_download
for name in (
    "data/validation-00000-of-00001-cc3c5779fe22e8ca.parquet",
    "data/train-00000-of-00004-b4aaeceff1d90ecb.parquet",
):
    hf_hub_download("naver-clova-ix/cord-v2", name,
                    repo_type="dataset", local_dir="data/raw/cord-v2-parquet")
PY

# 2. Convert to the adapter layout and record hashes.
python scripts/prepare_cord_parquet.py \
  --parquet data/raw/cord-v2-parquet/data/validation-00000-of-00001-cc3c5779fe22e8ca.parquet \
  --split valid --out data/raw/cord-v2-local
python scripts/prepare_cord_parquet.py \
  --parquet data/raw/cord-v2-parquet/data/train-00000-of-00004-b4aaeceff1d90ecb.parquet \
  --split train --out data/raw/cord-v2-local

# 3. Build the official-split manifest.
python scripts/make_cord_official_manifest.py \
  --root data/raw/cord-v2-local \
  --out reports/sprint5_cord/cord_split_manifest.json \
  --dev-size 24 --eval-size 30

# 4. Run the three approaches (cached SmolVLM; no download).
export HF_HOME="$PWD/models/hf" HF_HUB_OFFLINE=1
export PATH="$PATH:/c/Program Files/Tesseract-OCR"
python scripts/eval_real_split.py --dataset cord --root data/raw/cord-v2-local \
  --split-manifest reports/sprint5_cord/cord_split_manifest.json \
  --split dev --extractor rule_based \
  --out-dir reports/sprint5_cord/runs/dev_rule_based
python scripts/eval_real_split.py ... --split dev --extractor vlm_json \
  --vlm-device xpu --vlm-max-new-tokens 256 \
  --out-dir reports/sprint5_cord/runs/dev_vlm_json
python scripts/eval_real_split.py ... --split dev --extractor vlm_ocr_assisted \
  --vlm-device xpu --vlm-max-new-tokens 256 \
  --out-dir reports/sprint5_cord/runs/dev_vlm_ocr_assisted
```

The same commands with `--split eval` produce the held-out results. The
official test split has no command path: `eval_real_split.py` refuses
`--split test`.

## 5. Limitations

- CORD is Indonesian receipts with post-OCR annotations; OCR was run with
  Tesseract `eng` because only `eng`/`osd` traineddata are installed. This
  understates OCR quality for Indonesian text.
- CORD does not annotate supplier, address, date, receipt number, or currency
  per document. Those fields are not scored.
- `line_items` is mapped but skipped by the comparison harness.
- The official validation set is 100 documents; the held-out comparison uses
  a pre-registered 30-document stride subset. It is not a full-dataset
  benchmark. An OCR-only supplement on the full 100-document validation set is
  included in `runs/validation_full_rule_based/`.
- The official test split was not downloaded or accessed.
- Results are exploratory and must not be presented as production accuracy.

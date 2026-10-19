# Engineering notes & decision log

Honest record of what was verified, what was decided, and what remains
uncertain. Fabricated numbers are a project-ending failure mode; this file
exists so every external claim is traceable.

## Milestone 0 — repository reconnaissance (2026-10-16)

Environment actually inspected:
- Workspace `/home/user/docket` created from an **empty** directory (no git
  repo existed; per instructions none was initialized and no commits made).
- Sandbox: Linux, Python 3.11.2, pip 26.2.1. Target dev machine per spec:
  Windows 11, Intel Core Ultra 5 226V, Arc 130V iGPU, 16 GB RAM. All code is
  platform-neutral (`pathlib`, no shell assumptions); Windows/Colab install
  commands are in README.
- Installed for M1: `pydantic 2.14.1`, `pytest 9.1.1`, `ruff 0.17.1`,
  `pillow 12.3.0` (test fixture images only). No torch/transformers yet —
  deliberately (M4+, explicit downloads only).

## Verified dataset facts (primary sources, accessed 2026-10-16)

1. **SROIE official mirror** (`github.com/zzzDavid/ICDAR-2019-SROIE`): KIE
   ground truth in `data/key/*.json` shaped exactly
   `{"company", "date", "address", "total"}`. Fetched `000.json`:
   date `"25/12/2018"` (DD/MM/YYYY), total `"9.00"`. README documents the
   same JSON example and 600 train / 400 test images.
2. **SROIE duplicates are real**: in the fetched git tree listing, `012.json`
   and `015.json` share blob sha `7442dc7f...` (byte-identical GT). motivates
   content-hash dedup in the split generator.
3. **Kaggle mirror "sroie datasetv2"**: 973 receipts, per-receipt `.txt`
   files (OCR info + key info) — the 4-line positional TXT convention lives in
   mirrors, not the official repo. Adapter supports both formats and makes the
   TXT field order configurable.
4. **CORD license**: CC BY 4.0 (badge + text in `github.com/clovaai/cord`
   README). 1,000 receipts, splits 800/100/100; v2 on HF
   (`naver-clova-ix/cord-v2`, splits train/validation/test confirmed via
   datasets-server API).
5. **CORD `store_info`, `payment_info`, `etc` classes were REMOVED** from the
   public release for legal reasons (README update 2019-12-12) → no supplier
   name/address GT. Adapter leaves those fields MISSING and outside
   `annotated_fields`.
6. **CORD `gt_parse` structure** verified on a real train row via the HF
   datasets-server (`first-rows` API): top-level keys `gt_parse, meta,
   valid_line, roi, repeating_symbol, dontcare`; `gt_parse.menu[]` items with
   `nm/cnt/price`; observed messy shapes: `cnt="1 x"`, `price="40,000."`
   (trailing dot), `sub_total.etc="-45"`; `meta={version:"2.0.0", split,
   image_id, image_size}`.
7. **CORD arithmetic identity** verified on that real sample:
   1,346,000 (subtotal) + 100,950 (service) + 144,695 (tax) − 45 (etc)
   = 1,591,600 (total). → schema carries `service_charge` and
   `other_adjustments` so the M2 arithmetic gate can be exact instead of
   tolerance-only.
8. **FUNSD**: "solely for non-commercial, research and educational purposes"
   (guillaumejaume.github.io/FUNSD/work/). 199 forms. Deferred: it is form
   understanding, not receipt extraction.
9. **Pydantic v2 behaviors** verified locally (probe script): generic
   `FieldValue[T]` models work; `Decimal` serializes to JSON as an exact
   string (`"9.00"` round-trips losslessly); `date` → ISO string; float input
   to a Decimal field converts via str (we avoid float inputs entirely).

## Decisions

- **D-001 Repo layout**: proposed tree from the spec, minus packages that
  would be empty (`extraction`, `evaluation`, `routing`, `api`, `ui`, ...
  arrive with their milestones). Python package root is `app/` per the spec
  tree; project root is `docket/`.
- **D-002 Field representation**: generic `FieldValue[T]` (status, typed
  value, raw_value, evidence) instead of loose `dict[str, Any]` or parallel
  status maps. Keeps status/value coherence enforceable by a single
  `model_validator` and preserves types per field.
- **D-003 Status set**: MISSING / UNREADABLE / EXTRACTED / EXTRACTED_INVALID /
  VALIDATED / NEEDS_REVIEW. EXTRACTED_INVALID mandates `raw_value` (the
  rejected text is evidence) and forbids a typed value; VALIDATED/EXTRACTED
  mandate a typed value. GT adapters emit VALIDATED (parsed) /
  EXTRACTED_INVALID (unparseable GT) / MISSING (empty or unannotated).
- **D-004 Money**: `Decimal` everywhere; separator roles via explicit
  `MoneyParsePolicy` (western for SROIE, zero-decimal IDR for CORD). Auto mode
  flags ambiguity instead of hiding it. Indian lakh grouping rejected.
  Zero-decimal currency + fraction (e.g. `"29.50"` under IDR) is an error —
  no plausible guess exists.
- **D-005 Dates**: preference-ordered format list; DD/MM before MM/DD encodes
  the SROIE convention; conflicts set `ambiguous=True` and record alternatives;
  year plausibility window 1900–2100 prevents `%Y` from swallowing 2-digit
  years (strptime is lenient; verified failure mode, test added).
- **D-006 Currency honesty**: `$`/`¥` never resolved without a documented
  hint. CORD `currency=IDR` is set from dataset documentation (evidence
  `method="dataset_documentation"`), not from per-receipt text; SROIE currency
  stays MISSING because it is unannotated.
- **D-007 Dedup**: image-content sha256 only. GT-text dedup was rejected:
  identical GT text with different images can be legitimate; identical images
  are the real leakage risk.
- **D-008 Splits**: sorted group keys → `random.Random(seed).sample` →
  contiguous slices with largest-remainder sizing. Hash-based bucketing was
  considered (more stable under dataset growth) but seeded shuffle is simpler
  to audit and the manifest hash pins the exact assignment anyway.
- **D-009 CORD unmapped components** (`othersvc_price`, `void_menu`, payment
  extras, `sub_*` hierarchy): preserved verbatim in `metadata.extra` +
  WARNING issues, never silently dropped, never force-mapped.
- **D-010 Fixtures**: all committed fixtures are synthetic, modeled on the
  verified structures; images are generated at test time (deterministic PNGs,
  one byte-identical pair for dedup testing). Results on fixtures are never
  reported as benchmarks.
- **D-011 No git init**: workspace was not a repo and instructions say not to
  initialize unnecessarily / never commit unasked. `.gitignore` is in place
  for when the user initializes on their machine.
- **D-012 StrEnum** (py3.11) for enums after ruff UP042; `.value` semantics
  unchanged, JSON serialization unchanged (verified by re-running all tests).

## Known limitations / risks (open)

- SROIE TXT mirror line order (`company,date,address,total`) is a mirror
  convention; users of unusual mirrors must verify and can override via
  `txt_field_order`. A future sanity check could warn when line 2 does not
  parse as a date but line 3 does.
- CORD `quantity` parsing currently accepts plain decimals only ("1 x",
  "2.5"); exotic shapes become None + warning.
- Split proportions are applied at *group* granularity (exact for the common
  single-document-group case).
- `parse_money` auto mode accepts comma-decimal ("12,50" → 12.50) with an
  ambiguity flag; datasets with mixed conventions need an explicit policy.
- No FUNSD adapter yet (deferred by scope; license verified non-commercial).

## Test log

- 2026-10-16: `python3 -m pytest -q` → **164 passed** (normalization 75,
  contracts 26, SROIE adapter 15, CORD adapter 16, splits 26, integration:
  make_splits subprocess 6). `ruff check .` → All checks passed. CLI demo run
  on the synthetic SROIE fixture produced
  the expected manifest (6 records → 1 no-image excluded → 1 duplicate
  excluded → 4 assigned; assignment_hash
  `c03d3438ee15cf43a2ac731352b38e5ed9a9f915af4baf0fd9176b0dd8d36495`).
  No real-dataset numbers exist yet — none are claimed.

---

# Milestone 2 — baseline extraction pipeline (2026-10-16)

## Environment facts verified this milestone

- Sandbox had **no tesseract binary** initially; installed via apt
  (**tesseract 5.3.0**) so end-to-end runs use a REAL engine. Tests never
  require it: real-engine tests self-skip via `requires_tesseract`, logic is
  covered by a stub engine + mocked `pytesseract` calls.
- `pypdfium2 5.14.0`, `pytesseract 0.3.13`, `reportlab 5.0.1` installed;
  `pytesseract.Output.DICT` confirmed present at package top level by
  inspection (not assumed).
- Real sample run measured in this sandbox (Linux, CPU, 300 dpi, one
  synthetic receipt): ingest 154 ms, OCR 2590 ms, extract 7.6 ms,
  validate 0.1 ms. These describe THIS environment only.

## Decisions

- **D-013 PDF renderer = pypdfium2** (Apache/BSD). Rejected PyMuPDF (AGPL —
  license burden for a portfolio release) and pdf2image (needs poppler system
  binary). CPU-only, pip-installable, maintained.
- **D-014 OCR engine = tesseract first** (spec-nominated). PaddleOCR deferred:
  paddlepaddle wheels are heavy (~0.5 GB), Windows/py3.11 support is finicky,
  and Intel-XPU support must not be assumed (spec). The `OcrEngine` ABC +
  registry keeps engines replaceable; a RapidOCR/ONNX candidate can be added
  later as an extra with explicit model download.
- **D-015 Lazy imports everywhere heavy**: `pillow`/`pypdfium2`/`pytesseract`
  import inside functions; `app.common.*` stays dependency-light. No weights
  or models are loaded at import time anywhere (M4 rule honored early).
- **D-016 Content-based file validation**: magic bytes + Pillow format
  detection, never file extensions (extension lies tested both directions);
  executable/garbage input → explicit `IngestionError` reason codes; size and
  page limits enforced before any rendering work.
- **D-017 Failure contract**: `process_document` returns
  `status=FAILED` with `failure_stage`/`failure_reason`; a failed stage NEVER
  produces an empty "successful" document. Partial progress (ingested/ocr)
  is preserved on the result for audit. Reasons are truncated and contain no
  document text.
- **D-018 Extraction backend interface** (`ExtractionBackend`) takes
  `(IngestedDocument, OcrDocument | None)` with `requires_ocr` so image-native
  M4 backends (VLMs) skip the OCR stage entirely. Registry uses lazy imports.
- **D-019 Rule-extractor honesty rules**: keyword AND parseable amount on the
  same line, or the field stays MISSING; "keyword present, amount garbage" →
  EXTRACTED_INVALID with the raw text; all rejected/considered candidates go
  to diagnostics. Amount span = last amount-looking token (receipt
  convention), symbol-prefixed only; alphabetic currency words are scanned
  separately with word-boundary guards (fixes "SUBTO**TAL 37.70**" and "TOTAL
  **DUE** 10.05" swallow bugs found by tests). `%`-suffixed numbers skipped
  ("GST 6% 2.26" → 2.26). Receipt-number lines are excluded as amount sources
  ("TAX INVOICE #123" ≠ tax 123). Strong-total keywords beat plain ones;
  otherwise last-in-reading-order wins. Dates: keyword-line preference, then
  first parseable; conflicting dates → warning, never a silent pick.
- **D-020 Currency derivation**: guarded token scan on selected amount lines;
  single unambiguous code → EXTRACTED; ambiguous symbol ($) or conflicting
  codes → MISSING + AMBIGUOUS_CURRENCY warning. `raw_value` preserves
  original casing (found by inspecting the real sample output: lowercase "rm"
  was being recorded from the casefolded scan).
- **D-021 Arithmetic gate models the verified identity**:
  `total ≈ subtotal + tax + service_charge + other_adjustments − discount_total`
  within `abs + rel*|total|` tolerance (both configurable). Discount sign
  convention (deduction) is a documented interpretation. Crucially:
  * subtotal-only residual > 0 → `ARITHMETIC_UNVERIFIED` **warning** (tax may
    simply be un-extracted; we cannot prove an error),
  * documents with `extra.unmapped_sub_total` (CORD `othersvc_price`) →
    mismatch downgraded to UNVERIFIED (identity known-incomplete),
  * values are NEVER rewritten to force agreement (invariant-tested).
- **D-022 Status promotion policy**: validation promotes EXTRACTED →
  VALIDATED unless an ERROR-severity issue references the field (or it is
  involved in a failed arithmetic check). Warnings do not block promotion —
  what warnings mean for automation is a *routing policy* question (M6), not
  a validation one.
- **D-023 Temp-file policy**: rendered PDF pages live under the out-dir
  `work/` tree, deleted after processing unless `--keep-work`; batch work
  root removed at the end; source files are never modified or deleted
  (tested: image passthrough survives cleanup).
- **D-024 Privacy split in outputs**: `results.jsonl`/`summary.json` carry
  statuses/codes/timings only (integration-tested to contain no receipt
  text); full values + OCR text live only in per-document artifacts under
  the gitignored out-dir. `examples/sample_run/` is the sanctioned synthetic
  exception and says so loudly.
- **D-025 Stub engine lives in `tests/conftest.py`, never in `app/`** —
  production code cannot accidentally present stub output as real.
- **D-026 Example = synthetic document + real pipeline** (tesseract 5.3.0):
  the M2 deliverable "example output from a real permitted fixture" is
  satisfied by a self-made receipt (no licensing questions, no private data)
  processed by the genuine engine; every output file is committed with a
  README explaining exactly what it does and does not demonstrate.
- **D-027 Real-engine tests assert structure, not values.** OCR output varies
  across engine versions/platforms; exact-value assertions live in
  deterministic stub tests. This is a flakiness/honesty tradeoff, documented.

## Bugs found by inspection during M2 (all fixed, regression-tested)

1. Amount regex swallowed word tails ("SUBTOTAL" → `TAL 37.70`) — caught by
   trap tests; fixed with symbol-only prefixes + separate currency scan.
2. Strong-total preference was documented but not implemented — caught while
   writing the reverse-order test; implemented selection pool.
3. `TEL:` line merged into supplier address — caught by **inspecting the real
   sample output** (not by a test); contact-line exclusion added + regression
   test.
4. Currency evidence recorded casefolded token ("rm") — same inspection;
   original-casing slice now recorded.
5. CLI directory mode filters non-documents by extension (by design) — my
   first integration test wrongly assumed junk files would be processed;
   test split into "directory filters" + "explicit file fails at ingest".

## Known limitations after M2 (open)

- Rule extractor quality on REAL receipts is unmeasured (that is Milestone 3
  on SROIE/CORD). The synthetic sample proves mechanics, not accuracy.
- line_items are not extracted by the baseline (documented MISSING); CORD
  line-item evaluation will need the layout-aware backend or a dedicated
  item parser.
- Multi-page invoices: fields are searched across pages in order, but
  cross-page arithmetic (page-2 totals) is untested against real data.
- Tesseract PSM/lang defaults (3/eng) are untuned; receipts with dense
  columns or non-English text may need per-dataset engine config (recorded in
  `OcrDocument.engine_config` for reproducibility).
- No cost tracking yet beyond wall-clock timings (M3 adds per-document
  cost/latency reporting).

## Test log (M2)

- 2026-10-16: `python3 -m pytest -q` → **270 passed in ~15s**
  (normalization 75, contracts 26, SROIE 15, CORD 16, splits 26,
  ingestion 18, OCR 15, rule extractor 29, validation 22, pipeline 14,
  make_splits CLI 6, process_batch CLI 8 — the CLI integration tests ran
  against the REAL tesseract 5.3.0 in this sandbox; they self-skip where no
  binary exists). `ruff check .` → All checks passed.
- Real sample run (committed under `examples/sample_run/`): 1 synthetic PDF,
  tesseract 5.3.0 @300dpi → all 8 target fields `validated`, arithmetic
  `37.70 + 2.26 = 39.96` consistent, 0 issues. Again: mechanics demo on a
  synthetic document, **not** a benchmark.

---

# Milestone 3 — evaluation harness (2026-10-16)

## Real-data facts (SROIE mirror, first actual load — dataset prep, not tests)

- Cloned `zzzDavid/ICDAR-2019-SROIE` (shallow) into gitignored
  `data/raw/sroie-mirror` (MIT-licensed mirror; ~633 MB on disk incl. .git).
- `data/` contains **626** img/key pairs (key GT = JSON; box annotations are
  `.csv` and ignored by the adapter's extension filter — no false pairing).
- Adapter health probe on all 626 records: 626 supplier names, 625 addresses
  (1 empty GT), 625 totals (1 empty GT), **5 duplicate image-hash groups**
  (dedup excludes 5 → 621 split candidates), 0 records without images.
- GT ambiguity flags after fixes: 173 dates resolved by the documented
  day-first convention (flagged, alternatives recorded), 32 totals with
  ambiguous `$` symbol (values parse; currency stays unknown).

## Bug #6 — found by REAL data (fixtures could not have caught it)

17/626 GT dates were unparseable with the M1 format list. Actual shapes:
`28 MAR 18` (%d %b %y), `24-MAR-2018` (%d-%b-%Y), `02/JAN/2017` (%d/%b/%Y),
`25032018` (compact **DDMMYYYY**, my compact parser only tried YYYYMMDD),
`(06-12-2016)` (accounting parens around a date). Fixes: extended month-name
formats (before month-first numeric), paren stripping in `clean_date_string`,
compact dates try YYYYMMDD then DDMMYYYY under the year-plausibility window
(both readings provably cannot be valid simultaneously within 1900–2100;
defensive ambiguity flag retained). Regression tests use the exact observed
shapes. After fix: **626/626 dates parse**. This is the concrete argument for
running on real data early.

## Decisions

- **D-028 Outcome taxonomy**: `correct / incorrect / missed(+reason) /
  false_positive / correct_absent / gt_unparseable / skipped`, mutually
  exclusive; scored only within `metadata.annotated_fields`. GT-empty means
  annotated-absent (TN/FP semantics), GT-unparseable is dataset quality —
  counted, never absorbed into system error rates.
- **D-029 Metric formulation**: detection-style TP/FP/FN/TN with
  CORRECT_ABSENT as TN; every rate ships with its denominator; zero
  denominators yield `null`, never 0.0 or a crash. Field precision and
  document EM are reported side by side, never conflated.
- **D-030 line_items comparison SKIPPED in M3** with an explicit reason
  string: the baseline produces none and a fair order-insensitive matcher is
  M4+ scope. We do not measure what we cannot compare fairly.
- **D-031 Test-split seal**: `run_evaluation.py` refuses `--split test`
  without `--allow-test-split`; usage of the flag is recorded in
  `run_config.json` (`allow_test_split_used`). Friction + audit, not trust.
- **D-032 Cost honesty**: local CPU inference → `cost_per_document.usd =
  null` with an explanatory note; measured per-stage latency is the resource
  record. No invented $/doc figures.
- **D-033 Pipeline failures are scored, not dropped**: every GT-present
  field becomes MISSED(reason=pipeline_failure), failures counted in summary
  — a crashing system can never look accurate by attrition.
- **D-034 Comparison policy is run metadata**: normalization mode + amount
  tolerance are CLI-configurable and echoed into `summary.json`, so numbers
  are always interpretable against their policy.
- **D-035 Evaluation run artifacts** (`experiments/runs/`) stay gitignored;
  reported numbers live in docs/NOTES with the manifest hash
  (`613599c1…adc2`) pinning the exact document set for reproduction.

## First real benchmark (honest, reproducible)

Run `sroie_val_rulebased_v1` — rule_based + tesseract 5.3.0 (psm 3, eng),
SROIE **validation** split (62 docs; test split untouched), ~4 min wall:

- Document exact match: **4/62 (6.5%)**
- accuracy (precision / recall / coverage):
  supplier_name 0.290 (0.300/0.290/0.968), supplier_address 0.194
  (0.235/0.194/0.823), document_date 0.677 (0.857/0.677/0.790), total 0.452
  (0.519/0.452/0.871)
- 0 pipeline failures; latency: OCR mean 3768 ms (p95 7958 ms) ≈ 99.8% of
  pipeline time; extract 2.2 ms; validate 0.08 ms.
- Failure taxonomy (total): 17 wrong value/line, 9 near-miss OCR digit
  errors, 8 not extracted. Dates: 13 missed, 7 incorrect (precision ≫ recall
  — found dates are usually right).
- **GT quality artifact observed**: pred "teo heng stationery & books" scored
  incorrect against GT "ted heng …" on a legible scan — SROIE GT contains
  transcription quirks, so measured text accuracy is a *lower bound* vs.
  perfect human transcription. Full analysis: docs/evaluation.md.

Interpretation recorded honestly: the untuned baseline automates almost
nothing at exact match on real scans. That is the point of measuring.

## Known limitations after M3 (open)

- Single-run evaluation only; no cross-backend comparison yet (M4).
- psm/lang/dpi untuned; a validation-split sweep is legitimate future work
  (test stays sealed).
- supplier_address exact-match is brutal on multi-line GT; a token-overlap
  secondary metric may be added in M9 reporting (documented, not substituted
  for exact match).
- CORD evaluation not yet run (dataset not downloaded in sandbox; adapter is
  fixture-tested and ready).

## Test log (M3)

- 2026-10-16: `python3 -m pytest -q` → **310 passed** (adds: normalization
  +7 real-shape regressions = 82, metrics/runner 26, run_evaluation CLI
  integration 7). `ruff check .` → All checks passed.
- Real-run smoke: `--limit 10` validation run (37 s) before the full 62-doc
  run (3 m 56 s) — outputs inspected, failure analysis above.

---

# Milestone 4 — VLM backend (2026-10-16)

## Verified model facts (primary sources, 2026-10-16)

- **SmolVLM-500M-Instruct**: Apache 2.0; Idefics3-based; revision pinned
  `a7da5b98…e47`; card usage = AutoProcessor + AutoModelForVision2Seq (works
  via AutoModelForImageTextToText on transformers 4.57.6); memory lever
  `size={"longest_edge": N*512}`; card cites ~1.23 GB GPU RAM per image.
- **Qwen2.5-VL-3B-Instruct**: LICENSE file = **"Qwen RESEARCH LICENSE
  AGREEMENT" — NON-COMMERCIAL, research/evaluation only** (verified from the
  file text; commercial use requires an Alibaba Cloud license). Revision
  `66285546…0cd3`; needs transformers>=4.49; card snippet uses
  qwen_vl_utils — Docket passes PIL images directly to the processor
  instead (fewer deps); community VRAM report ~8.5 GiB → Colab T4 bf16 with
  max_pixels cap.
- Both usage patterns (chat-template messages with `{"type":"image"}`,
  `apply_chat_template(add_generation_prompt=True)`, slicing new tokens via
  `sequences[:, prompt_len:]`) were exercised against the LIVE transformers
  4.57.6 API in this sandbox (see tiny-random verification below).

## Sandbox hardware limit (measured, decisive)

`MemTotal ≈ 1.06 GB` (from /proc/meminfo). A 500M-param fp32 model needs
~2 GB for weights alone → **pretrained VLM inference cannot run in this
sandbox**. First attempt failed with `unable to mmap 1015025832 bytes …
Cannot allocate memory` — root causes: (1) RAM ceiling, (2) HF cache had
landed in the RAM-backed `/tmp` (5.8 GB of ONNX/OpenVINO export variants
included). Corrective actions: cache cleaned; `HF_HOME` documented as a
disk-backed path under gitignored `models/`; downloads filtered with
`allow_patterns` where possible. **The comparative pretrained run is
therefore deferred to Colab/16 GB machine — exact one-command reproduction
in docs/models.md.** This is recorded as a hardware limitation, not hidden.

## Decisions

- **D-036 Backend = model-agnostic `vlm_json`** over a `VlmModel` protocol
  seam; `HuggingFaceVlm` is one implementation (injectable components for
  tools/tests). Registry gains `vlm_json` via lazy import — constructing the
  extractor never touches torch weights (unit-tested).
- **D-037 Downloads gated**: `allow_download=False` default →
  `local_files_only=True`; error messages are actionable (pre-download or
  pass the flag). Device is explicit; `cuda` requested without CUDA = hard
  error, never a silent CPU fallback (a 3B model silently on CPU would hang
  a batch for hours).
- **D-038 Deterministic decoding** (greedy, do_sample=False, seed recorded);
  generate kwargs + prompt sha256 + prompt version recorded per document —
  runs are comparable only when these match.
- **D-039 Signal honesty**: `mean_token_logprob` computed ONLY from captured
  scores (else None — never invented); it is a generation-level M5 feature
  candidate, not a per-field correctness claim. Model prose is ignored;
  extra JSON keys are dropped and logged (`ignored_keys`).
- **D-040 Injection posture**: prompt frames the image as untrusted data;
  the real defense is architectural — fixed schema keys, values never
  interpreted, no tools, parser unit-tested against injection-style values.
- **D-041 Failure semantics**: whole-output parse failure raises →
  pipeline FAILED(stage=extract); per-field bad values → EXTRACTED_INVALID /
  MISSING + issues. `run_evaluation.py` additionally fails fast (exit 2)
  when weights cannot load (verified live: incomplete cache → actionable
  message), instead of emitting N identical per-document failures.
- **D-042 tiny-random verification methodology**: `scripts/smoke_vlm.py
  --tiny-random` builds a reduced random-weight instance of the SAME
  architecture (config/processor files only, ~MB) and exercises the full
  glue path. It proves mechanics on any machine — quality claims are
  explicitly out of scope. Executed here: setup 10.3 s, 48 tokens/1.5 s,
  peak RSS 574 MB, logprob capture works, garbage output correctly rejected
  (`no_json_object`).
- **D-043 line_items excluded from the M4 prompt** (small VLMs hallucinate
  item lists; scalar fields only) — documented limitation.
- **D-044 License guidance**: SmolVLM (Apache 2.0) is the safe default for
  any reuse; Qwen2.5-VL-3B usable for this project's research/evaluation
  only, must not be bundled commercially. Recorded in docs/models.md.

## Bugs/issues found this milestone

7. `torch_dtype` kwarg deprecated in transformers 4.57 → backend tries
   `dtype=` first, falls back to `torch_dtype=` (TypeError guard).
8. HF cache in RAM-backed /tmp → mmap "Cannot allocate memory" even before
   the RAM ceiling was understood; fix = disk-backed HF_HOME (documented).
9. run_evaluation newline-mangling from my own edit caused a SyntaxError,
   caught immediately by the verification run; repaired and re-verified.

## Test log (M4)

- 2026-10-16: `python3 -m pytest -q` → **341 passed** (adds 31 VLM
  parser/backend/pipeline tests, all mocked — no weights, no network in the
  suite). `ruff check .` → All checks passed.
- Real-API mechanics verification: tiny-random smoke (above) +
  `run_evaluation.py --extractor vlm_json` fail-fast check (exit 2,
  actionable message) — both executed in the sandbox.
- NOT executed anywhere yet: pretrained-weight comparative evaluation
  (blocked by sandbox RAM; commands ready in docs/models.md). The M4
  deliverable "comparative evaluation on the same split" is therefore
  **pending user hardware/Colab** — reported as such, not claimed.

---

# Milestone 5 — field-level reliability estimation (2026-10-16)

## What ran (real compute, this sandbox)

- rule_based predictions regenerated with enriched records (per-field OCR
  confidence + issue codes): train split 373 docs in two chunks
  (--offset added for chunking), calibration 93, validation 62. Validation
  re-run reproduced M3 metrics exactly (determinism confirmed end-to-end).
  ~35 min tesseract CPU total.
- train_estimator.py: 1258 train rows / 304 calib / 214 eval; logistic
  regression (sklearn 1.9.1), temperature 0.95 on calibration split,
  JSON-coefficient model (no pickle), seeded/deterministic.

## Results (validation split, honest)

- Learned vs baselines — Brier 0.170 vs OCR-conf 0.348 vs fixed-rule 0.505;
  ECE10 0.068 vs 0.330 vs 0.505; AP 0.803 vs 0.659 vs 0.455.
- Selective risk: precision ~0.86 flat across coverage 10–30%, then decays
  (0.756 @40%, 0.692 @50%, base rate 0.467).
- Verdict by pre-registered rule (ECE10<0.05): **risk score, NOT a
  calibrated probability.** Field identity carries real signal (per-field
  base rates 0.24–0.86) — the estimator partly encodes "which fields the
  weak baseline can do", which is legitimate but must not be over-read.

## Decisions

- **D-045 Estimand**: P(correct | value produced). Rows only for produced
  values; missed/skipped/gt_unparseable excluded — matches the routing use
  case (accept/reject a value that exists).
- **D-046 Features from existing evidence only** (OCR conf, validation
  status, ambiguity flags, issue counts, field identity, raw length). No
  model-invented confidence, no extra inference passes.
- **D-047 JSON model format** (coefs + temperature + provenance meta);
  pickle banned project-wide for anything loaded (security rule), and a
  dot-product needs no runtime sklearn.
- **D-048 Leakage enforcement by id-sets**: rows are filtered by manifest
  split ids regardless of which files you pass; disjointness asserted at
  startup; train/calib/eval on 'test' refused without the flag. Unit-tested.
- **D-049 Pre-registered calibration verdict rule** (ECE10 < 0.05) decided
  BEFORE seeing results, so the "risk score" label isn't post-hoc spinning.
- **D-050 Baselines are part of the deliverable**: OCR confidence and the
  fixed validated-rule both scored on identical rows/metrics.

## Limitations / open

- n=214 eval rows → ±few-point uncertainty on everything reported.
- One dataset, one backend, one document type; positive-rate drift across
  splits (0.46/0.52/0.47) noted; NO transfer claims to CORD/invoices/VLM
  outputs. Deeper shift study needs CORD predictions (not downloaded).
- GBMs untried (logistic first per spec; nothing yet justifies more
  capacity — 8-feature signal, 1258 rows).
- M6 consumes this score; thresholds will be chosen on calibration split.

## Test log (M5)

- 2026-10-16: `python3 -m pytest -q` → **367 passed** (adds 26 calibration
  tests: hand-computed metrics, leakage guards, model round-trips,
  determinism). `ruff check .` → All checks passed.
- Real training run artifacts committed under reports/reliability_v1/
  (metrics, model JSON, plots) with README stating exactly what they are.

---

# Milestone 6 — routing engine (2026-10-16)

## Decisions

- **D-051 Four outcomes, reasons always**: every RoutingResult carries
  machine-readable reasons per document and per field; decisions.jsonl joins
  them with outcomes for audit. FAILED only comes from pipeline failure.
- **D-052 Mandatory gates are unconditional**: error-severity issues block
  AUTO_APPROVE in every scored/validated policy; baselines that disable gates
  (accept_all) are labeled as such in the comparison, never as policy
  recommendations.
- **D-053 approval_fields knob** added after a real-run finding: the strict
  "every produced field gates" default let unannotated produced fields
  (tax/currency on SROIE receipts — printed but not in the dataset's field
  map) block 100% of documents. Which fields a business gates on is config
  knowledge (dataset field map / risk review), NOT outcome labels — using it
  is legitimate; using labels would be tuning. Both variants reported.
- **D-054 Two pre-registered operating points** (95% and 85% precision
  targets), thresholds selected on calibration only; reported side by side
  so the trade-off is visible instead of cherry-picked.
- **D-055 Threshold grid 0.01 steps, min_accepted=5**; unreachable targets
  flagged in the policy file itself (TARGET UNREACHABLE) — the artifact
  records reality.
- **D-056 Retry outcomes unmeasured**: no stronger backend runs in this
  sandbox (M4 RAM limit), so retry rates are reported (0 with selected
  policies) and retry *results* are explicitly unmeasured; branch logic is
  unit-tested. No simulated retry outcomes — that would be fabrication.
- **D-057 Serving/offline skew prevented by construction**: both view
  builders call calibration.features.build_features; a test fails if the two
  paths disagree on the same document.

## Real results (validation split, n=62 docs, 214 produced fields)

- @95% target: doc auto-coverage 0.000; accepted-field precision 0.823
  (denominator 62 scoreable accepted); baselines accept_validated 0.481 @
  0.742 coverage, accept_all 0.467 @ 1.000; approved-doc error rates
  0.913/0.935 for the baselines.
- @85% target: coverage 0.016 strict / 0.048 business-gated; field
  precision 0.829; approved-doc error 0.000 (1 doc) / 0.667 (3 docs).
- Calibration selections at 95%: date t=0.05 (prec 0.986, n=72); total,
  supplier_name, supplier_address TARGET UNREACHABLE.
- Sweep: field precision rises 0.467 → 0.864 as t goes 0 → 0.95 while
  coverage collapses 0.742 → 0.
- Answer to the research question at this stage: with the M2 baseline,
  high-precision automation is limited to the date field; document-level
  auto-approval is ~0. The extractor is the bottleneck (M4 lever).
- Realized precision (0.82–0.86) fell below calibration targets (0.85/0.95)
  — small-sample shift, reported as-is; this is why thresholds never move to
  validation/test.

## Test log (M6)

- 2026-10-16: `python3 -m pytest -q` → **404 passed** (adds 37 routing
  tests: every route() branch, boundary semantics, policy round-trips,
  view-skew guard, threshold selection math, summarize denominators).
  `ruff check .` → All checks passed.
- Real runs: select_thresholds (calibration) + evaluate_routing
  (validation) at both targets; artifacts in reports/routing_v1{,_p85}/.

---

# Milestone 7 (deferred) & Milestone 8 (2026-10-18)

## M7 LoRA — deferred, deliberately

Not attempted: sandbox has ~1 GB RAM and no CUDA (measured in M4). Spec says
M7 must not block the project. Plan of record (task, data, budget, smoke
test, success criterion, fallback) written in docs/colab.md so it stays a
deliberate future experiment instead of an afterthought.

## M8 — API + review UI

Built: FastAPI service (health / upload / job status / extraction / review
queue / review decisions), SQLite persistence (stdlib sqlite3, WAL, one
connection per operation — no ORM), service layer shared by API and UI,
Streamlit review UI with pure testable helpers (ui/ui_helpers.py).

### Bug #10 — found by the live demo (the reason demos matter)

Two concurrent uploads → two background threads rendering PDFs →
**libpdfium segfault** (dmesg: `general protection ... in libpdfium.so`),
server died mid-request. Fix: DocketService serializes processing with a
threading.Lock. Also the right RAM discipline for the 16 GB target. Unit
tests couldn't have caught this; the real server under real concurrency did.

### Other findings from the real demo run

- Content-addressed upload naming: first demo exposed that job-id-based
  filenames made the same document get different ids per submission; now
  stored as sha256(content)[:24] → resubmission dedupes to the same
  document_id (verified live: two jobs, one document).
- The trained M5 model scores `currency` 0.0 on the demo receipt: SROIE
  never annotates currency, so training had no currency rows. The router
  sends what it has never measured to review — correct behavior, and an
  honest illustration of the estimator's scope limits.
- Demo routing used the p95 policy + real model: clean synthetic receipt →
  human_review (supplier 0.469 vs t=0.47 — a hair under; total 0.633 vs
  0.68). The p95 bar is strict; that's the point of measuring.

### Decisions

- **D-058**: BackgroundTasks + serialization lock instead of a queue
  server; restart loses in-flight jobs (documented; content-hash dedupe
  makes resubmission cheap). Redis/Celery stay out until a demonstrated need.
- **D-059**: corrections are parsed with pipeline normalizers and REFUSED
  (422) when unparseable — a reviewer typo can never become a silent wrong
  value. Accept-on-missing = "confirmed absent" (status stays missing,
  evidence human_review).
- **D-060**: audit rows are append-only; extraction doc is updated in place
  but every entry keeps original status/value/raw + reviewer + timestamp.
  Model output and reviewer output are stored/displayed separately everywhere.
- **D-061**: uploads renamed to content hash; user filenames are display-only
  (traversal tested). Magic sniff at submit for fast 415; full validation in
  ingest. No document text in logs. JSON-only responses; UI renders images
  as pixels, never HTML.
- **D-062**: UI talks to the same service/SQLite in-process (single-user
  local demo); no auth — documented as a limitation with the reverse-proxy
  guidance, not silently shipped as "secure".

## Test log (M8)

- 2026-10-18: `python3 -m pytest -q` → **441 passed** (adds 30 API/service/
  store tests incl. TestClient cycles + security rejections + dedupe, 7 UI
  helper tests). `ruff check .` → All checks passed.
- Live demo (real uvicorn + tesseract 5.3.0 + M5 model + p95 policy):
  full cycle transcript committed in reports/api_demo_v1/ (synthetic
  document). Streamlit boots headless (index 200); interactive review is
  browser-side and not automatable here — UI logic is unit-tested instead.

---

# Milestone 9 — final benchmark (2026-10-18)

## Test-split unsealing record

The sealed `test` split (93 docs) was opened ONCE, for final reporting, via
`--allow-test-split` (recorded as `allow_test_split_used: true` in
experiments/runs/sroie_test_rulebased_final/run_config.json). Frozen inputs
used unchanged: reliability_v1 model (trained on train, T fit on
calibration), p95/p85 policies (thresholds from calibration), identical
backend config (rule_based + tesseract psm3 eng). No threshold, model, or
policy was adjusted after seeing test numbers; this file and REPORT.md were
written from the outputs as-is.

## Headline numbers (test, n=93 docs / 314 produced field values)

- Extraction: doc EM 3/93; field acc name 0.333 / address 0.183 / date
  0.753 / total 0.366; 0 pipeline failures.
- Routing p95 (frozen): accepted-field precision 0.925 (86/93 scoreable
  accepted, 4 unannotated excluded); doc auto-coverage 0.000; review 1.000;
  retry 0.000. Baselines: accept_validated 0.492 @ cov 0.634 (doc err
  0.949); accept_all 0.484 @ cov 1.000 (doc err 0.968).
- Reliability (frozen model): Brier 0.1696 / ECE10 0.0689 — nearly identical
  to validation (0.1704 / 0.0679): stable, and still "risk score, not
  calibrated probability" by the pre-registered rule.
- Latency: OCR mean 3.93 s/doc (p95 7.3 s); rules 2.8 ms; full test run
  6 m 09 s wall. Cost: $0 API (local CPU), stated with assumptions.
- Determinism: retraining on identical inputs reproduced frozen coefficients
  exactly.

## Findings recorded

- Validation-split and test-split numbers agree within a few points across
  the board — no overfitting signal in the frozen stack.
- p95 realized precision on test (0.925) is closer to target than validation
  (0.823) but still under 0.95: the honest statement is "~92–93% at ~29%
  field acceptance", not "95% achieved".
- Failure modes on test match validation's taxonomy: wrong-line totals,
  single-char OCR noise fatal under exact match (sroie:012 address:
  nq/no, gg/bg, 40770/40170), missed dates from OCR-damaged tokens.
- The five-way comparison table in REPORT.md marks the VLM row *pending* and
  the fine-tuned row *not implemented* — no fabricated cells.

## Deliverables map (spec §5 M9 → repo)

README (install/CLI/API usage, features list, readiness statement),
docs/architecture.svg, reports/benchmark_v1/REPORT.md (+ routing_test_p95,
routing_test_p85, reliability_test artifacts), docs/{datasets,evaluation,
models,reliability,routing,service,colab}.md, reproduction commands inline
in REPORT.md, limitations section explicit about production readiness.

## Test log (M9)

- 2026-10-18: full suite re-run after script changes (--eval-only, --model,
  --offset): see final report in conversation; ruff clean.

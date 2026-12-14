# VLM smoke evidence — real pretrained inference (2026-12-14)

Measured, not estimated. Files here were written by the scripts named below.
This is **not** a benchmark: the sample and the dev set are synthetic.

## Environment

- Laptop: Intel Core Ultra 5 226V, Intel Arc 130V, 16 GB RAM, Windows 11.
- `torch 2.14.1+xpu`, `transformers 5.15.0`, Python 3.11.15.
- `torch.xpu.is_available() == True`, one XPU device.
- Model: `HuggingFaceTB/SmolVLM-500M-Instruct`, 507,482,304 parameters,
  revision `753c1752602b5e739af7a7fa6947a635051897a3` (Apache-2.0).
- Weights SHA-256: `d05b567eeaf534e83d375551f068ed57b5f52d37c657197f644af5ef9db091a2`
  (1,015,025,832 bytes, verified after download).

## 1. One-document smoke (`scripts/smoke_vlm.py`)

Command:

```bash
HF_HOME=models/hf python scripts/smoke_vlm.py --device xpu --dtype float32 \
    --capture-logprobs --image examples/sample_run/sample_receipt.pdf \
    --max-new-tokens 256 --out artifacts/vlm_smoke/smolvlm500m_xpu.json
```

`smoke_pretrained_xpu.json` records:

- Device actually used: `xpu` (float32).
- Load 70.3 s; ingest 0.35 s; generation 121.8 s for 111 new tokens.
- Mean token logprob −0.122 (a generation signal, not a correctness score).
- Peak process RSS 7,630.9 MB; peak XPU allocation 2,967.7 MB.
- Raw output (leading space kept): valid JSON object with all eight keys.

Extracted: `total` 39.96, `subtotal` 37.70, `tax` 2.26 and `currency` MYR are
correct for the synthetic receipt. `supplier_name`, `supplier_address`,
`invoice_or_receipt_number` and `document_date` are **wrong**: the model copied
line-item text ("2 * NASI GORENG", "1 * ROTI BAKAR") into those fields. The
date field went to `extracted_invalid` and validation reported
`unparseable_date`. This is the real behaviour of a 500M model; no score was
invented to hide it.

## 2. Five-document synthetic dev set (`scripts/eval_dev_set.py`)

`dev_set_smolvlm_xpu.json` and `dev_set_rule_based.json`:

| Extractor | Device | Doc exact match | Field accuracy | Mean latency |
|---|---|---|---|---|
| `vlm_json` SmolVLM-500M | XPU, fp32 | 0/5 | 0.862 | 34.99 s |
| `rule_based` + tesseract | CPU | 3/5 | 1.000 | 0.36 s |

All five VLM documents completed (no crashes, valid JSON each time). The
failures are quality failures: currency was guessed on receipts that do not
print an ISO code, and unprinted fields were filled (11 false positives across
the set). The OCR baseline wins on this tiny layout because the receipts are
crisp, printed text — the case where OCR is strongest.

## 3. Full API path with the VLM (`DOCKET_EXTRACTOR=vlm_json`)

`uvicorn app.api.app:app` with `DOCKET_VLM_DEVICE=xpu`, then one multipart
upload of the same synthetic PDF:

- Upload accepted (202, job queued); job reached `completed` in 101.2 s
  (`extract` 100.8 s, `validate` 1.3 ms, `route_and_save` 24.8 ms).
- Extraction response: `supplier_name` ALIA (wrong), `document_date`
  `extracted_invalid`, `currency` MYR, `subtotal` 37.70, `tax` 2.26,
  `total` 39.96 (all validated).
- Routing: `human_review`, reason `validation_errors: ['unparseable_date']`.
- `/review/queue` listed the document. OCR was not used at all.

This was a live local server on 127.0.0.1; the server and its data directory
were removed after the check.

**What this proves:** pretrained inference works end to end on the laptop's
Intel GPU, through Docket's own backend, parsing, validation, routing, review
queue and API.
**What it does not prove:** accuracy on real receipts, or that the VLM beats
the baseline. A same-split SROIE run is the next step, and it is not done.

## Reproduce

```bash
pip install torch --index-url https://download.pytorch.org/whl/xpu
pip install -e ".[vlm,dev]"
HF_HOME=models/hf python scripts/smoke_vlm.py --device xpu --allow-download \
    --capture-logprobs --image examples/sample_run/sample_receipt.pdf
HF_HOME=models/hf python scripts/eval_dev_set.py --extractor vlm_json \
    --device xpu --out artifacts/dev_set/smolvlm_xpu
```

Run-to-run latency varies with clock and thermal state. `dev_set` images are
rendered into the output directory, so they are not committed.

# api_demo_v1 — REAL end-to-end API demo (synthetic document)

Transcript of an actual uvicorn run on 2026-10-18 in the dev sandbox
(Linux, CPU, 1 GB RAM, tesseract 5.3.0), using:
- the M5 reliability model (`reports/reliability_v1/model.json`)
- the p95 routing policy (`configs/routing/sroie_rulebased_p95.json`,
  thresholds selected on the calibration split)
- the synthetic sample receipt (`scripts/make_sample_receipt.py`) — invented
  merchant/amounts, no real data.

What it shows (all real responses, nothing edited except trimming):
- health probe reporting engine + model status
- upload -> 202 job -> completed with per-stage timings (OCR 2.6 s)
- resubmission of identical bytes -> different job, SAME document_id
  (content-addressed dedupe)
- routing to human_review with per-field risk scores (note `currency: 0.0` —
  SROIE never annotates currency, so the model never saw that field; unknown
  field types route to review instead of being trusted)
- review correction (total 39.96 -> 40.00) with the original prediction
  preserved in the audit entry and `evidence.method: human_review`
- rejections: .exe upload -> 415, unparseable correction -> 422,
  unknown job -> 404

Bug found by this demo (fixed): concurrent PDF renders from two background
tasks segfaulted libpdfium (dmesg: general protection in libpdfium.so).
Processing is now serialized with a lock in DocketService — also the right
call for RAM on the 16 GB target machine.

Reproduce: see docs/service.md. The Streamlit UI boots and serves
(verified headless, index 200); interactive use needs a browser session.

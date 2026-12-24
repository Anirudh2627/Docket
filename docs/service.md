# API service & review UI (Milestone 8)

Local-first FastAPI service + Streamlit review UI over one SQLite file.
No Redis, no Celery, no database server: jobs run as FastAPI background
tasks, serialized by a lock (OCR and PDF rendering are the RAM-heavy parts;
concurrent pdfium renders were observed to segfault — one document at a
time is both safer and enough for a local demo).

## Run it

```bash
pip install -e ".[api,ui]"          # fastapi + uvicorn + python-multipart + streamlit
# add ".[dev]" for the test suite (pytest, ruff, httpx)
# tesseract binary required for processing (see README installation)

export DOCKET_DATA=artifacts/api                 # sqlite + uploads + work dir
export DOCKET_ROUTING_POLICY=configs/routing/sroie_rulebased_p95.json
export DOCKET_RELIABILITY_MODEL=reports/reliability_v1/model.json
export DOCKET_KEEP_WORK=1                        # keep rendered PDF pages for the UI
uvicorn app.api.app:app --port 8000              # API
streamlit run ui/review_app.py                   # review UI (same env)
```

Without `DOCKET_ROUTING_POLICY`/`DOCKET_RELIABILITY_MODEL` the service still
runs: routing falls back to the accept-if-validated baseline (no scores).

### Selecting the extractor (OCR fallback stays available)

`rule_based` (OCR) is the default. Other options are `deterministic` (OCR +
context-aware financial extractor), `vlm_json` (image-only VLM),
`vlm_ocr_assisted` (OCR-assisted VLM with evidence grounding) and
`ocr_vlm_fusion` (deterministic OCR + VLM with evidence-aware per-field
fusion). To process uploads with a VLM-backed extractor:

```bash
export DOCKET_EXTRACTOR=deterministic      # no model needed
export DOCKET_EXTRACTOR=ocr_vlm_fusion     # or vlm_json / vlm_ocr_assisted
export DOCKET_VLM_PRESET=qwen3_vl          # or smolvlm; sets model, revision, prompt
# Optional overrides: DOCKET_VLM_MODEL_ID, DOCKET_VLM_REVISION,
# DOCKET_VLM_DEVICE (cpu|xpu|cuda|auto), DOCKET_VLM_DTYPE,
# DOCKET_VLM_PROMPT_STYLE, DOCKET_VLM_MAX_NEW_TOKENS,
# DOCKET_VLM_MAX_IMAGE_EDGE (0 disables resize),
# DOCKET_VLM_CPU_FALLBACK=1 for CPU fallback when xpu/cuda is unavailable
# DOCKET_VLM_ALLOW_DOWNLOAD=1 only for an explicit first download
pip install -e ".[vlm,api]"
uvicorn app.api.app:app --port 8000
```

An example environment file is in `configs/sprint7.env.example`. One
extractor instance is built per process, so weights load lazily on the first
job and are reused. Without `DOCKET_VLM_ALLOW_DOWNLOAD=1` the backend uses
cached weights only and fails clearly when they are missing; OCR-only
backends never load or download a model. Unset `DOCKET_EXTRACTOR` to return
to `rule_based`; extraction backends share ingestion, validation, reliability
scoring and routing unchanged. Qwen3-VL-2B needs manual installation; see
`docs/sprint7.md` for setup. The Sprint 8 calibration experiment ran it on an
Intel Arc XPU (see `reports/sprint8/calibration_experiment.md`).

`vlm_ocr_assisted` runs OCR first, passes only field-relevant OCR lines plus
the image to the VLM, verifies each value's evidence against the real OCR
text, and marks unsupported or conflicting values `needs_review`. Each field
carries `evidence.source_type` (`ocr`, `vlm` or `ocr_assisted_vlm`) and
`evidence.evidence_found` (`true`, `false` or `null` when not checked). The
runtime router requires grounded evidence by default (`require_evidence=true`).
An explicitly configured baseline policy can set `"require_evidence": false`
to replay the old status-only rule; `needs_review` values always route to
human review.

## Endpoints

| Method | Path | Purpose |
|---|---|---|
| GET | `/health` | liveness + OCR engine availability + model loaded |
| POST | `/documents` | multipart upload → `202 {job_id}` (size cap, extension allow-list, magic-byte sniff before storage) |
| GET | `/jobs/{job_id}` | queued/processing/completed/failed + failure stage/reason + per-stage timings |
| GET | `/documents/{id}/extraction` | ExtractedDocument JSON + routing decision/scores + review trail |
| GET | `/review/queue` | documents routed `human_review`, with reasons and reviewed flag |
| POST | `/review/{id}/decisions` | `{reviewer, decisions:[{field, action: accept|correct, corrected_value?, comment?}]}` — corrections are type-parsed and refused (422) when unparseable |

A real transcript of the full cycle (including rejections) is committed in
`reports/api_demo_v1/`.

## Review semantics

- **accept**: predicted value stands; status becomes `validated`, evidence
  marked `human_review:accepted`.
- **correct**: reviewer text is parsed with the same normalization as the
  pipeline (dates, decimals, ISO currency); unparseable corrections are
  rejected with 422 — a typo never becomes a silently wrong value. The field
  value is replaced, evidence marked `human_review`.
- Every decision appends an immutable audit row: original status/value/raw,
  correction, reviewer, comment, timestamp. Model prediction and reviewer
  correction are stored and displayed as separate things, forever.
- Each review is bound to the extraction run (`documents.job_id`) and the exact
  reviewed field state. Reprocessing creates a new run, so old reviews stay in
  the audit history but do not authorize the new extraction. Legacy review
  rows without version metadata never authorize routing.
- After a review the document is re-routed; the queue reflects reality.

## Security & privacy (as implemented, not aspirational)

- Uploads: size cap (`DOCKET_MAX_UPLOAD_MB`, default 25), extension
  allow-list, magic-byte verification both at submit (fast 415) and ingest
  (full validation). Stored files are renamed to a content-hash — user
  filenames never touch the filesystem (path traversal is a non-issue;
  tested).
- Responses are JSON only; nothing uploaded is ever rendered as HTML. The UI
  shows page images via `st.image` (pixels, not markup) and never uses
  `unsafe_allow_html`.
- Document text is not logged (log lines carry ids, sizes, statuses).
- Uploaded documents and the SQLite DB live under `artifacts/` — gitignored.
  Retention: uploads are kept (they back the stored renders/audit) until you
  delete them; for a cleanup policy run e.g.
  `find artifacts/api/uploads -mtime +30 -delete` and drop the matching DB
  rows. This is a local demo, not a multi-tenant service: there is no auth
  (add a reverse proxy/gateway if you expose it — documented limitation).
- OCR text and document content are treated as untrusted data end-to-end
  (extraction prompts frame images as data; parser accepts only schema keys).

## Streamlit UI

Pages: **Submit document** (upload → process → result), **Review queue**
(human_review documents with routing reasons), **Open document** (by id).
The document view shows: page image with evidence bounding boxes drawn,
per-field model prediction vs current value (clearly labeled), status, risk
score, route decision, evidence (source text, locator, OCR confidence),
validation issues, accept/correct controls with reviewer name, and the full
audit trail. Pure display/logic helpers live in `ui/ui_helpers.py` and are
unit-tested without streamlit.

## Known limitations

- Background tasks are in-process: restarting uvicorn mid-job loses the
  in-flight job (it stays `processing` in the DB; resubmission dedupes by
  content hash, so recovery is cheap). A real deployment needs a durable
  worker — deliberately not built until there's a demonstrated need.
- No auth, no rate limiting (local demo scope).
- PDF page renders are deleted after processing unless `DOCKET_KEEP_WORK=1`;
  the UI then shows the uploaded image or a notice.

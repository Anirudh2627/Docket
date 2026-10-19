# Colab / GPU runs (M4 comparison, M7 LoRA)

The dev sandbox has ~1 GB RAM and no GPU (measured, Milestone 4), so
pretrained-VLM work runs on free Colab (T4) or the 16 GB Windows machine.
Everything here is explicit-download, pinned-revision, and reproducible.

## Setup (Colab notebook)

```python
!apt-get -qq install tesseract-ocr            # only if also running rule_based
!git clone <your-fork-url> docket             # or mount Drive
%cd docket
!pip install -e ".[dev,vlm,exp]"              # torch preinstalled on Colab (CUDA)
```

## M4 comparative evaluation: Qwen2.5-VL-3B on the SAME validation split

License note (verified 2026-10-16): Qwen2.5-VL-3B-Instruct is under the
**Qwen RESEARCH LICENSE — non-commercial, research/evaluation only**. Fine
for these experiments; never bundle it in a commercial product. The
Apache-2.0 alternative is SmolVLM (500M/2.2B).

```bash
# data + manifest: download SROIE mirror, regenerate the manifest with the
# SAME seed/config (configs/splits/sroie_default.json) so split ids match,
# or copy experiments/splits/sroie_v1.manifest.json from the dev machine.

export HF_HOME=$PWD/models/hf                 # disk-backed, gitignored
python scripts/run_evaluation.py --dataset sroie \
    --root data/raw/sroie-mirror/data \
    --split-manifest experiments/splits/sroie_v1.manifest.json \
    --split validation --out-dir experiments/runs/sroie_val_qwen25vl3b_v1 \
    --extractor vlm_json \
    --vlm-model-id Qwen/Qwen2.5-VL-3B-Instruct \
    --vlm-revision 66285546d2b821cf421d4f5eb2576359d3770cd3 \
    --vlm-device cuda --vlm-dtype bfloat16 --vlm-allow-download \
    --vlm-processor-kwarg 'max_pixels=1003520' \
    --vlm-capture-logprobs
```

Expected: ~9–10 GB VRAM in bf16 at the capped resolution (card reports
~8.5 GiB; T4 16 GB fits). Sanity-check first with one document via
`scripts/smoke_vlm.py` (real mode). Compare against
`experiments/runs/sroie_val_rulebased_v2` — same 62 documents, same harness;
run configs must show the same manifest `assignment_hash`.

CPU alternative (16 GB Windows machine, slow — minutes/document):
SmolVLM-500M-Instruct per docs/models.md section B.

## M7 LoRA smoke plan (deferred — blocked on GPU, non-blocking by design)

Status: **not attempted in the sandbox** (1 GB RAM, no CUDA). Plan of record
so it's a deliberate experiment later, not an afterthought:

1. Task: SROIE 4-field extraction with SmolVLM-500M (Apache-2.0, small
   enough for T4 with 4-bit QLoRA; peft + bitsandbytes).
2. Data: train split only (373 docs), formatted as image → JSON target using
   the exact M4 prompt/schema (docket-vlm-prompt/1.0) so evaluation is
   comparable; calibration/validation untouched for fitting.
3. Budget check before training: T4 16 GB, QLoRA 4-bit ≈ 3–4 GB + activations
   at reduced image resolution; batch 1–2 with grad accumulation; 1–2 epochs.
4. Smoke test first: 8 examples, 20 steps, verify loss decreases and the
   checkpoint reloads — record exact model revision, peft/transformers
   versions, seed.
5. Success criterion: held-out improvement over the zero-shot same-model
   baseline on the validation split (field accuracy + doc EM), or a clearly
   explained trade-off. Training loss alone proves nothing.
6. Fallback if it doesn't fit: freeze vision tower + LoRA on the language
   adapter only, or drop to SmolVLM-256M; if still infeasible, document and
   stop — M7 explicitly must not block the project.

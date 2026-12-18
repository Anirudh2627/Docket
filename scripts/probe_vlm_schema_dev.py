"""Probe SmolVLM schema adherence on a few development documents.

Development subset only. No held-out evaluation documents are read.
Outputs raw generations and simple parse diagnostics so we can see whether
the model follows the Docket schema, returns CORD-style menu JSON, or
truncates. This is an investigation, not a benchmark.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from app.extraction.vlm.backend import HuggingFaceVlm, VlmConfig  # noqa: E402
from app.extraction.vlm.parsing import VlmOutputParseError, parse_vlm_output  # noqa: E402
from app.extraction.vlm.prompts import build_extraction_prompt  # noqa: E402
from app.ingestion.datasets import get_adapter  # noqa: E402
from app.ingestion.splits import load_manifest  # noqa: E402

STRICT_FLAT_PROMPT = """\
Read the receipt image. Return only ONE flat JSON object with exactly these keys:
supplier_name, supplier_address, invoice_or_receipt_number, document_date,
currency, subtotal, tax, total.
Use null when a value is not printed. Amounts are plain decimal strings.
Do not output a menu. Do not output line items. Do not output nested objects.
Do not add markdown or explanation.
"""
TOTAL_ONLY_PROMPT = """\
Read the receipt image. Return only JSON with one key: {"total": "..."}.
Use the final payable total. If total is not printed, use null.
Do not output a menu, items, or any other keys.
"""
PLAIN_TOTAL_PROMPT = """\
Read the receipt image. What is the final total amount payable?
Reply with only the number, or the word null. Do not output JSON or a menu.
"""


def _diagnose(text: str) -> dict:
    out: dict = {"raw_prefix": text[:400], "length": len(text)}
    try:
        parsed = parse_vlm_output(text, model_id="probe")
        out["parse"] = "ok"
        out["keys"] = sorted(parsed.fields)
        out["produced_fields"] = {
            k: str(v.value)
            for k, v in parsed.fields.items()
            if v.value is not None
        }
    except VlmOutputParseError as e:
        out["parse"] = "error"
        out["reason"] = e.reason
    out["mentions_menu"] = '"menu"' in text
    out["mentions_line_items"] = '"line_items"' in text
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--manifest",
        type=Path,
        default=Path("reports/sprint5_cord/cord_split_manifest.json"),
    )
    ap.add_argument("--root", type=Path, default=Path("data/raw/cord-v2-local"))
    ap.add_argument("--docs", type=int, default=3)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--device", default="xpu")
    args = ap.parse_args(argv)

    manifest = load_manifest(args.manifest)
    dev_ids = list(manifest["splits"]["dev"])[: args.docs]
    adapter = get_adapter("cord")
    by_id = {r.document_id: r for r in adapter.load_all(args.root)}
    records = [by_id[i] for i in dev_ids]

    cfg = VlmConfig(
        model_id="HuggingFaceTB/SmolVLM-500M-Instruct",
        device=args.device,
        dtype="float32",
        max_new_tokens=256,
        allow_download=False,
    )
    model = HuggingFaceVlm(cfg)
    model.load()

    variants = [
        ("baseline_256", build_extraction_prompt(), 256),
        ("strict_flat_256", STRICT_FLAT_PROMPT, 256),
        ("strict_flat_512", STRICT_FLAT_PROMPT, 512),
        ("total_only_256", TOTAL_ONLY_PROMPT, 256),
        ("plain_total_64", PLAIN_TOTAL_PROMPT, 64),
    ]
    results = []
    for rec in records:
        assert rec.image_path is not None
        for name, prompt, max_tokens in variants:
            cfg2 = VlmConfig(
                model_id=cfg.model_id,
                device=args.device,
                dtype="float32",
                max_new_tokens=max_tokens,
                allow_download=False,
            )
            model2 = HuggingFaceVlm(cfg2, model=model._model, processor=model._processor)
            model2._device = model._device
            gen = model2.generate([rec.image_path], prompt)
            diag = _diagnose(gen.text)
            results.append(
                {
                    "document_id": rec.document_id,
                    "variant": name,
                    "max_new_tokens": max_tokens,
                    "new_tokens": gen.new_tokens,
                    "duration_ms": round(gen.duration_ms, 1),
                    "text": gen.text,
                    "diagnostics": diag,
                }
            )
            print(
                f"{rec.document_id} {name}: parse={diag['parse']} "
                f"menu={diag['mentions_menu']} tokens={gen.new_tokens} "
                f"{gen.duration_ms:.0f}ms",
                flush=True,
            )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(
        json.dumps(
            {
                "split": "dev",
                "document_ids": dev_ids,
                "model": model.describe(),
                "variants": [v[0] for v in variants],
                "results": results,
            },
            indent=2,
            ensure_ascii=False,
        )
        + "\n",
        encoding="utf-8",
    )
    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

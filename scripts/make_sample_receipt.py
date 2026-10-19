"""Generate the SYNTHETIC sample receipt used for examples/sample_run.

This produces an invented receipt PDF (reportlab, vector text) so the whole
pipeline can be demonstrated end-to-end without touching any real dataset or
private document. Output is deterministic for a fixed reportlab version.

Usage:
    python scripts/make_sample_receipt.py --out examples/sample_run/sample_receipt.pdf
"""

from __future__ import annotations

import argparse
from pathlib import Path

LINES = [
    "SYNTHETIC TEST MART SDN BHD",
    "NO.1, JALAN UJIAN 1, TAMAN SINTETIK",
    "81100 JOHOR BAHRU, JOHOR.",
    "TEL: 07-123 4567",
    "RECEIPT NO: ST-2026-000123",
    "DATE: 15/03/2026    TIME: 18:42",
    "CASHIER: ALIA",
    "--------------------------------",
    "2 x NASI GORENG           24.00",
    "1 x ICE LEMON TEA          8.50",
    "1 x ROTI BAKAR             5.20",
    "--------------------------------",
    "SUBTOTAL                  37.70",
    "GST 6%                     2.26",
    "TOTAL RM                  39.96",
    "CASH                      50.00",
    "CHANGE                    10.04",
    "--------------------------------",
    "TERIMA KASIH, SILA DATANG LAGI",
]


def make_receipt_pdf(path: Path) -> Path:
    from reportlab.pdfgen import canvas

    page_size = (340.0, 640.0)
    path.parent.mkdir(parents=True, exist_ok=True)
    c = canvas.Canvas(str(path), pagesize=page_size)
    y = page_size[1] - 36
    for line in LINES:
        c.setFont("Courier-Bold", 11)
        c.drawString(24, y, line)
        y -= 20
    c.save()
    return path


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--out", type=Path, default=Path("examples/sample_run/sample_receipt.pdf")
    )
    args = ap.parse_args(argv)
    out = make_receipt_pdf(args.out)

    from app.common.hashing import file_sha256

    print(f"wrote {out} ({out.stat().st_size} bytes, sha256={file_sha256(out)[:16]}...)")
    print("NOTE: this receipt is SYNTHETIC (invented merchant and amounts).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

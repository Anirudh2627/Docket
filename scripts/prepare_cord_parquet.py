"""Convert official CORD v2 parquet shards into the adapter's local layout.

The Hugging Face mirror ``naver-clova-ix/cord-v2`` stores each split as
parquet rows with an ``image`` struct and a JSON ``ground_truth`` string. The
CORD adapter reads one JSON annotation plus one image per document, so this
script writes:

    <out>/<split>/annotations/<stem>.json
    <out>/<split>/images/<stem>.png
    <out>/provenance.json

It never downloads data and never touches the sealed test split unless the
caller explicitly passes a test parquet. Document IDs are derived from the
official split and the parquet row index, so they are stable for a fixed
source file. The provenance file records the source SHA-256, row count and
per-document image/annotation hashes.

Usage:
    python scripts/prepare_cord_parquet.py \
        --parquet data/raw/cord-v2-parquet/data/validation-...parquet \
        --split valid --out data/raw/cord-v2-local
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from app.common.hashing import file_sha256  # noqa: E402

SPLIT_ALIASES = {
    "train": "train",
    "valid": "valid",
    "validation": "valid",
    "test": "test",
}


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _document_stem(split: str, shard: int, row: int) -> str:
    return f"cord_{split}_s{shard}_{row:05d}"


def convert(
    parquet_path: Path,
    *,
    split: str,
    out_root: Path,
    shard: int = 0,
    limit: int | None = None,
) -> dict[str, Any]:
    import pyarrow.parquet as pq

    split = SPLIT_ALIASES.get(split, split)
    table = pq.read_table(parquet_path)
    if "image" not in table.column_names or "ground_truth" not in table.column_names:
        raise ValueError(
            "expected parquet columns 'image' and 'ground_truth', got "
            f"{table.column_names}"
        )
    n_rows = table.num_rows if limit is None else min(limit, table.num_rows)
    ann_dir = out_root / split / "annotations"
    img_dir = out_root / split / "images"
    ann_dir.mkdir(parents=True, exist_ok=True)
    img_dir.mkdir(parents=True, exist_ok=True)

    docs: list[dict[str, Any]] = []
    for row in range(n_rows):
        image = table["image"][row].as_py()
        image_bytes = image.get("bytes") if isinstance(image, dict) else None
        if not image_bytes:
            raise ValueError(f"row {row} has no image bytes")
        raw_gt = table["ground_truth"][row].as_py()
        if not isinstance(raw_gt, str):
            raise ValueError(f"row {row} ground_truth is not a string")
        parsed = json.loads(raw_gt)
        gt_parse = parsed.get("gt_parse")
        if not isinstance(gt_parse, dict):
            raise ValueError(f"row {row} has no gt_parse object")
        meta = parsed.get("meta") if isinstance(parsed.get("meta"), dict) else {}
        stem = _document_stem(split, shard, row)
        annotation = {
            "meta": {
                **meta,
                "split": split,
                "source_parquet": parquet_path.name,
                "source_shard": shard,
                "source_row": row,
            },
            "gt_parse": gt_parse,
        }
        ann_path = ann_dir / f"{stem}.json"
        img_path = img_dir / f"{stem}.png"
        ann_text = json.dumps(annotation, ensure_ascii=False, indent=2) + "\n"
        ann_path.write_text(ann_text, encoding="utf-8", newline="\n")
        img_path.write_bytes(image_bytes)
        docs.append(
            {
                "document_id": f"cord:{stem}",
                "stem": stem,
                "official_split": split,
                "source_parquet": parquet_path.name,
                "source_shard": shard,
                "source_row": row,
                "image_sha256": _sha256_bytes(image_bytes),
                "annotation_sha256": _sha256_bytes(ann_text.encode("utf-8")),
                "image_size": meta.get("image_size"),
            }
        )

    provenance_path = out_root / "provenance.json"
    existing: dict[str, Any] = {}
    if provenance_path.exists():
        existing = json.loads(provenance_path.read_text(encoding="utf-8"))
    sources = existing.get("sources", [])
    sources = [s for s in sources if s.get("parquet") != parquet_path.name]
    sources.append(
        {
            "parquet": parquet_path.name,
            "sha256": file_sha256(parquet_path),
            "bytes": parquet_path.stat().st_size,
            "official_split": split,
            "shard": shard,
            "rows_read": n_rows,
            "rows_in_file": table.num_rows,
        }
    )
    all_docs = {d["document_id"]: d for d in existing.get("documents", [])}
    all_docs.update({d["document_id"]: d for d in docs})
    provenance = {
        "dataset": "cord-v2",
        "source": "https://huggingface.co/datasets/naver-clova-ix/cord-v2",
        "license": "CC BY 4.0",
        "prepared_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "sources": sorted(sources, key=lambda s: (s["official_split"], s["shard"])),
        "documents": [all_docs[k] for k in sorted(all_docs)],
    }
    provenance_path.write_text(
        json.dumps(provenance, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    return provenance


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--parquet", type=Path, required=True)
    ap.add_argument("--split", required=True, choices=sorted(SPLIT_ALIASES))
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--limit", type=int, default=None)
    args = ap.parse_args(argv)
    if args.split == "test":
        print(
            "ERROR: the official test split is sealed; do not prepare it for "
            "development or tuning.",
            file=sys.stderr,
        )
        return 2
    provenance = convert(
        args.parquet,
        split=args.split,
        out_root=args.out,
        shard=args.shard,
        limit=args.limit,
    )
    print(
        f"prepared {len(provenance['documents'])} documents under {args.out} "
        f"({len(provenance['sources'])} source shard(s))"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

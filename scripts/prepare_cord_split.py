"""Create a split-only CORD local root from the frozen split manifest.

The adapter scans every annotation under its root. To keep development runs
from loading held-out annotations (and held-out runs from loading train
annotations), copy only the requested split's documents into a separate root.

Examples:
    python scripts/prepare_cord_split.py --split dev
    python scripts/prepare_cord_split.py --split eval --confirm-held-out
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MANIFEST = REPO_ROOT / "reports/sprint5_cord/cord_split_manifest.json"
DEFAULT_SOURCE = REPO_ROOT / "data/raw/cord-v2-local"
DEFAULT_OUT = REPO_ROOT / "data/raw"


def validate_prepare_request(split: str, confirm_held_out: bool) -> str | None:
    if split == "test":
        return "the sealed CORD test split is not available and must not be prepared."
    if split == "eval" and not confirm_held_out:
        return (
            "the eval split is the frozen 30-document held-out set. Prepare it "
            "only after the implementation is frozen, and pass --confirm-held-out."
        )
    if split not in ("dev", "eval"):
        return f"unsupported split {split!r}; use 'dev' or 'eval'."
    return None


def prepare_split_root(
    *,
    split: str,
    source_root: Path,
    out_root: Path,
    manifest_path: Path = DEFAULT_MANIFEST,
    overwrite: bool = False,
    confirm_held_out: bool = False,
) -> Path:
    """Copy only the manifest-selected documents into ``out_root``."""
    error = validate_prepare_request(split, confirm_held_out)
    if error:
        raise ValueError(error)
    if not source_root.is_dir():
        raise FileNotFoundError(f"source CORD root not found: {source_root}")
    if out_root.exists():
        if not overwrite:
            raise FileExistsError(
                f"{out_root} already exists; pass --overwrite to replace it"
            )
        shutil.rmtree(out_root)

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    split_ids = manifest["splits"][split]
    if not split_ids:
        raise ValueError(f"manifest split {split!r} is empty")
    annotations = {p.stem: p for p in source_root.rglob("*.json")}
    images = {p.stem: p for p in source_root.rglob("*.png")}
    out_root.mkdir(parents=True)

    for doc_id in split_ids:
        stem = doc_id.split("cord:", 1)[-1]
        ann = annotations.get(stem)
        img = images.get(stem)
        if ann is None or img is None:
            raise FileNotFoundError(
                f"missing source file for {doc_id}: annotation={ann}, image={img}"
            )
        dst_ann = out_root / ann.relative_to(source_root)
        dst_img = out_root / img.relative_to(source_root)
        dst_ann.parent.mkdir(parents=True, exist_ok=True)
        dst_img.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(ann, dst_ann)
        shutil.copy2(img, dst_img)

    copied_ann = list(out_root.rglob("*.json"))
    copied_img = list(out_root.rglob("*.png"))
    if len(copied_ann) != len(split_ids) or len(copied_img) != len(split_ids):
        raise RuntimeError(
            f"split root integrity check failed: {len(copied_ann)} annotations, "
            f"{len(copied_img)} images, expected {len(split_ids)}"
        )
    return out_root


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--split", default="dev", choices=["dev", "eval", "test"])
    ap.add_argument("--source-root", type=Path, default=DEFAULT_SOURCE)
    ap.add_argument("--out-root", type=Path, default=None)
    ap.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--confirm-held-out", action="store_true")
    return ap


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    error = validate_prepare_request(args.split, args.confirm_held_out)
    if error:
        print(f"ERROR: {error}", file=sys.stderr)
        return 2
    out_root = args.out_root or (DEFAULT_OUT / f"cord-{args.split}-only")
    try:
        result = prepare_split_root(
            split=args.split,
            source_root=args.source_root,
            out_root=out_root,
            manifest_path=args.manifest,
            overwrite=args.overwrite,
            confirm_held_out=args.confirm_held_out,
        )
    except (OSError, ValueError, RuntimeError) as e:
        print(f"ERROR: {e}", file=sys.stderr)
        return 2
    print(f"prepared {args.split} root: {result}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

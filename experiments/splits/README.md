# Split manifests

A split manifest is research data: it fixes which documents every reported
number was computed on. `sroie_v1.manifest.json` is committed deliberately.
It contains document ids and hashes only, never images or document text.

## sroie_v1 provenance

| Item | Value |
|---|---|
| Dataset | SROIE (ICDAR 2019) |
| Mirror | https://github.com/zzzDavid/ICDAR-2019-SROIE |
| Mirror commit | `27be4271b251c256f695acbade9a801bffe85994` (master) |
| Snapshot archive SHA-256 | `48563eb9472b5774512aaca716d789f29ef407fb19fe47a4771e8646abb9593a` |
| Root used | `<archive>/data` (626 `key/*.json` + 626 `img/*` pairs) |
| Adapter | `SroieAdapter` (JSON GT; images paired by file stem) |
| Config | `configs/splits/sroie_default.json` (seed 42, 60/15/10/15, require image) |
| Records loaded | 626 |
| Duplicate images excluded | 5 (recorded in `excluded` with `duplicate_of`) |
| Kept documents | 621 |
| Counts | train 373 / calibration 93 / validation 62 / test 93 |
| `assignment_hash` | `613599c19523ba64e4a8cfd60079cb85190ac8cbcbf53705a2f63520abcfadc2` |
| `candidate_ids_hash` | `2fbeb2436013169b08c4e822bd0bfc46ba0ff28410b11f8522d2c8b72a6b9bd6` |

The `assignment_hash` matches the value recorded in the historical routing and
benchmark artifacts. It was reproduced on 2026-12-12 from the pinned snapshot;
a second generation produced identical splits, candidate hash, and assignment
hash (only `created_at` differs).

Regenerate exactly:

```bash
git clone https://github.com/zzzDavid/ICDAR-2019-SROIE data/raw/sroie-mirror
git -C data/raw/sroie-mirror checkout 27be4271b251c256f695acbade9a801bffe85994
python scripts/make_splits.py --config configs/splits/sroie_default.json \
    --root data/raw/sroie-mirror/data \
    --out experiments/splits/sroie_v1.manifest.json
```

If the hash differs, stop: the document set is not the historical one, and
results are not comparable.

## License

SROIE is competition data for research use; the mirror's code is MIT. Raw
images and annotations stay outside Git (see `.gitignore` and
`docs/datasets.md`).

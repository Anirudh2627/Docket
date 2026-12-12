# Synthetic dataset fixtures

These files are invented for tests. They mirror the annotation *shapes* of
SROIE (ICDAR 2019) and CORD v2, but contain **no real dataset content** and
must never be used as a benchmark.

- `sroie_sample/` — 5 JSON GT files, 1 4-line TXT GT file, and one ICDAR box
  annotation under `box/` (must be skipped).
- `cord_sample/` — 2 `gt_parse` annotations plus 1 JSON without `gt_parse`
  (must be counted as skipped).

Images are generated deterministically by `tests/conftest.py`
(`sroie_fixture_dir`, `cord_fixture_dir`), so no binary files are committed.
The fixtures deliberately include: a byte-identical image pair, a record
without an image, empty GT strings, unparseable date/amount values, an unknown
GT key, ambiguous dates, and CORD-only quirks (`40,000.`, `1 x`, `void_menu`,
submenu keys, `othersvc_price`, payment extras).

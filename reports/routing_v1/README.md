# routing_v1 — REAL routing evaluation (SROIE validation, 62 docs)

Policy: thresholds selected on the CALIBRATION split at 95% target precision
(`configs/routing/sroie_rulebased_p95.json`), model `reports/reliability_v1`.
Run 2026-10-16 via `scripts/evaluate_routing.py` (commands in
docs/routing.md). Test split untouched.

Headline: doc auto-approval coverage 0.000; accepted-field precision 0.823
(vs 0.481 accept_validated / 0.467 accept_all baselines); review rate 1.000.
At the 95% precision bar this baseline automates only the date field — the
extractor, not the router, is the bottleneck. Full numbers, denominators and
the threshold sweep: `routing_summary.json`; interpretation: docs/routing.md.

Files: `decisions.jsonl` (per-doc audit trail with reasons),
`routing_summary.json`; `routing_coverage_risk.png` is written locally when
matplotlib is installed and is **not committed**.
Sibling directory `../routing_v1_p85/` holds the 85%-target operating point.

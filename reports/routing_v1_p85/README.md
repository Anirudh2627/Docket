# routing_v1_p85 — second operating point (85% precision target)

Same pipeline as ../routing_v1 but thresholds selected on calibration at
target 0.85 (`configs/routing/sroie_rulebased_p85.json`). Both operating
points were fixed from calibration data before evaluating; neither was
tuned on validation. Realized on validation (62 docs): strict doc coverage
0.016 / business-gated 0.048, accepted-field precision 0.829, approved-doc
error rate 0.000 (1 doc, strict) / 0.667 (3 docs, business). Details and
metric definitions: docs/routing.md.

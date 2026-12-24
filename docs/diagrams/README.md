# Diagram sources

Editable Mermaid sources for the Docket documentation visuals.

| Source | Rendered preview | Purpose |
|---|---|---|
| [`architecture.mmd`](architecture.mmd) | [`../assets/architecture.png`](../assets/architecture.png) | End-to-end pipeline and the three separate decisions: reliability score, evidence gate, routing |
| [`extraction-flow.mmd`](extraction-flow.mmd) | [`../assets/extraction-flow.png`](../assets/extraction-flow.png) | OCR-first front end, five extraction backends, evidence states and fusion |
| [`evidence-routing.mmd`](evidence-routing.mmd) | [`../assets/evidence-routing.png`](../assets/evidence-routing.png) | Field/document gates and why a model score cannot override missing evidence |
| [`evaluation-protocol.mmd`](evaluation-protocol.mmd) | [`../assets/evaluation-protocol.png`](../assets/evaluation-protocol.png) | Frozen CORD v2 partitions, one validation, one held-out eval |
| [`reliability-evaluation.mmd`](reliability-evaluation.mmd) | [`../assets/reliability-evaluation.png`](../assets/reliability-evaluation.png) | How correctness, calibration, ranking and risk-coverage are measured |

The PNG previews in `docs/assets/` use a fixed 16:9 layout with readable labels. The four experiment plots in that folder are copied unchanged from the frozen Sprint 8 outputs under `reports/sprint8/`.

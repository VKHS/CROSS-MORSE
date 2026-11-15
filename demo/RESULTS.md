# CPU execution: results

> **CPU execution on public data.** Every artifact was produced by the repository's own lifecycle and runners on hosted CPU runners; [README.md](README.md) describes the data, the settings and how the execution was produced. The paper's printed values are the measurements of its full-scale GPU runs.

Release: [demo-artifacts](https://github.com/VKHS/CROSS-MORSE/releases/tag/demo-artifacts); [release/demo_artifacts.json](../release/demo_artifacts.json) records each artifact's identities and asset hashes.

## Tables and figures rebuilt with `make demo-paper`

- From the release, each labelled as the CPU execution on public data:
  - Paper: Figure 6, Table 1, Table 2
  - Supplementary: Figure S1, Figure S3, Figure S5, Figure S13, Figure S14, Figure S15, Figure S19, Table S4, Table S5, Table S5c, Table S5d, Table S6c, Table S7, Table S12, Table S12b, Table S12c, Table S13, Table S16, Table S16b, Table S18, Table S19, Table S20, Table S22, Table S25, Table S26, Table S26b, Table S27, Table S29, Table S30, Table S45, Table S46, Table S46b, Table S48
- From the repository's own sources (protocol and analytical displays):
  - Paper: Figure 1
  - Supplementary: Figure S11, Table S1, Table S2, Table S3, Table S5b, Table S6, Table S6b, Table S8, Table S9, Table S10, Table S11, Table S24, Table S28b, Table S31, Table S32, Table S35, Table S36, Table S38, Table S39, Table S40
- Supplementary builds from the release's record sets and campaign: PASS.

`make demo-paper` writes the complete reconstruction report to its workspace.

## Artifacts in the release

- Lifecycle runs: `run:ogbn-arxiv`, `run:ogbn-proteins`, `run:ogbn-products`, `run:Roman-empire`, `run:PascalVOC-SP`, `run:COCO-SP`, `run:Peptides-func`
- Measurement-record sets: `records:band_bound_tightness`, `records:budget_matched`, `records:buffer_sensitivity`, `records:cross_backbone`, `records:decision_traces`, `records:depth_diagnostics`, `records:ensemble_grid`, `records:ensemble_grid_scores`, `records:factorials`, `records:horizon_beam_sweep`, `records:input_gate`, `records:inserted_site`, `records:mechanism_contrasts`, `records:negative_controls`, `records:nominal_time`, `records:oracle_dispersion`, `records:reliability_diagnostics`, `records:runtime_scaling`, `records:sensitivity_grids`, `records:sensor_parameters`, `records:timing_anchors`, `records:tube_audit`
- Campaigns: `campaign:budget`
- Environment capture of the CPU runner: `environment:gpu`

## Lifecycle runs

| Dataset | Data |
|---|---|
| ogbn-arxiv | deterministic subset: a METIS part of the official graph, with every induced edge |
| ogbn-proteins | deterministic subset: for each official role, the METIS part of the official graph holding most of its nodes |
| ogbn-products | deterministic subset: a METIS part of the official graph, with every induced edge |
| Roman-empire | complete official graph, one run per official split |
| PascalVOC-SP | deterministic subset: the first graphs of each official split |
| COCO-SP | deterministic subset: the first graphs of each official split |
| Peptides-func | deterministic subset: the first graphs of each official split |

Every run executed the lifecycle stages from this checkout on a hosted CPU runner (demo-runs.yml), with the configurations of demo/configure.py (the pilot settings, fp32 plant).

## Record sets and campaigns

The record sets and campaigns come from the repository's own production graph (scripts/paper_outputs.py, planned with `--allow-fixture --device cpu`), executed on hosted CPU runners by demo/execute.py, and from further graphs, each planned for its artifacts alone in its own work directory: `horizon_beam_sweep`, `records:runtime_scaling`, `records:timing_anchors`, `records:decision_traces`, `records:reliability_diagnostics`, `records:mechanism_contrasts`, `campaign:budget`, `records:budget_matched` (demo/merge_maps.py added them to the main graph's map). The plans record their declared choices ([README.md](README.md#recorded-execution-choices)); demo/publish-request.json names the workflow runs.

## Artifacts outside the release

Each artifact outside the release, with its reason:

- `campaign:confirmation`: The S14 family is planned without Roman-empire (declared choice, demo/README.md): assemble_s14 assembles only a complete family, and check_campaign admits only a non-synthetic campaign of every dataset.
- `records:action_gap_audit`: The audit scores the decisions of a closed-loop deployed rule; the CPU runs deployed open-loop rules, so the exporter writes no set.
- `records:baselines`: The external comparisons of E12 run the pinned upstream studies and adapters that the author supplies.
- `records:confirmation_contrasts`: Reads campaign:confirmation (above).
- `records:confirmation_sensitivity`: Reads campaign:confirmation (above).
- `records:module_ablations`: The exporter writes only the complete set of the S17 module-ablation measurements; its last measurement job reads every sealed variant lifecycle run of its parent, more than a hosted runner's disk holds.

Generated by `demo/report.py` in the publishing workflow.

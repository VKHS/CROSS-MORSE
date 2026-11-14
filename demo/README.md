# CPU execution on public data

This directory documents the execution of the CROSS-MORSE pipeline on public data on
GitHub-hosted CPU runners: the lifecycle runs, measurement records and campaigns with
their checkpoints, predictions, propensity-logged trajectories, split and seed manifests,
environment records and statistical outputs, and the reconstruction of the tables and
figures from them.

The runs use this repository's code with the dataset selections and settings described
below. The [release manifest](../release/demo_artifacts.json) records every artifact's
identity and download links; [published/](published/) holds the views derived from the
release.

## Verify and reconstruct

```bash
make demo-paper        # download and verify the release assets, then rebuild the tables and figures
make demo-status       # the release inventory
```

`make demo-paper` calls `scripts/reconstruct_paper.py --demo` and writes its workspace
to `../cm-demo-paper`. `make paper` performs the same reconstruction on the paper's
measured outputs (release `paper-artifacts`).

## What the release holds

The release `demo-artifacts` holds the lifecycle runs with their checkpoints, predictions
and propensity-logged trajectories, the measurement-record sets, the E3-E6 campaign and the
environment capture of the CPU runner. The artifacts that need the author's resources (the
external comparisons of E12, and the S14 confirmation campaign with the record sets that read
it) and the sets the CPU runs do not produce are outside the release. [RESULTS.md](RESULTS.md)
lists each artifact, with the reason for those outside the release, and each rebuilt table
and figure.

## Data and settings

Roman-empire runs on its complete official graph with all its official splits; the other
datasets run on deterministic subsets of their official data, whose complete graphs exceed a
hosted runner's time or memory. [data.py](data.py) defines each subset, loads the official
data with the runtime's own adapters (download authorized) and writes it as the trusted raw
graph NPZ that the run's configuration names in `data.graph_npz`; the run records the NPZ's
SHA-256, and `<stem>_demo.json` beside it records the rule, the sizes and the official source
files. The runtime admits a benchmark run only on the complete official graph, so a subset runs
as a declared fixture routed to its benchmark (`dataset: synthetic`,
`benchmark_dataset: <dataset>`, `profile: smoke`). Every run uses the dataset's pilot settings
([configure.py](configure.py)) with the fp32 plant that CPU execution requires.

## How it was produced

1. [demo-runs.yml](../.github/workflows/demo-runs.yml) builds the dataset subsets and runs each
   dataset's lifecycle stages (`run_cross_morse.py --device cpu`), Roman-empire as one run per
   official split. Each sealed run is kept as a workflow artifact.
2. [demo-graph.yml](../.github/workflows/demo-graph.yml) plans the repository's production graph
   on those runs (`scripts/paper_outputs.py plan --allow-fixture --device cpu`) and executes its first
   dependency level on parallel runners ([execute.py](execute.py), the same `execute` entry point as
   the Slurm workflow; tasks are shared among runners by interleaving the unfinished ones).
3. [demo-continue.yml](../.github/workflows/demo-continue.yml) executes the later levels and the
   exports. Every job restores from the earlier jobs' archives only the outputs its own tasks depend
   on ([restore.py](restore.py)); the producer code is pinned to the commit the graph was planned at,
   which `execute` and `collect` verify.
4. [demo-grid.yml](../.github/workflows/demo-grid.yml) completes the task longer than a runner's time
   limit: the PascalVOC-SP job of E14 trains its additional plants on several runners with the job's
   own training call ([grid_seeds.py](grid_seeds.py)), and the graph task then finds them complete
   and computes the member predictions.
5. Further groups of artifacts come from graphs of their own, each planned for its artifacts alone
   (`--only`) in its own work directory: the Table S29 sweep
   ([demo-sweep.yml](../.github/workflows/demo-sweep.yml)), the E3-E6 campaign, the E17 timing records,
   and the decision-log and mechanism record sets ([demo-graph.yml](../.github/workflows/demo-graph.yml)
   with `plan_options`). On the CPU device the planner runs each E3-E6 study through
   `scripts/run_budget_study.py`, the study command of the Slurm batch script.
6. [demo-publish.yml](../.github/workflows/demo-publish.yml) adds those graphs' artifacts to the main
   map ([merge_maps.py](merge_maps.py)), packs every artifact on its own
   ([pack_each.py](pack_each.py), `scripts/paper_artifacts.py pack --demo`), publishes the release
   `demo-artifacts` (`publish --demo`), rebuilds the tables and figures from the release (`make demo-paper`),
   installs the views under [published/](published/) (`derive --demo`) and writes
   [RESULTS.md](RESULTS.md).

The same steps run on any machine with the recorded CPU environment:

```bash
python -B demo/data.py --dataset ogbn-arxiv --data-root DATA --output GRAPHS/arxiv_demo.npz
python -B demo/configure.py --variant demo --dataset ogbn-arxiv --graph-npz GRAPHS/arxiv_demo.npz --output CONFIGS
python -B run_cross_morse.py --config CONFIGS/arxiv_demo.json --dataset ogbn-arxiv --data-root DATA \
    --output-dir RUNS/arxiv --device cpu --threads 4
# ... every dataset; Roman-empire: --split-index 0..9 into RUNS/roman_empire/split_NN, no subset
python -B scripts/paper_outputs.py plan --runs RUNS --work WORK --allow-fixture --device cpu --data-root DATA \
    --s14-exclude Roman-empire --horizon-sweep-profile full --horizon-sweep-ensemble 1
python -B demo/execute.py --work WORK --parallel 2
python -B scripts/paper_outputs.py collect --work WORK
# Table S29, as a graph of its own
python -B scripts/paper_outputs.py plan --runs RUNS --work WORK_S29 --allow-fixture --device cpu --data-root DATA \
    --only horizon_beam_sweep --horizon-sweep-profile full --horizon-sweep-ensemble 1 --horizon-sweep-beam 16
python -B demo/execute.py --work WORK_S29 && python -B scripts/paper_outputs.py collect --work WORK_S29
python -B demo/merge_maps.py WORK/paper-artifacts.map.json WORK_S29/paper-artifacts.map.json
```

On one machine no task needs to be split: `demo/execute.py` runs the long E14 job like any other.

## Recorded execution choices

The production graph records these in its plan (`declared_choices`):

- **S14 family without Roman-empire** (`--s14-exclude Roman-empire`). The joint S14 family needs
  the Roman-empire split runs to share one route and does not join benchmark and fixture parents,
  so its test jobs run on the dataset subsets (`cm_campaigns/s14_builder.py`,
  `cm_campaigns/confirmation.py`).
- **Swept configuration of Table S29** (`--horizon-sweep-profile full --horizon-sweep-ensemble 1
  --horizon-sweep-beam 16`). The sweep names the configuration it sweeps and holds the registered
  beam width: each of its points is a variant lifecycle of the PascalVOC-SP run's configuration.

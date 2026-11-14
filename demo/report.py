#!/usr/bin/env python3
"""Write demo/RESULTS.md: what the published CPU execution contains and how it was produced.

Everything it states comes from the sealed runs, the subset-graph records, the production plans, the CPU execution
manifest and the workspace of ``make demo-paper``.

    python -B demo/report.py --status ../cm-demo-paper.status.json --graph WORK [--graph WORK2] --runs RUNS \
        --graphs GRAPHS [--pack-failures FAILURES.json] [--notes NOTES.json] [--workspace WORKSPACE]

The first --graph is the main production graph; a further one is a graph planned for its artifacts alone
(demo-sweep.yml, demo-graph.yml with plan_options), whose artifacts demo/merge_maps.py added to the main map.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

STEMS = {"ogbn-arxiv": "arxiv", "ogbn-proteins": "proteins", "ogbn-products": "products",
         "Roman-empire": "roman_empire", "PascalVOC-SP": "pascalvoc_sp", "COCO-SP": "coco_sp",
         "Peptides-func": "peptides_func"}
PARTS = (("main", "Paper"), ("supplementary", "Supplementary"))
KINDS = (("run", "Lifecycle runs"), ("records", "Measurement-record sets"), ("campaign", "Campaigns"),
         ("environment", "Environment capture of the CPU runner"))
SCOPE = ("> **CPU execution on public data.** Every artifact was produced by the repository's own lifecycle and "
         "runners on hosted CPU runners; [README.md](README.md) describes the data, the settings and how the "
         "execution was produced. The paper's printed values are the measurements of its full-scale GPU runs.")


def read(path: Path, default=None):
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return default


def named(ids: list[str]) -> list[str]:
    """Display ids ('main:Table 1', 'supplementary:Figure S2') as one nested list line per part of the paper."""
    lines = []
    for part, title in PARTS:
        names = [i.split(":", 1)[1] for i in ids if i.split(":", 1)[0] == part]
        if names:
            lines.append(f"  - {title}: " + ", ".join(names))
    others = [i for i in ids if i.split(":", 1)[0] not in dict(PARTS)]
    if others:
        lines.append("  - " + ", ".join(others))
    return lines


def display_rows(workspace: Path | None) -> list[str]:
    """The tables and figures ``make demo-paper`` built, from its workspace (reconstruction.json): those built from
    the release and those built from the repository's own sources."""
    report = "`make demo-paper` writes the complete reconstruction report to its workspace."
    result = read(workspace / "reconstruction.json") if workspace is not None else None
    if not result:
        return [report]
    kinds = {}
    for output in result.get("outputs") or []:
        if str(output.get("id", "")).startswith("display:"):
            for display in output.get("display_ids") or []:
                kinds[display] = output.get("input_kind")
    built = [d["id"] for d in result.get("displays") or [] if d.get("generator") == "built"]
    release = [d for d in built if kinds.get(d) != "repository_sources"]
    own = [d for d in built if kinds.get(d) == "repository_sources"]
    supplement = result.get("supplementary_build") or {}
    lines = []
    if release:
        lines += ["- From the release, each labelled as the CPU execution on public data:"] + named(release)
    if own:
        lines += ["- From the repository's own sources (protocol and analytical displays):"] + named(own)
    lines += ["- Supplementary builds from the release's record sets and campaign: "
              f"{supplement.get('status', 'not run')}.", "", report]
    return lines


def release_rows(entries: list[dict]) -> list[str]:
    """The published artifacts, one line per kind."""
    ids = [entry["id"] for entry in entries]
    lines = []
    for prefix, title in KINDS:
        names = [i for i in ids if i.split(":", 1)[0] == prefix]
        if names:
            lines.append(f"- {title}: " + ", ".join(f"`{n}`" for n in names))
    others = [i for i in ids if i.split(":", 1)[0] not in dict(KINDS)]
    if others:
        lines.append("- Other: " + ", ".join(f"`{n}`" for n in others))
    return lines


def subset(record: dict | None, splits: bool) -> str:
    """The data a run used, from its subset-graph record (demo/data.py); without one, the complete official graph."""
    if not record:
        return "complete official graph" + (", one run per official split" if splits else "")
    kind = (record.get("rule") or {}).get("kind")
    if kind == "first_graphs":
        return "deterministic subset: the first graphs of each official split"
    if kind == "metis_parts_per_role":
        return ("deterministic subset: for each official role, the METIS part of the official graph holding most of "
                "its nodes")
    return "deterministic subset: a METIS part of the official graph, with every induced edge"


def run_rows(runs: Path, graphs: Path) -> list[str]:
    lines = ["| Dataset | Data |", "|---|---|"]
    for dataset, stem in STEMS.items():
        base = runs / stem
        members = [m for m in (sorted(base.glob("split_*")) or [base]) if (m / "config.json").is_file()]
        if members:
            lines.append(f"| {dataset} | {subset(read(graphs / f'{stem}_demo.json'), members[0] != base)} |")
    return lines


def graph_rows(works: list[Path]) -> list[str]:
    """Where the record sets and campaigns come from: the main production graph and the further graphs, each planned
    for its artifacts alone."""
    further = []
    for work in works[1:]:
        for name in ((read(work / "plan.json", {}) or {}).get("options") or {}).get("only") or []:
            if f"`{name}`" not in further:
                further.append(f"`{name}`")
    text = ("The record sets and campaigns come from the repository's own production graph (scripts/paper_outputs.py, "
            "planned with `--allow-fixture --device cpu`), executed on hosted CPU runners by demo/execute.py")
    if further:
        text += (", and from further graphs, each planned for its artifacts alone in its own work directory: "
                 + ", ".join(further) + " (demo/merge_maps.py added them to the main graph's map)")
    return [text + ". The plans record their declared choices ([README.md](README.md#recorded-execution-choices)); "
            "demo/publish-request.json names the workflow runs."]


def artifact_rows(works: list[Path], failures: dict, notes: dict | None = None) -> list[str]:
    """Every artifact that no graph produced, with the main graph's reason (or the publication request's note on
    it, when the graph's reason names a step rather than the cause), and those the packer refused."""
    notes = notes or {}
    plan = read(works[0] / "plan.json", {}) or {}
    mapping = read(works[0] / "paper-artifacts.map.json", {}) or {}
    produced = {key for work in works for key, value in (read(work / "paper-artifacts.map.json", {}) or {}).items()
                if not key.startswith("_") and value}
    lines = []
    for artifact in sorted(plan.get("artifacts", {})):
        if artifact in failures:
            lines.append(f"- `{artifact}`: produced, refused by the packer: {str(failures[artifact])[:400]}")
        elif artifact not in produced:
            reason = (notes.get(artifact) or (mapping.get("_awaiting") or {}).get(artifact)
                      or (plan["artifacts"][artifact] or {}).get("reason") or "")
            lines.append(f"- `{artifact}`: {str(reason)[:600]}")
    return lines


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--status", type=Path, required=True, help="the status JSON written by make demo-paper")
    parser.add_argument("--graph", type=Path, action="append", required=True,
                        help="a production work directory (the main graph first; repeatable)")
    parser.add_argument("--runs", type=Path, required=True)
    parser.add_argument("--graphs", type=Path, required=True)
    parser.add_argument("--pack-failures", type=Path, default=None,
                        help="the artifacts demo/pack_each.py could not pack, with the packer's reasons")
    parser.add_argument("--notes", type=Path, default=None,
                        help="JSON {artifact: text}: the cause of an absence the graph's reason does not state")
    parser.add_argument("--workspace", type=Path, default=None,
                        help="the workspace of make demo-paper (reconstruction.json): the displays it built")
    parser.add_argument("--output", type=Path, default=ROOT / "demo" / "RESULTS.md")
    args = parser.parse_args(argv)
    status = read(args.status, {}) or {}
    failures = (read(args.pack_failures, {}) or {}) if args.pack_failures else {}
    manifest = read(ROOT / "release" / "demo_artifacts.json", {}) or {}
    published = [a for a in manifest.get("artifacts", []) if a.get("status") == "published"]
    awaiting = [a for a in manifest.get("artifacts", []) if a.get("status") != "published"]
    lines = ["# CPU execution: results", "", SCOPE, "",
             f"Release: [{manifest.get('release_tag', 'demo-artifacts')}]({manifest.get('release_url', '')}); "
             "[release/demo_artifacts.json](../release/demo_artifacts.json) records each artifact's identities and "
             "asset hashes.", "", "## Tables and figures rebuilt with `make demo-paper`", ""]
    lines += display_rows(args.workspace)
    errors = {**(status.get("generator_errors") or {}), **(status.get("module_errors") or {})}
    if errors:
        lines += [""] + [f"- Generator error: `{name}`: {str(error)[:400]}" for name, error in sorted(errors.items())]
    lines += ["", "## Artifacts in the release", ""] + release_rows(published)
    lines += ["", "## Lifecycle runs", ""] + run_rows(args.runs, args.graphs)
    lines += ["", "Every run executed the lifecycle stages from this checkout on a hosted CPU runner (demo-runs.yml), "
              "with the configurations of demo/configure.py (the pilot settings, fp32 plant).", "",
              "## Record sets and campaigns", ""] + graph_rows(args.graph)
    rows = artifact_rows(args.graph, failures, (read(args.notes, {}) or {}) if args.notes else {})
    rows = rows or [f"- `{entry['id']}`" for entry in awaiting]
    if rows:
        lines += ["", "## Artifacts outside the release", "", "Each artifact outside the release, with its reason:",
                  ""] + rows
    lines += ["", "Generated by `demo/report.py` in the publishing workflow.", ""]
    args.output.write_text("\n".join(lines), encoding="utf-8")
    print(f"wrote {args.output}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

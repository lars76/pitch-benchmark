"""Generate the v2.5 reports only after accounting for every requested measurement."""
import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

import diagnostics
import report
import score
from algorithms import list_algorithms
from run import PIN_VARS


def validate_grid(cells, design, names, corpora):
    expected = {(d, p, a) for d in corpora for p in design.stages for a in names}
    idx = score.index_cells(cells)
    if set(idx) != expected or len(cells) != len(expected):
        raise ValueError(f"Expected {len(expected)} unique cells, missing {len(expected-set(idx))}, "
                         f"extra {len(set(idx)-expected)}, duplicates {len(cells)-len(idx)}")
    return idx


def markdown(data, ci, context, names, ranked, partial):
    trackers = data["trackers"]
    order = [a for a in ranked if a in trackers]
    title = "Selected trackers" if partial else "Full registry"
    text = [f"# Pitch benchmark v2.5 · {title} · local evaluation",
            f"{len(order)} of {len(names)} trackers ranked. See [the full scoring report](BENCHMARK.md) "
            "for the original F1@50 ranking, calibration, timing and failures.",
            "## Pitch tolerance",
            "The same calibration threshold applies at every tolerance. Brackets give pointwise "
            "95% intervals at 25 cents. Timing and label error can affect the strictest scores."]
    rows = []
    for a in order:
        row = trackers[a]
        f = row["pitch_f1"]
        lo, hi = ci["trackers"][a]["F1@25"]
        rows.append([a, f"{row['theta']:.3f}", f"{f['10']:.4f}",
                     f"{f['25']:.4f} [{lo:.4f}, {hi:.4f}]", f"{f['50']:.4f}",
                     f"{f['200']:.4f}", row["clip_failures"]])
    text.append(report.md_table(rows, ["Tracker", "Threshold", "10c", "25c", "50c", "200c",
                                       "Failed clips incl. calibration"]))
    text.append("## Sources of lost F1@50")
    text.append("Percentage points below a perfect score. A wrong voiced estimate costs both "
                "a prediction and a reference. Octave covers 1100–1300 cents in either direction. "
                "Other covers remaining errors of 200 cents or more. Empty denotes a zero denominator.")
    keys = ("missed", "false_voiced", "near", "octave", "other", "unsupported", "total")
    text.append(report.md_table([[a]+[f"{trackers[a]['loss_pp'][k]:.2f}" for k in keys] for a in order],
                                ["Tracker", "Missed", "False voiced", "50–<200c", "Octave",
                                 "Other", "Empty", "Total"]))
    text.append("## Paired background tests")
    text.append("Compare scene on with scene off within a row. Each range uses different clips. "
                "Changes are in percentage points. The room and microphone settings stay fixed.")
    for name, support in data["test_clips"].items():
        text.append(f"### {name.title()} · {sum(support.values())} clips · "
                    f"{sum(x > 0 for x in support.values())} corpora")
        rows = []
        for a in order:
            m = trackers[a]["scene"].get(name)
            if m:
                rows.append([a, f"{m['off']:.4f}", f"{m['on']:.4f}", f"{100*m['delta']:+.2f}"])
        text.append(report.md_table(rows, ["Tracker", "Off", "On", "Change (pp)"]))
    text.extend(["## Long inputs · unranked",
                 "Two one-minute calls per corpus at the tracker default threshold. The middle "
                 "20 seconds are 15 dB louder in the second call. Compare identical first and last "
                 "sections between calls. Drift compares last and first in the constant-level control. "
                 "Voicing disagreement is the fraction of retained final frames that change voicing. "
                 "These repeated excerpts test context sensitivity. They cannot establish live latency."])
    rows = []
    for a in names:
        x = context[a]
        if x["failures"]:
            continue
        b, e = x["before"], x["after"]
        rows.append([a, f"{b['control']:.4f}", f"{b['step']:.4f}", f"{100*b['delta']:+.2f}",
                     f"{e['control']:.4f}", f"{e['step']:.4f}", f"{100*e['delta']:+.2f}",
                     f"{100*x['drift']:+.2f}", f"{100*e['disagreement']:.2f}%"])
    text.append(report.md_table(rows, ["Tracker", "First control", "First step", "Δ first (pp)",
                                       "Last control", "Last step", "Δ last (pp)", "Drift (pp)",
                                       "Voicing disagreement"]))
    text.append("## Coverage and uncertainty")
    for a in names:
        if a not in order:
            text.append(f"- {a} excluded from ranking. {data['skipped'].get(a, 'Incomplete grid')}.")
        if context[a]["failures"]:
            text.append(f"- {a} completed {context[a]['success']}/{context[a]['expected']} long tests. "
                        "No partial mean is shown.")
    text.append(f"Headline inference uses {score.N_BOOT:,} resamples. [Exploratory intervals](intervals.json) "
                f"use {ci['draws']:,} paired within-corpus clip draws, refitting calibration on each draw. "
                "Heavy-scene draws preserve stratum sizes. These intervals are conditional on the observed "
                "corpora, with no adjustment for multiple comparisons. [Detailed measurements](diagnostics.json) "
                "include each corpus and panel. [Context results](context.json) include failure reasons.")
    return "\n\n".join(text)+"\n"


def rerun(dataset, out, workers, algorithms):
    """Run each stage in a separate process, keeping timing measurements last."""
    out.mkdir(parents=True, exist_ok=False)
    cells, context = out / "cells", out / "long"
    env = {**os.environ, **dict.fromkeys(PIN_VARS, "1"), "CUDA_VISIBLE_DEVICES": ""}
    common = ["--dataset", dataset, "--workers", str(workers)]
    if algorithms:
        common.extend(["--algorithms", *algorithms])

    def stage(script, *args):
        subprocess.run([sys.executable, Path(__file__).with_name(script), *args], env=env, check=True)

    stage("run.py", "--out", cells, "--cell-timeout", "7200", *common)
    stage("context_suite.py", "--out", context, *common)
    if not algorithms:
        stage("speed.py", "--out", cells)
    return cells, context / "summary.json", out / "reports"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--rerun", choices=["full", "sample"], help="Run fresh measurements")
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--cells", type=Path)
    parser.add_argument("--context", type=Path)
    parser.add_argument("--algorithms", nargs="+", choices=list_algorithms())
    args = parser.parse_args()
    if args.rerun:
        if args.cells or args.context or args.algorithms:
            parser.error("Use --rerun alone or provide saved measurements")
        if not (args.dataset / "dataset.json").is_file() or args.workers < 1:
            parser.error("Provide a prepared evaluation split and positive worker count")
        if args.out.exists():
            parser.error("Choose a fresh output directory")
        if args.rerun == "sample":
            args.algorithms = ["HSPE", "HSPE-Fast", "SwiftF0", "RMVPE"]
        args.cells, args.context, args.out = rerun(args.dataset, args.out, args.workers, args.algorithms)
    elif not args.cells or not args.context:
        parser.error("Provide --cells and --context or choose --rerun")
    names = args.algorithms or list_algorithms()
    run = score.load_run(args.cells)
    split = json.loads((args.dataset/"dataset.json").read_text())
    corpora = sorted(split["corpora"])
    if split["design"] != run["design"] or sorted(run["corpora"]) != corpora:
        parser.error("Expected the complete dataset and matching panel design")
    design = score.Design(**run["design"])
    cells = [c for c in score.load_cells(args.cells) if c["metadata"]["algorithm_name"] in names]
    idx = validate_grid(cells, design, names, corpora)
    context = json.loads(args.context.read_text())
    context = {a: context[a] for a in names}
    for a, record in context.items():
        if record["expected"] != len(corpora) or record["success"] + len(record["failures"]) != len(corpora):
            parser.error(f"Inconsistent long test coverage for {a}")
    speeds = [c for c in score.load_speed_cells(args.cells) if c["metadata"]["algorithm_name"] in names]
    if not args.algorithms and {c["metadata"]["algorithm_name"] for c in speeds} != set(names):
        parser.error("Full report requires speed records for the whole registry")
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    data = diagnostics.summarize(cells, design, args.dataset, corpora)
    score.write_json(out/"diagnostics.json", data)
    score.write_json(out/"context.json", context)
    print("Scoring original headline", flush=True)
    official = score.score_all(cells, design)
    for name in official["order"]:
        row = data["trackers"][name]
        original = official["algos"][name]
        if row["theta"] != original["theta"] or abs(row["pitch_f1"]["50"] - original["score"]) > 1e-12:
            raise ValueError(f"Headline mismatch for {name}")
    score.write_json(out/"scores.json", {k: v for k, v in official.items() if k not in ("reps", "design")})
    template = Path(__file__).with_name("BENCHMARK.md").read_text()
    doc = report.render(template, run, cells, official, speeds)
    (out/"BENCHMARK.md").write_text(doc)
    ci = diagnostics.bootstrap(idx, official["order"], corpora, design, args.dataset)
    score.write_json(out/"intervals.json", ci)
    text = markdown(data, ci, context, names, official["order"], bool(args.algorithms))
    (out/"V2.5.md").write_text(text)
    print(f"Generated {out} from {len(cells)} cells", flush=True)


if __name__ == "__main__":
    main()

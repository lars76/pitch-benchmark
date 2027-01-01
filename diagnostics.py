"""Pitch benchmark v2.5 diagnostics from the original v2.1 count format."""

import argparse
import itertools
import json
from pathlib import Path

import numpy as np

import score
from prepare.constants import SIR_STRATA


def tolerance_f1(counts, cents):
    """Change only the hit count. Keep the official false positives and reference mask."""
    cols = score.columns(counts)
    names = (f"n_lt_{cents}", *score.F1_COLS[1:])
    return score.pitch_f1(np.stack([cols[k] for k in names], axis=-1), score.F1_COLS)


def loss_breakdown(sums):
    """Mean contribution to 100 × (1 − F1@50), in percentage points."""
    c = score.columns(sums)
    v, t, f = c["n_ref_trusted"], c["tp_trusted"], c["fp"]
    denom = v + t + f
    octave = c["n_oct_up"] + c["n_oct_down"]
    terms = dict(missed=v-t, false_voiced=f, near=2*(c["n_lt_200"]-c["n_lt_50"]),
                 octave=2*octave, other=2*(t-c["n_lt_200"]-octave))
    if any(np.any(x < 0) for x in terms.values()):
        raise ValueError("Inconsistent pitch counts")
    # The upstream score assigns zero F1 to a denominator of zero.
    loss = {k: float(100*np.mean(x/np.maximum(denom, 1))) for k, x in terms.items()}
    loss["unsupported"] = float(100*np.mean(denom == 0))
    loss["total"] = sum(loss.values())
    if abs(loss["total"] - 100*(1-score.pitch_f1(sums).mean())) > 1e-10:
        raise ValueError("Deficit does not match the headline")
    return loss


def profile(sums):
    return {str(c): float(tolerance_f1(sums, c).mean()) for c in score.LADDER_CENTS}


def detail(sums):
    return dict(pitch_f1=profile(sums), loss_pp=loss_breakdown(sums))


def scene_pairs(design):
    """Match each scene panel to the same processing chain without the scene."""
    by_stages = {frozenset(s): p for p, s in design.stages.items() if p in design.scored}
    pairs = [(by_stages.get(s - {"scene"}), p) for s, p in by_stages.items() if "scene" in s]
    if not pairs or len(pairs) * 2 != len(design.scored) or any(off is None for off, _ in pairs):
        raise ValueError("Expected matched scene-on and scene-off panels")
    return pairs


def read_groups(dataset, corpus, pairs):
    path = dataset / corpus
    clips = json.loads((path / "clips.json").read_text())
    renders = json.loads((path / "renders.json").read_text())
    roles = {key: clip["role"] for key, clip in clips.items()}
    groups = {name: set() for name, _ in SIR_STRATA}
    for key, role in roles.items():
        if role != "test":
            continue
        labels = {renders[key][on]["scene"]["stratum"] for _, on in pairs}
        if len(labels) != 1 or not labels <= groups.keys():
            raise ValueError(f"{corpus}/{key}: inconsistent scene strata {labels}")
        groups[labels.pop()].add(key)
    return roles, groups


def summarize(cells, design, dataset, corpora):
    pairs = scene_pairs(design)
    metadata = {ds: read_groups(dataset, ds, pairs) for ds in corpora}
    cells = [raw for raw in cells if raw["metadata"]["panel"] != design.identity]
    for raw in cells:
        m, r = raw["metadata"], raw["results"]
        if m["panel"] not in design.scored or m["dataset_name"] not in metadata:
            raise ValueError("Cell outside the recorded run design")
        if m["crashed"]:
            continue
        ds = m["dataset_name"]
        roles, _ = metadata[ds]
        if (any(len(r[k]) != len(roles) for k in ("clips", "roles", "stats"))
                or dict(zip(r["clips"], r["roles"])) != roles
                or not np.array_equal(r["thresholds"], score.THRESHOLDS)):
            raise ValueError(f"{ds}: clip IDs, roles or thresholds do not match")
    idx = score.index_cells(cells)
    if len(idx) != len(cells):
        raise ValueError("Duplicate tracker/corpus/panel cells")
    support = {name: {ds: len(metadata[ds][1][name]) for ds in corpora}
               for name, _ in SIR_STRATA}
    results, skipped = {}, {}
    for algo in sorted({a for _, _, a in idx}):
        grid = [idx.get((ds, p, algo)) for ds in corpora for p in design.scored]
        if any(c is None or c.crashed or not len(c.scored) for c in grid):
            skipped[algo] = "missing, crashed or empty scored cell"
            continue
        sets, _ = score.calibration_sets(idx, algo, design)
        star = score.select_threshold(idx, algo, design, sets)
        ti = star["idx"]
        if ti is None:
            skipped[algo] = "no calibration data"
            continue
        sums = np.stack([c.sums(c.scored)[ti] for c in grid])
        by_ds = sums.reshape(len(corpora), len(design.scored), -1)
        panels = {p: detail(by_ds[:, i]) for i, p in enumerate(design.scored)}
        datasets = {ds: detail(by_ds[i]) for i, ds in enumerate(corpora)}
        scene = {}
        for name, sizes in support.items():
            samples = []
            for ds, size in sizes.items():
                if not size:
                    continue
                keys = metadata[ds][1][name]
                for off, on in pairs:
                    # index_cells checks test clip order across every paired panel.
                    ref = idx[ds, off, algo]
                    picks = [i for i in ref.scored if ref.clips[i] in keys]
                    samples.append([score.pitch_f1(idx[ds, p, algo].sums(picks)[ti])
                                    for p in (off, on)])
            if samples:
                off, on = np.mean(samples, axis=0)
                scene[name] = dict(off=float(off), on=float(on), delta=float(on - off))
        results[algo] = dict(theta=star["theta"], **detail(sums), scene=scene,
                             panels=panels, corpora=datasets,
                             clip_failures=sum(sum(c.clip_crashed) for c in grid))
    return dict(test_clips=support, trackers=results, skipped=skipped)


def draw_stats(cell, picks, theta):
    # Index the selected threshold before summing to keep memory bounded.
    a = cell.stats[cell.scored]
    sums = np.zeros((len(theta), len(score.STAT_COLS)), np.int64)
    for indices in picks.T:
        sums += a[indices, theta]
    return sums


def bootstrap(idx, names, corpora, design, dataset, draws=5000):
    """Refit thresholds, share draws across trackers and verify every F1@50 replicate."""
    pairs = scene_pairs(design)
    metadata = {ds: read_groups(dataset, ds, pairs)[1] for ds in corpora}
    scene_ds = [ds for ds in corpora if metadata[ds]["heavy"]]
    if not scene_ds:
        raise ValueError("No heavy-scene support")
    columns = [f"F1@{c}" for c in score.LADDER_CENTS] + ["heavy_off", "heavy_on", "heavy_delta"]
    estimates = {}
    for name in names:
        sets, _ = score.calibration_sets(idx, name, design)
        ref = score.replicate_scores(idx, name, corpora, draws, design, sets)
        theta = ref["theta_idx"]
        reps = np.zeros((draws, len(columns)))
        for ds in corpora:
            first = idx[ds, design.scored[0], name]
            n = len(first.scored)
            picks = score._boot_rng(ds, score.BOOT_SCORED).integers(0, n, (draws, n))
            for panel in design.scored:
                sums = draw_stats(idx[ds, panel, name], picks, theta)
                for j, cents in enumerate(score.LADDER_CENTS):
                    reps[:, j] += tolerance_f1(sums, cents) / (len(corpora)*len(design.scored))
            if ds not in scene_ds:
                continue
            heavy = [i for i, t in enumerate(first.scored) if first.clips[t] in metadata[ds]["heavy"]]
            hp = np.random.default_rng(311+score.corpus_uid(ds)).choice(heavy, (draws, len(heavy)))
            for pair in pairs:
                for j, panel in enumerate(pair):
                    sums = draw_stats(idx[ds, panel, name], hp, theta)
                    reps[:, j-3] += score.pitch_f1(sums) / (len(scene_ds)*len(pairs))
        reps[:, -1] = reps[:, -2] - reps[:, -3]
        np.testing.assert_allclose(reps[:, columns.index("F1@50")], ref["reps"], atol=1e-12, rtol=0)
        estimates[name] = reps
        print(f"{name} passed {draws} paired F1@50 checks", flush=True)

    def interval(x):
        return dict(zip(columns, np.percentile(x, [2.5, 97.5], axis=0).T.tolist()))

    return dict(draws=draws, trackers={a: interval(x) for a, x in estimates.items()},
                paired={f"{a} minus {b}": interval(estimates[a] - estimates[b])
                        for a, b in itertools.combinations(names, 2)})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cells", type=Path, default=Path("cells"))
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if any(args.out.resolve().is_relative_to(root.resolve()) for root in (args.cells, args.dataset)):
        parser.error("Choose an output path outside the dataset and cell directories")
    run = score.load_run(args.cells)
    split = json.loads((args.dataset / "dataset.json").read_text())
    if split["design"] != run["design"]:
        parser.error("Dataset and cells use different designs")
    result = summarize(score.load_cells(args.cells), score.Design(**run["design"]),
                       args.dataset, sorted(run["corpora"]))
    score.write_json(args.out, result)
    print("Tracker          theta   " + "   ".join(f"F1@{c}c" for c in score.LADDER_CENTS))
    for algo, row in result["trackers"].items():
        values = "    ".join(f"{v:.4f}" for v in row["pitch_f1"].values())
        print(f"{algo:16} {row['theta']:.3f}   {values}")
    for name, counts in result["test_clips"].items():
        print(f"\n{name}: {sum(counts.values())} clips in {sum(n > 0 for n in counts.values())} corpora")
        print("Tracker             off      on    on-off")
        for algo, row in result["trackers"].items():
            if name in row["scene"]:
                s = row["scene"][name]
                print(f"{algo:16} {s['off']:.4f}  {s['on']:.4f}  {s['delta']:+.4f}")
    for algo, reason in result["skipped"].items():
        print(f"Skipped {algo}: {reason}")


if __name__ == "__main__":
    main()

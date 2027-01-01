"""Exploratory paired intervals, conditional on the observed corpora."""
import itertools

import numpy as np

import score
from diagnostics import read_groups, scene_pairs, tolerance_f1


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

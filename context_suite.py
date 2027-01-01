"""Run each paired context test in its own process and retain failures."""
import argparse
import json
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from itertools import cycle
from pathlib import Path

import numpy as np

import score
from algorithms import build_algorithm, list_algorithms
from run import AudioDataset, PIN_VARS, read_split


def excerpt(dataset):
    """Assemble 20 s on hop boundaries. Exclude 100 ms around each join."""
    rate, hop = dataset.sample_rate, dataset.hop_size
    n = 20 * rate // hop
    guard = int(np.ceil(0.1 * rate / hop))
    test = [i for i in range(len(dataset)) if dataset.role(i) == "test"]
    audio = np.zeros(n * hop, dtype=np.float32)
    pitch = np.zeros(n)
    trusted = np.zeros(n, dtype=bool)
    keep = np.zeros(n, dtype=bool)
    pos = 0
    sources = []
    for i in cycle(test):
        sample = dataset[i]
        length = min(len(sample["audio"]) // hop, len(sample["pitch"]), n - pos)
        if length == 0:
            raise ValueError(f"Empty test clip {dataset.key(i)}")
        end = pos + length
        audio[pos * hop:end * hop] = sample["audio"][:length * hop]
        pitch[pos:end] = sample["pitch"][:length]
        trusted[pos:end] = sample["trusted"][:length]
        if length > 2 * guard:
            keep[pos + guard:end - guard] = True
        sources.append((dataset.key(i), length))
        pos = end
        if pos == n:
            break
    peak = np.max(np.abs(audio))
    if not peak or not np.any(keep & trusted & (pitch > 0)):
        raise ValueError("No usable voiced test audio")
    return audio * (0.9 / peak), pitch, trusted, keep, sources


def measure(dataset, algorithm):
    audio, pitch, trusted, keep, sources = excerpt(dataset)
    quiet = audio * 10 ** (-15 / 20)
    n = len(pitch)

    def evaluate(middle):
        # Fresh tracker per pass. Disable only the benchmark's outer splitter.
        tracker = build_algorithm(algorithm, dataset.sample_rate, dataset.hop_size,
                                  dataset.fmin, dataset.fmax)
        tracker.chunk_samples = None
        pred, voiced = tracker.extract_pitch(np.concatenate((quiet, middle, quiet)))[0]
        if len(pred) != 3 * n or len(voiced) != 3 * n:
            raise ValueError("Tracker returned an incomplete frame grid")
        sections = {}
        for index, name in enumerate(("before", "middle", "after")):
            s = slice(index * n, (index + 1) * n)
            rows = score.sweep_clip_stats([(pred[s][keep], voiced[s][keep])],
                                          pitch[keep], trusted[keep],
                                          dataset.fmin, dataset.fmax)
            sections[name] = dict(pitch_f1=float(score.pitch_f1(rows)[0]),
                                  voicing_f1=float(score.voicing_f1(rows)[0]))
        return sections, np.asarray(voiced, dtype=bool).reshape(3, n)[:, keep]

    control, base_voiced = evaluate(quiet)
    step, step_voiced = evaluate(audio)
    # Compare identical samples at identical times, including the same window boundaries.
    effects = {}
    for i, name in ((0, "before"), (2, "after")):
        effects[name] = dict(pitch_f1_change=step[name]["pitch_f1"] - control[name]["pitch_f1"],
                             voicing_disagreement=float(np.mean(step_voiced[i] != base_voiced[i])))
    return dict(sources=sources, section_frames=n, scored_frames=int(keep.sum()),
                hop=dataset.hop_size, sample_rate=dataset.sample_rate,
                control=control, step=step, effects=effects)


def aggregate(records, algorithms, corpora):
    result = {}
    for ds in corpora:
        # Aggregating different excerpts as paired stimuli would be misleading.
        fingerprints = set()
        for name in algorithms:
            row = records.get((name, ds))
            if row and "error" not in row:
                signature = [row[k] for k in ("sources", "section_frames", "scored_frames",
                                              "hop", "sample_rate")]
                fingerprints.add(json.dumps(signature))
        if len(fingerprints) > 1:
            raise ValueError(f"{ds} context sources or frame counts differ across trackers")
    for name in algorithms:
        rows = [records.get((name, ds)) for ds in corpora]
        valid = [r for r in rows if r and "error" not in r]
        info = dict(success=len(valid), expected=len(corpora),
                    failures={ds: r.get("error", "missing") if r else "missing"
                              for ds, r in zip(corpora, rows) if not r or "error" in r})
        result[name] = info
        if len(valid) != len(corpora):
            continue
        def avg(f):
            return float(np.mean([f(r) for r in valid]))
        for side in ("before", "after"):
            info[side] = dict(control=avg(lambda r: r["control"][side]["pitch_f1"]),
                              step=avg(lambda r: r["step"][side]["pitch_f1"]),
                              delta=avg(lambda r: r["effects"][side]["pitch_f1_change"]),
                              disagreement=avg(lambda r: r["effects"][side]["voicing_disagreement"]))
        info["drift"] = info["after"]["control"] - info["before"]["control"]
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--algorithms", choices=list_algorithms(), nargs="+", default=list_algorithms())
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--timeout", type=int, default=1800)
    parser.add_argument("--pair", nargs=2, metavar=("TRACKER", "CORPUS"), help=argparse.SUPPRESS)
    args = parser.parse_args()
    split = read_split(args.dataset)
    corpora = sorted(split["corpora"])
    if args.pair:
        name, ds = args.pair
        if name not in list_algorithms() or ds not in corpora:
            parser.error("Unknown tracker or corpus")
        data = AudioDataset(args.dataset / ds, split["design"]["identity"])
        score.write_json(args.out, dict(algorithm=name, corpus=ds, **measure(data, name)))
        return

    env = {**os.environ, **dict.fromkeys(PIN_VARS, "1"), "TQDM_DISABLE": "1"}
    def run(pair):
        name, ds = pair
        path = args.out / ds / f"{name}.json"
        if not path.exists():
            cmd = [sys.executable, __file__, "--pair", name, ds,
                   "--dataset", str(args.dataset), "--out", str(path)]
            try:
                proc = subprocess.run(cmd, env=env, timeout=args.timeout, capture_output=True)
                error = f"exit {proc.returncode}"
                if not proc.returncode and path.exists():
                    error = None
                else:
                    path.parent.mkdir(parents=True, exist_ok=True)
                    path.with_suffix(".log").write_bytes(proc.stderr + proc.stdout)
                    if proc.returncode == 0:
                        error = "missing output"
            except subprocess.TimeoutExpired:
                error = "timeout"
            if error is not None:
                score.write_json(path, dict(algorithm=name, corpus=ds, error=error))
        row = json.loads(path.read_text())
        if (row["algorithm"], row["corpus"]) != pair:
            raise ValueError(f"{path} belongs to another pair")
        print(name, ds, row.get("error", "ok"), flush=True)
        return pair, row

    pairs = [(name, ds) for ds in corpora for name in args.algorithms]
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        records = dict(pool.map(run, pairs))
    score.write_json(args.out / "summary.json", aggregate(records, args.algorithms, corpora))


if __name__ == "__main__":
    main()

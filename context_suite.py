"""Run each paired context test in its own process and retain failures."""
import argparse
import json
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

import score
from algorithms import list_algorithms
from run import PIN_VARS, read_split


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
    args = parser.parse_args()
    corpora = sorted(read_split(args.dataset)["corpora"])
    env = {**os.environ, **dict.fromkeys(PIN_VARS, "1"), "TQDM_DISABLE": "1"}
    def run(pair):
        name, ds = pair
        path = args.out / ds / f"{name}.json"
        if not path.exists():
            cmd = [sys.executable, str(Path(__file__).with_name("long_audio.py")),
                   "--dataset", str(args.dataset), "--corpus", ds,
                   "--algorithm", name, "--out", str(path)]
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

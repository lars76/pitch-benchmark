"""Optional, unscored long-input diagnostic on repeated, annotated test audio."""

import argparse
from itertools import cycle
from pathlib import Path

import numpy as np

import score
from algorithms import build_algorithm, list_algorithms
from run import AudioDataset, read_split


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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--corpus", required=True)
    parser.add_argument("--algorithm", required=True, choices=list_algorithms())
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    split = read_split(args.dataset)
    if args.corpus not in split["corpora"]:
        parser.error(f"unknown corpus: {args.corpus}")
    data = AudioDataset(args.dataset / args.corpus, split["design"]["identity"])
    result = measure(data, args.algorithm)
    score.write_json(args.out, dict(algorithm=args.algorithm, corpus=args.corpus, **result))
    print(args.algorithm, args.corpus, result["effects"])


if __name__ == "__main__":
    main()

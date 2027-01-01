# Pitch Detection Benchmark

The v2.1 reference benchmark covers 21 monophonic pitch trackers over 10 corpora, with a common prepared dataset. Each clip has nine versions:
clean audio and eight combinations of background sound, reverberation and microphone filtering.
[BENCHMARK.md](BENCHMARK.md) contains the full report.

## Results

| Tracker | Score: pitch F1@50c ↑ [95% CI] | Speed (× real time, one core) ↑ | Beats ↑ | Loses to ↓ | Undetermined |
|---|---:|---:|---:|---:|---:|
| HSPE | **0.825** [0.811, 0.837] | 51.2 ± 1.1 | **19** | **0** | 0 |
| HSPE-Fast | 0.812 [0.798, 0.824] | 195.8 ± 9.0 | 18 | 1 | 0 |
| SwiftF0 | 0.781 [0.768, 0.795] | 179.6 ± 6.7 | 16 | 2 | 1 |
| RMVPE | 0.768 [0.752, 0.783] | 13.6 ± 0.8 | 16 | 2 | 1 |
| FCPE | 0.728 [0.712, 0.742] | 27.8 ± 3.2 | 15 | 4 | 0 |
| TorchCREPE | 0.691 [0.673, 0.706] | 0.4 ± 0.0 | 12 | 5 | 2 |
| CREPE | 0.689 [0.672, 0.704] | 0.4 ± 0.0 | 12 | 5 | 2 |
| PESTO | 0.680 [0.663, 0.697] | 20.0 ± 0.1 | 12 | 5 | 2 |
| SHS | 0.657 [0.640, 0.672] | 1080.3 ± 9.1 | 10 | 8 | 1 |
| Praat | 0.651 [0.634, 0.667] | 525.3 ± 17.9 | 8 | 8 | 3 |
| RAPT | 0.640 [0.621, 0.655] | **1276.6** ± 14.8 | 8 | 9 | 2 |
| HarmoF0 | 0.639 [0.622, 0.653] | 4.1 ± 0.1 | 8 | 9 | 2 |
| SWIPE | 0.610 [0.589, 0.624] | 50.3 ± 0.2 | 5 | 12 | 2 |
| SPICE | 0.602 [0.582, 0.619] | 86.2 ± 2.7 | 5 | 12 | 2 |
| Harvest | 0.600 [0.584, 0.614] | 18.4 ± 0.4 | 5 | 12 | 2 |
| YAAPT | 0.560 [0.539, 0.580] | 50.5 ± 0.4 | 1 | 15 | 3 |
| PENN | 0.560 [0.539, 0.579] | 4.7 ± 0.1 | 1 | 15 | 3 |
| DIO | 0.560 [0.541, 0.577] | 211.9 ± 11.5 | 1 | 15 | 3 |
| BasicPitch | 0.557 [0.539, 0.573] | 59.7 ± 0.7 | 1 | 15 | 3 |
| pYIN | 0.506 [0.482, 0.525] | 9.6 ± 0.6 | 0 | 19 | 0 |
| REAPER (crashed)[^reaper] | - | - | - | - | - |

[^reaper]: REAPER has incomplete accuracy results and is unranked. Its speed is measured separately.

↑ Higher is better. ↓ Lower is better. Bold marks the best displayed value in each metric
column, including ties. HSPE has the highest score and beats every other ranked tracker.

Every tracker's output is resampled onto one 16 ms frame grid, then scored frame by frame:

```
cents_error = 1200 * log2(tracker pitch / reference pitch)
hit         = tracker voiced AND reference voiced AND |cents_error| < 50
precision   = Pr(hit | tracker voiced)
recall      = Pr(hit | reference voiced)
score       = F1, the harmonic mean of the two
```

The score averages pitch F1 equally over the eight recording conditions and ten corpora.
Clean audio is excluded.

Brackets show 95% confidence intervals. Beats and loses to count statistically significant
wins and losses after adjusting for all pairwise comparisons. Undetermined means the data
do not resolve the difference.

Speed is audio duration divided by the median CPU time over five rounds, with every tracker
pinned to one CPU core and the thread limits set to 1. A value of 20 means 20 seconds of audio
processed per second of CPU time. The value after ± is the standard deviation over the rounds.
See [Speed](BENCHMARK.md#speed) for the method and the measured CPU.

## Install

Install [uv](https://docs.astral.sh/uv/), then:

```bash
uv sync --all-extras
```

To benchmark only some of the trackers, install just their extras:

```bash
uv sync --extra crepe --extra praat  # add trackers one --extra at a time
```

## Run

Download the dataset from [Hugging Face](https://huggingface.co/datasets/lars1234/pitch-benchmark),
or rebuild it from the raw corpora with [prepare/](prepare/README.md):

> [!NOTE]
> The dataset is licensed CC BY-NC-SA 4.0, for research use only.


```bash
uvx --from huggingface_hub hf download lars1234/pitch-benchmark eval.tar SHA256SUMS --repo-type dataset --local-dir dataset
(cd dataset && sha256sum -c --ignore-missing SHA256SUMS)
tar -xf dataset/eval.tar -C dataset
```

`train.tar` is only needed for training and is not downloaded by this command.

Point `--dataset` at the extracted `eval/` directory:

```bash
nohup uv run python run.py --dataset dataset/eval --out cells --workers 8 \
      > run.log 2>&1 &                        # the matrix: 9 panels x 10 corpora x 21 trackers
tail -f run.log                               # the last line reads "=== done" when the matrix is complete

uv run python speed.py --out cells            # speed, afterwards, on an otherwise idle machine
uv run python report.py --cells cells --out BENCHMARK.md    # rewrites the tables inside BENCHMARK.md
```

`--algorithms SwiftF0 Praat` restricts a run to the trackers named, for example those whose
extras are installed. `--datasets` and `--panels` restrict it the same way. Runs resume: a cell
whose file exists is skipped, so delete `cells/` to start over. The leaderboard in this README is
copied from the report.

Each tracker, corpus and condition runs in a separate process with the thread-limit environment
variables set to one. Set `--workers` to the number of physical CPU cores. The 19 trackers of 2.1.0 took
around 8 hours at `--workers 8` on an 8-core Ryzen 9 8945HS. `nohup` keeps the run active after
the terminal closes. Run the speed measurements afterwards on an otherwise idle machine.

## v2.5 diagnostics

The v2.1 ranking still uses F1 at 50 cents. This four-tracker sample uses the same
calibrated threshold at every tolerance across all ten corpora. HSPE and HSPE-Fast
use 2.1.0 here and 1.1.0 in the reference table above.

| Tracker | F1@10c | F1@25c | F1@50c | F1@200c | Ending Δ (pp) |
|---|---:|---:|---:|---:|---:|
| HSPE | 0.6130 | 0.7668 | 0.8304 | 0.8754 | -1.19 |
| HSPE-Fast | 0.5752 | 0.7492 | 0.8156 | 0.8575 | -0.32 |
| SwiftF0 | 0.5219 | 0.7020 | 0.7810 | 0.8286 | 0.00 |
| RMVPE | 0.5326 | 0.6918 | 0.7680 | 0.8252 | -0.10 |

Ending Δ measures the change in F1 on the same quiet final 20 seconds when only
the middle of a one-minute input gets 15 dB louder. This test uses default thresholds
and stays unranked. The report also breaks down errors and compares matched clips
with and without background interference.

From the prepared split on Linux, use a fresh output directory for each run.
Replace `full` with `sample` to reproduce the table without the speed tests.

```bash
uv run --frozen --all-extras python suite_report.py --rerun full --dataset dataset/eval --out results/full
```

Open `results/full/reports/V2.5.md` for diagnostics and `results/full/reports/BENCHMARK.md`
for the original scoring method. The checked-in leaderboard stays untouched.

## Changes

[CHANGELOG.md](CHANGELOG.md) lists the changes of every version.
[Version 1](https://github.com/lars76/pitch-benchmark/tree/v1) remains available under the v1 tag.

## Contributing

To add a tracker, open a pull request with a wrapper in `algorithms/` and its extra in
`pyproject.toml`, or open an issue asking for it and it will be benchmarked here.

## License

MIT, see LICENSE.

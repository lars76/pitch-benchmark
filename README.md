# Pitch Detection Benchmark

The v2.5 proposal measures 21 monophonic pitch trackers across 10 corpora
using the v2.1 dataset and ranking method. Each clip has nine versions,
clean audio and eight combinations of background sound, reverberation and microphone filtering.
The new evaluation adds tighter pitch tolerances, paired interference tests,
a breakdown of lost F1 and a one-minute context test. These measurements are
reported separately so that the original F1@50 ranking stays comparable.
[Run the diagnostics](#generate-the-v25-reports) or read the [v2.1 reference report](BENCHMARK.md).

This branch pins HSPE and HSPE-Fast to 2.1.0 and matching weights. The
historical table used 1.1.0. Use a fresh output directory to rerun those
trackers. The diagnostics can also be applied to existing v2.1 counts.

## Historical v2.1 results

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
nohup uv run --frozen --all-extras python run.py --dataset dataset/eval --out cells --workers 8 \
      > run.log 2>&1 &                        # the matrix: 9 panels x 10 corpora x 21 trackers
tail -f run.log                               # the last line reads "=== done" when the matrix is complete
```

`--algorithms SwiftF0 Praat` restricts a run to the trackers named, for example those whose
extras are installed. `--datasets` and `--panels` restrict it the same way. Runs resume: a cell
whose file exists is skipped. Use a new output directory to start over.

Each tracker, corpus and condition runs in a separate process with the thread-limit environment
variables set to one. Set `--workers` to the number of physical CPU cores. The 19 trackers of 2.1.0 took
around 8 hours at `--workers 8` on an 8-core Ryzen 9 8945HS. `nohup` keeps the run active after
the terminal closes. Run the speed measurements afterwards on an otherwise idle machine.

## Generate the v2.5 reports

[See the four-tracker reference run](examples/v2.5/README.md) for measured
results across all ten corpora, paired intervals and reproducibility details.
To rerun the full registry from the prepared split on Linux in a fresh directory, use

```bash
WORKERS=6 bash examples/v2.5/rerun.sh full dataset/eval results/full
```

This runs accuracy, paired context, single-core speed and reporting in sequence.
It leaves the checked-in reference tables untouched. To run each stage separately,
follow the commands below.

After the matrix run, use this sequence for the complete registry. Use a fresh
output directory for each dataset, tracker revision or configuration. The
matrix and context commands reuse files, including failure records. To retry a
failed measurement after a repair, archive its file before resuming.

```bash
uv run --frozen --all-extras python context_suite.py --dataset dataset/eval --out long --workers 6
uv run --frozen --all-extras python speed.py --out cells
uv run --frozen --all-extras python suite_report.py --dataset dataset/eval --cells cells --context long/summary.json --out results
```

Open `results/V2.5.md` for the diagnostics and `results/BENCHMARK.md` for
the original leaderboard. The report checks for every requested cell and
compares the headline score and calibration against the original scorer.
The main report retains its 20,000 draws and simultaneous tests.
`intervals.json` contains exploratory 95% pointwise intervals from 5,000
paired draws. Within each corpus, resample validation clips to refit the
threshold and independently resample test clips. Use the same draws for all
trackers and panels. The heavy-scene analysis resamples just the heavy clips.
These intervals condition on the observed corpora and do not adjust for
multiple comparisons. Every resampled F1@50 is checked against the scorer.

For the original report alone, run
`uv run --no-sync python report.py --cells cells --out BENCHMARK.md`.
This replaces its generated sections. The v2.5 command above writes a separate copy.

Run `uv run --no-sync python -m unittest test_diagnostics test_long_audio`
to check the diagnostics without downloading the evaluation dataset.

### Score diagnostics alone

After the matrix run, reuse its saved counts and the matching dataset metadata:

```bash
uv run --no-sync python diagnostics.py --cells cells --dataset dataset/eval --out diagnostics.json
```

**Pitch tolerance.** What happens when a correct note must be closer than
half a semitone? The report recomputes pitch F1 at 10, 25, 50 and 200 cents.
All four columns use one threshold selected on calibration clips at 50 cents.
Only the hit tolerance changes. Misses and false alarms still count. Each
corpus and scored condition has equal weight, so F1@50 reproduces the score.
The existing pitch accuracy table conditions on jointly voiced frames. Tight
tolerances are sensitive to reference uncertainty and frame alignment.

**Background sound.** How much does adding a scene change performance?
Within each target-to-background range in `renders.json` (heavy −6 to 2 dB,
moderate 2 to 8 dB, light 8 to 20 dB), compare the same test clips with the
scene off and on. Pair the four combinations of room and microphone processing
separately. Compute F1@50 from summed counts per corpus and condition, then
average equally over pairs and represented corpora. The change is on minus off.
The output includes clip counts by corpus. Each range contains different clips,
so comparisons between ranges also reflect differences in material.

Use the same dataset build as the matrix. Clip IDs and roles alone cannot
verify the audio. Trackers missing a scored cell are skipped. These descriptive
point estimates do not change the ranking, thresholds or significance tests.

### Where the score is lost

For each corpus and scored panel, let V count trusted in-range voiced references,
T count eligible voiced matches, F count false voicing and H count hits within
50 cents. For D = V + T + F, the deficit to perfect F1 is
`(V − T)/D + F/D + 2(T − H)/D`. The last term separates errors from 50 to
under 200 cents, octave errors from 1100 through 1300 cents, and remaining
errors of 200 cents or more. An empty denominator contributes a full deficit
in a separate category, following the original scorer. Average over cells
equally. Values are points lost on the 100-point scale. Changing one kind of
error can also change the denominator.

### Optional long-audio diagnostic

```sh
uv run --frozen --all-extras python long_audio.py --dataset dataset/eval --corpus Vocadito --algorithm pYIN --out long.json
```

This diagnostic makes two 60-second calls at the tracker's default threshold.
Each uses a fresh tracker and bypasses the outer 20-second splitter. Tracker
windowing stays enabled. Run one tracker per process to limit memory use.

We assemble 20 seconds from identity-panel test clips in numeric order, trimming
to whole hops and cycling if needed. The peak is normalized to 0.9. Both inputs
repeat this excerpt three times. The control plays all three copies at −15 dB.
The second input plays only the middle copy at 0 dB.

For each section we report pitch and voicing F1, excluding at least 100 ms on
each side of every join. For the identical outer sections we report the change
in pitch F1 (second run minus control) and the fraction of voicing decisions
that changed. A negative change before the louder passage can reveal use of
future context. A negative change afterwards can reveal sensitivity to history.
Check both absolute scores too. A tracker that always fails has zero change.

This is a repeated-input diagnostic. It does not measure live latency, replace
natural long recordings, or affect the leaderboard.

## Changes

[CHANGELOG.md](CHANGELOG.md) lists the changes of every version.
[Version 1](https://github.com/lars76/pitch-benchmark/tree/v1) remains available under the v1 tag.

## Contributing

To add a tracker, open a pull request with a wrapper in `algorithms/` and its extra in
`pyproject.toml`, or open an issue asking for it and it will be benchmarked here.

## License

MIT, see LICENSE.

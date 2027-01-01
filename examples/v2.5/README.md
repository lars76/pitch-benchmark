# Pitch benchmark v2.5 · four-tracker reference run

This sample covers **four of the 21 trackers** across all ten corpora.
It contains 251 test clips, 142 calibration clips and nine conditions
per tracker and corpus. All 360 accuracy cells and 40 paired context
tests completed without failures. The 80 context passes use repeated
excerpts from these same corpora. The [upstream results](../../BENCHMARK.md)
remain separate.

[Headline scores, corpus tables and timing](BENCHMARK.md) · [Rerun the benchmark](#reproduction)

SwiftF0 scored higher than RMVPE at 50 cents, while RMVPE scored higher at
10 cents. The 95% paired interval for SwiftF0 minus RMVPE was
[+0.0047, +0.0230] at 50 cents and [−0.0195, −0.0010] at 10 cents.
These comparisons are exploratory. Tight tolerances also reflect frame
timing and label uncertainty.

## Pitch tolerance

The same calibration threshold applies at every tolerance. Brackets give pointwise 95% intervals at 25 cents. Timing and label error can affect the strictest scores.

| Tracker | Threshold | 10c | 25c | 50c | 200c | Failed clips incl. calibration |
|---|---:|---:|---:|---:|---:|---:|
| HSPE | 0.450 | 0.6130 | 0.7668 [0.7522, 0.7795] | 0.8304 | 0.8754 | 0 |
| HSPE-Fast | 0.425 | 0.5752 | 0.7492 [0.7358, 0.7631] | 0.8156 | 0.8575 | 0 |
| SwiftF0 | 0.500 | 0.5219 | 0.7020 [0.6879, 0.7169] | 0.7810 | 0.8286 | 0 |
| RMVPE | 0.400 | 0.5326 | 0.6918 [0.6751, 0.7083] | 0.7680 | 0.8252 | 0 |

## Sources of lost F1@50

Percentage points below a perfect score. A wrong voiced estimate costs both a prediction and a reference. Octave covers 1100–1300 cents in either direction. Other covers remaining errors of 200 cents or more. Empty denotes a zero denominator.

| Tracker | Missed | False voiced | 50–<200c | Octave | Other | Empty | Total |
|---|---:|---:|---:|---:|---:|---:|---:|
| HSPE | 5.93 | 3.96 | 4.50 | 0.25 | 2.32 | 0.00 | 16.96 |
| HSPE-Fast | 5.70 | 5.42 | 4.19 | 0.38 | 2.75 | 0.00 | 18.44 |
| SwiftF0 | 6.50 | 6.69 | 4.76 | 0.60 | 3.35 | 0.00 | 21.90 |
| RMVPE | 8.35 | 5.41 | 5.71 | 0.76 | 2.97 | 0.00 | 23.20 |

## Paired background tests

Compare scene on with scene off within a row. Each range uses different clips. Changes are in percentage points. The room and microphone settings stay fixed.

### Heavy · 87 clips · 10 corpora

| Tracker | Off | On | Change (pp) |
|---|---:|---:|---:|
| HSPE | 0.9141 | 0.6334 | -28.07 |
| HSPE-Fast | 0.9124 | 0.6023 | -31.01 |
| SwiftF0 | 0.8718 | 0.5909 | -28.09 |
| RMVPE | 0.8737 | 0.5463 | -32.75 |

### Moderate · 77 clips · 10 corpora

| Tracker | Off | On | Change (pp) |
|---|---:|---:|---:|
| HSPE | 0.9165 | 0.7785 | -13.80 |
| HSPE-Fast | 0.9168 | 0.7590 | -15.78 |
| SwiftF0 | 0.8759 | 0.7120 | -16.39 |
| RMVPE | 0.8641 | 0.6998 | -16.43 |

### Light · 87 clips · 10 corpora

| Tracker | Off | On | Change (pp) |
|---|---:|---:|---:|
| HSPE | 0.8974 | 0.8473 | -5.01 |
| HSPE-Fast | 0.8982 | 0.8116 | -8.66 |
| SwiftF0 | 0.8620 | 0.7814 | -8.06 |
| RMVPE | 0.8440 | 0.7758 | -6.82 |

## Long inputs · unranked

Two one-minute calls per corpus at the tracker default threshold. The middle 20 seconds are 15 dB louder in the second call. Compare identical first and last sections between calls. Drift compares last and first in the constant-level control. Voicing disagreement is the fraction of retained final frames that change voicing. These repeated excerpts test context sensitivity. They cannot establish live latency.

| Tracker | First control | First step | Δ first (pp) | Last control | Last step | Δ last (pp) | Drift (pp) | Voicing disagreement |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| HSPE | 0.9475 | 0.9297 | -1.78 | 0.9442 | 0.9323 | -1.19 | -0.33 | 1.41% |
| HSPE-Fast | 0.9408 | 0.9408 | +0.00 | 0.9407 | 0.9375 | -0.32 | -0.01 | 0.56% |
| SwiftF0 | 0.9456 | 0.9456 | +0.00 | 0.9456 | 0.9456 | +0.00 | +0.00 | 0.00% |
| RMVPE | 0.9348 | 0.9343 | -0.05 | 0.9342 | 0.9333 | -0.10 | -0.06 | 0.29% |

## Coverage and uncertainty

Headline inference uses 20,000 resamples. [Exploratory intervals](intervals.json) use 5,000 paired within-corpus clip draws, refitting calibration on each draw. Heavy-scene draws preserve stratum sizes. These intervals are conditional on the observed corpora, with no adjustment for multiple comparisons. [Detailed measurements](diagnostics.json) include each corpus and panel. [Context results](context.json) include failure reasons.

## Reproduction

Use Linux with Bash, uv and the [prepared evaluation split](../../README.md#run).
Run the following from the repository root. Set `WORKERS` to the number of
physical CPU cores available. Each command requires a fresh output directory.

```bash
# Reproduce this sample with the four selected trackers.
WORKERS=6 bash examples/v2.5/rerun.sh sample dataset/eval results/sample

# Independently run all 21 trackers, including the five single-core speed rounds.
WORKERS=6 bash examples/v2.5/rerun.sh full dataset/eval results/full
```

The full run requests 1,890 accuracy cells, 210 context pairs and 105 speed
measurements. Run on an otherwise idle machine for the speed phase. Both
modes write `reports/V2.5.md`, `reports/BENCHMARK.md` and four JSON summaries
under their own output directory. Neither command reads this snapshot.
For interrupted runs use the [individual commands](../../README.md#generate-the-v25-reports)
with the corresponding output paths.

Compare the sample's JSON values with [scores](scores.json),
[diagnostics](diagnostics.json), [context](context.json) and
[intervals](intervals.json). The Markdown here omits the empty speed table
and repeated dataset description. Library and hardware differences can affect
predictions. For an exact scoring check on any machine, the report verifies
that both the point estimate and every resampled F1@50 match the original
scorer on the same counts.

### Reference environment

- Linux x86-64, Ryzen 5 5600, CPU inference, Python 3.10.22, [locked dependencies](../../uv.lock).
- HSPE and HSPE-Fast 2.1.0, SwiftF0 0.3.0 and the repository's verified RMVPE checkpoint.
- HSPE weight revision `30de951ed2522771dbd4c6d4de16ce8b8850e49f`.
- SHA-256 of the sorted evaluation file manifest, covering 3,809 files, is
  `8f133e5d8bdb36d2795a56e7bc446a3e92bc30cba02f4d5e160ac858006a197f`.

To compare the prepared inputs using GNU utilities, run

```bash
(cd dataset/eval && find . -type f -print0 | LC_ALL=C sort -z | xargs -0 sha256sum | sha256sum)
```

# Four-tracker reference · F1@50 and frame alignment

[Back to the sample](README.md) · [Scoring method](../../BENCHMARK.md#the-design) · [Scores](scores.json)

This extract covers four trackers across all ten corpora. The simultaneous
pairwise tests cover only these six comparisons. The full registry can give
different significance decisions. Speed is measured only in the full rerun.

## Results

### Overall performance

| Tracker | Pitch F1@50c ↑ [95% CI] | Voicing F1 ↑ | Beats ↑ | Loses to ↓ | Undetermined |
|---|---:|---:|---:|---:|---:|
| HSPE | **0.830** [0.817, 0.843] | **0.872** | **3** | **0** | 0 |
| HSPE-Fast | 0.816 [0.802, 0.828] | 0.862 | 2 | 1 | 0 |
| SwiftF0 | 0.781 [0.768, 0.795] | 0.844 | 1 | 2 | 0 |
| RMVPE | 0.768 [0.752, 0.783] | 0.837 | 0 | 3 | 0 |

Voicing F1 measures voiced/unvoiced detection, regardless of pitch accuracy.

Brackets show 95% confidence intervals. Beats and loses to count statistically significant wins and losses after adjusting for all pairwise comparisons. Undetermined means the data do not resolve the difference.

### Performance by dataset

| Tracker | APLAWD ↑ | AVID ↑ | Bach10Synth ↑ | FDA ↑ | KEELE ↑ | OSFGlottis ↑ | SVD ↑ | SpeechSynth ↑ | URMP ↑ | Vocadito ↑ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| HSPE | **0.813** | 0.774 | **0.919** | **0.772** | **0.811** | **0.775** | **0.788** | **0.886** | **0.870** | **0.897** |
| HSPE-Fast | 0.789 | **0.775** | 0.906 | 0.751 | 0.808 | 0.742 | 0.787 | 0.867 | 0.857 | 0.873 |
| SwiftF0 | 0.732 | 0.739 | 0.905 | 0.707 | 0.769 | 0.703 | 0.761 | 0.809 | 0.838 | 0.847 |
| RMVPE | 0.727 | 0.759 | 0.841 | 0.719 | 0.772 | 0.714 | 0.755 | 0.842 | 0.689 | 0.862 |

Pitch F1 averaged over the 8 scored conditions within each corpus, using the same threshold as the overall score. Rows follow the overall ranking.

### Performance by recording condition

| Tracker | Clean ↑ | level ↑ | scene ↑ | room ↑ | mic ↑ | scene+room ↑ | scene+mic ↑ | room+mic ↑ | scene+room+mic ↑ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| HSPE | 0.950 | 0.951 | **0.801** | **0.871** | 0.950 | **0.707** | **0.796** | **0.870** | **0.698** |
| HSPE-Fast | **0.951** | 0.951 | 0.767 | 0.868 | 0.951 | 0.682 | 0.766 | 0.867 | 0.672 |
| SwiftF0 | 0.949 | **0.956** | 0.754 | 0.784 | **0.956** | 0.636 | 0.751 | 0.783 | 0.628 |
| RMVPE | 0.943 | 0.945 | 0.749 | 0.786 | 0.944 | 0.604 | 0.740 | 0.785 | 0.591 |

Pitch F1 averaged equally over the corpora. Clean (`identity`) is the unmodified audio and is excluded from the overall score. `level` applies only level normalization. All scored conditions use the same normalization.

### Factor effects and interactions

| Tracker | scene | room | mic | scene x room | scene x mic | room x mic | scene x room x mic |
|---|---:|---:|---:|---:|---:|---:|---:|
| HSPE | -0.160 | -0.088 | -0.004 | -0.016 | -0.006 | -0.001 | -0.003 |
| HSPE-Fast | -0.187 | -0.087 | -0.003 | -0.006 | -0.005 | -0.006 | -0.008 |
| SwiftF0 | -0.178 | -0.147 | -0.003 | 0.052 | -0.005 | -0.003 | -0.006 |
| RMVPE | -0.194 | -0.153 | -0.006 | 0.012 | -0.010 | -0.003 | -0.003 |

The scene, room and mic columns show the change in pitch F1 when that factor is enabled, averaged over all settings of the other factors. Negative values mean a loss. For pair interactions, a negative value means the combined loss exceeds the sum of the separate losses. A positive value means the combined loss is smaller. Pair interactions are averaged over both settings of the third factor. The three-factor interaction shows how the scene × room interaction changes when mic is enabled.

### Pitch accuracy

| Tracker | <10c ↑ | <25c ↑ | <50c ↑ | <200c ↑ | Octave up ↓ | Octave down ↓ |
|---|---:|---:|---:|---:|---:|---:|
| HSPE | **74.8** | **88.2** | **93.4** | **97.3** | **0.20** | **0.05** |
| HSPE-Fast | 71.6 | 87.0 | 92.6 | 96.4 | 0.32 | 0.17 |
| SwiftF0 | 67.7 | 84.8 | 91.4 | 95.6 | 0.34 | 0.42 |
| RMVPE | 68.5 | 83.3 | 89.8 | 94.6 | 0.76 | 0.52 |

Percentages among frames where both the tracker and reference are voiced and the reference pitch is verified and within the search range. Counts are pooled across all scored conditions and corpora at each tracker's selected threshold. Octave up and down count errors 1100–1300 cents above and below the reference pitch, respectively.

## Properties

Frame alignment and runtime do not contribute to the overall score.

### Frame alignment (chirp probe, ms)

| Tracker | Worst measured alignment error (ms) ↓ |
|---|---:|
| RMVPE | **0.30** |
| SwiftF0 | 0.92 |
| HSPE | 0.98 |
| HSPE-Fast | 8.56 |

Largest absolute time offset measured across chirp bands. A larger offset (for example, above 2 ms) can indicate an algorithm error or a model that learned to place pitch estimates too early or too late from misaligned training labels.

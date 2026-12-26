# D. Challenger search for the next quarter (written 2026-12-26, before any of its runs)

A separate file, because the published forecast carries the SHA-256 of PREREGISTRATION.md, which must not change.

**Question.** Which one changed setting per window, if any, deserves to challenge the frozen settings when new data comes?

**What this can show.** All outcomes used here were public, and these periods were already used for validation, the locked
tests or both. Results only choose challengers. They are never reported as evidence that a model is better. The live
forecast and the frozen settings do not change. Q4 2026 was still unreleased when this was written (HTTP 404).

**Folds.** Each repeats what the quarterly comparison would have done at a quarter's end: forecast from the date below, with
training dates every 14 days back from the last one, whose window closes by the forecast date. Outcome windows of one
length do not overlap. None reaches past 2026-09-30.

| Window | Forecast date | Window closes | Last training date | Training dates |
|---|---|---|---|---|
| 90 days | 2025-10-02 | 2025-12-31 | 2025-07-04 | 12 |
| 90 days | 2025-12-31 | 2026-03-31 | 2025-10-02 | 18 |
| 90 days | 2026-04-01 | 2026-06-30 | 2026-01-01 | 24 |
| 90 days | 2026-07-02 | 2026-09-30 | 2026-04-03 | 31 |
| 182 days | 2025-09-30 | 2026-03-31 | 2025-04-01 | 5 |
| 182 days | 2026-04-01 | 2026-09-30 | 2025-10-01 | 18 |

**Metric.** PR-AUC with the rows, labels and censoring of section B, averaged equally over a window's folds.

**Runs.** A run is one setting on all folds of one window. At most 20 are made: 2 baselines first (the frozen settings: 15
leaves for 90 days, 7 for 182), then 9 per window. Each makes one change to that window's baseline, on the same 43 features:
(1) running totals off (raw SMART 9, 12, 192, 193, 240, 241, 242); (2) 7-day changes off; (3) risk may never fall as SMART 5,
187, 197, 198 or their changes rise; (4) `learning_rate` 0.06; (5) `colsample_bytree` 0.25; (6) `min_child_samples` 50;
(7) `path_smooth` 100; (8) `extra_trees`. (9) Only if two or more pass: the two best together. No other run is made.
A run is stopped after 10 minutes. A crash or a stop uses up its run. A bug in the evaluator voids all runs and is disclosed
here. Folds, metric and rule are committed as code before the first run and not edited after it. Every run is logged and
published, whatever it shows.

**Keep rule.** Per window, a change passes if the 95% interval of its mean PR-AUC minus the baseline's lies wholly above zero
(2000 paired draws of whole drives, seed 42, a drawn drive keeping its rows in every fold) and its mean Brier score is no
higher than the baseline's. Of those that pass, the simplest within one standard error of the best is kept (standard error of
the paired difference; simplest = first in the list above). So at most one per window. A simpler setting that only
ties with the baseline is not kept, because the promotion rule could never promote it. With up to 9 tries per window, a lucky pass is
likely enough that passing proves nothing.

**Afterwards.** In `drives/quarterly.py`, a kept setting replaces the `CHALLENGERS` of its window, and the list becomes one per
window. A window where nothing is kept keeps its three. If the list changes, `PUBLIC_WHEN_LISTED` is set to the newest day public
at that commit (2026-09-30 while Q4 2026 is unreleased). If nothing is kept, neither changes. **Promotion still needs data
nobody has seen:** the unchanged rule in `docs/AUTOMATION.md`, first possible with Q4 2026 for 90 days (from 2026-10-02) and
Q1 2027 for 182 days (from 2026-09-30).

## Result (2026-12-26)

This is not evidence that any model is better. The periods had been used before, and with 8 tries per window a lucky pass is likely
enough. It only decides what is compared on new data. The live forecast and the frozen settings did not change.

18 runs were made, all with the code of commit `9ece286`, none crashed or was stopped. The plan above was public before the
runs. The code was committed locally before them but pushed after, so its order rests on this statement. The numbers come from
`results/challenger_search.json`. PR-AUC per fold is in the order of the table of folds. The gain is against the same
window's baseline, with its 95% interval.

| Window | Change | PR-AUC per fold | Mean PR-AUC | Mean Brier | Gain | Decision | Seconds |
|---|---|---|---|---|---|---|---|
| 90 days | baseline | 0.313, 0.376, 0.361, 0.359 | 0.3520 | 0.005108 |  | baseline | 40 |
| 182 days | baseline | 0.321, 0.336 | 0.3285 | 0.010791 |  | baseline | 16 |
| 90 days | running totals off | 0.340, 0.398, 0.360, 0.366 | 0.3660 | 0.005051 | +0.0139 (+0.0048 to +0.0222) | keep | 69 |
| 90 days | 7-day changes off | 0.308, 0.349, 0.365, 0.354 | 0.3441 | 0.005137 | -0.0079 (-0.0173 to +0.0035) | discard | 71 |
| 90 days | risk never falls as errors rise | 0.315, 0.361, 0.353, 0.350 | 0.3446 | 0.005159 | -0.0074 (-0.0156 to +0.0009) | discard | 73 |
| 90 days | learning_rate 0.06 | 0.316, 0.363, 0.363, 0.354 | 0.3491 | 0.005134 | -0.0029 (-0.0106 to +0.0048) | discard | 75 |
| 90 days | colsample_bytree 0.25 | 0.316, 0.369, 0.351, 0.342 | 0.3444 | 0.005163 | -0.0076 (-0.0174 to +0.0024) | discard | 70 |
| 90 days | min_child_samples 50 | 0.324, 0.355, 0.361, 0.354 | 0.3486 | 0.005136 | -0.0034 (-0.0090 to +0.0037) | discard | 71 |
| 90 days | path_smooth 100 | 0.316, 0.374, 0.363, 0.358 | 0.3528 | 0.005121 | +0.0007 (-0.0034 to +0.0052) | discard | 70 |
| 90 days | extra_trees | 0.282, 0.366, 0.342, 0.346 | 0.3340 | 0.005201 | -0.0180 (-0.0324 to -0.0033) | discard | 71 |
| 182 days | running totals off | 0.321, 0.341 | 0.3306 | 0.010739 | +0.0021 (-0.0064 to +0.0097) | discard | 33 |
| 182 days | 7-day changes off | 0.311, 0.334 | 0.3222 | 0.010845 | -0.0064 (-0.0142 to +0.0005) | discard | 33 |
| 182 days | risk never falls as errors rise | 0.313, 0.337 | 0.3248 | 0.010815 | -0.0038 (-0.0113 to +0.0035) | discard | 36 |
| 182 days | learning_rate 0.06 | 0.309, 0.336 | 0.3225 | 0.010876 | -0.0060 (-0.0146 to +0.0004) | discard | 33 |
| 182 days | colsample_bytree 0.25 | 0.315, 0.328 | 0.3218 | 0.010846 | -0.0068 (-0.0143 to +0.0005) | discard | 32 |
| 182 days | min_child_samples 50 | 0.317, 0.333 | 0.3248 | 0.010819 | -0.0038 (-0.0079 to +0.0005) | discard | 32 |
| 182 days | path_smooth 100 | 0.323, 0.338 | 0.3306 | 0.010786 | +0.0020 (-0.0016 to +0.0052) | discard | 32 |
| 182 days | extra_trees | 0.278, 0.310 | 0.2944 | 0.011161 | -0.0342 (-0.0530 to -0.0160) | discard | 32 |

- **90 days:** only "running totals off" passed, so it is kept and replaces the three listed challengers. Its gain comes mostly from the
  two earlier folds. In the two later ones it is close to the baseline.
- **182 days:** nothing passed, so its three challengers stay.
- **Run 9 (two changes together)** was not made, because no window had two that passed.
- `PUBLIC_WHEN_LISTED` stays 2026-09-30: Q4 2026 was still unreleased when the list changed.

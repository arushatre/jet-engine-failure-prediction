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

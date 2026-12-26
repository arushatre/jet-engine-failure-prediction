# Evaluation plans, written before the results

Each section is committed before its evaluation is run. Later changes are added as dated amendments;
nothing above an amendment is edited. Results are reported whatever they show.

## A. Trust layer for the engine model (2026-12-26)

**Question.** When an engine's readings go wrong, does the system notice, name the right sensor and
stop giving bad answers, without crying wolf as healthy engines wear out?

**Engines.** The 100 FD001 *training* engines, shuffled once with seed 42: 50 to learn normal
behaviour ("fit"), 20 to set thresholds ("tune"), 30 to evaluate. The FD001 test engines are not
used. The 30 are scored once, after the detector and its thresholds are committed.

**Predictions.** The published model has seen all 100 of these engines, so its errors on them would
look too good. Errors here come from a model with the same settings trained only on the 70 fit and
tune engines, with its conformal margin learned inside those 70. The live system then uses the same
detector settings refitted on all 100, and the page says which numbers belong to which.

**Faults.** One sensor of one engine goes wrong at a random cycle between 40 and 20 before failure
(seed 42), and stays wrong. Sizes are in SDs of that sensor's reading around its own trailing
30-cycle mean on fit engines. Every engine and sensor gets every fault.

| Fault | Used for tuning | Used only in the evaluation |
|---|---|---|
| Frozen at its last value | yes | yes (same fault, new engines) |
| Added noise | 3 SD | 2 and 5 SD |
| Sudden offset, up and down | 4 SD | 3 and 6 SD |
| Slow drift, up and down | 6 SD over 40 cycles | 5 SD over 25 and over 60 cycles |
| Missing | from then on | from then on; and one reading in three |
| Wrong scale (reading moves twice as far from its healthy mean) | no | yes |
| Two and four sensors offset by 4 SD at once | no | yes |
| Drift that copies normal wear, at twice the engine's own rate | no | yes; expected to be missed |

**Unfamiliar engines.** All training engines of FD002 (six operating conditions) and FD003 (an extra
failure mode). Neither is used for fitting or tuning. FD003 also contains FD001's failure mode, and
its engines may look normal early on, so acceptance there is not automatically a mistake.

**States.** TRUST: nothing suspicious. CAUTION: one or two suspect sensors, or a short history. Each
suspect sensor is replaced by its estimate from the other sensors, the engine is predicted again, and
the range covers both ranges. DON'T TRUST: three or more suspect sensors, or an engine unlike the
training data; no number is given.

**Thresholds.** Chosen on the tune engines for the highest detection rate that keeps non-TRUST cycles
at or below 0.5% of clean cycles from cycle 30 to failure.

**Headline.** The share of evaluation-only single-sensor faults noticed within 20 cycles, averaged
equally over fault settings, next to the false alarm rate on the 30 clean, complete lives.

**Also reported**
- False alarms: share of clean cycles, and share of engines with at least one; by life stage.
- Per fault: detection within 20 cycles, median delay, and how often the right sensor is named first.
- RMSE (RUL capped at 125) for accepted, cautioned and refused cycles after a fault, with and without
  the trust layer. For refused cycles, the error the number would have had.
- Coverage of the CAUTION range against its nominal 80%. It is a heuristic with no guarantee:
  conformal coverage does not hold once the data has shifted.
- FD002 and FD003: share refused in each third of life, and error on what was accepted. For FD002, next
  to a rule that only looks at the operating settings.
- 95% bootstrap intervals that resample whole engines.

**Baseline.** Fixed lower and upper limits per sensor, plus the missing check, with the margin set on the
same tune engines to the same 0.5% budget.

**Decision rules**
1. The detector is used only if its headline rate beats the baseline's, with the 95% interval of the
   difference above zero, and its false alarm share on evaluation engines is at most 2%. Otherwise the
   baseline is used, and the README says so.
2. Each check is removed if, on the tune engines, leaving it out costs less than 1 percentage point of
   detection averaged over the tuning faults and unfamiliar-engine checks are unaffected. Decided before
   the 30 engines are opened.

### Amendment to A (2026-12-26, before the 30 engines, FD002 or FD003 were opened)

Written after tuning and an independent review. The review also ran the evaluation-only fault types on the 20 *tune*
engines (83.5% noticed, against 48.3% for the baseline). No limit, check or rule was changed after seeing that.

What the code does where the plan above was unclear or different:
- Checks are removed one at a time, the least useful first, and the rest are measured again each round. Read literally, rule 2
  would have removed three checks at once ("jump", "noisy", "drift"), but with "jump" gone the other two are worth 7.8 and
  15.2 points. Only "jump" was removed. Which checks survive changes when the engines are split differently, so no claim is
  made that each one is proven alone.
- The unfamiliar-engine limit is the highest value seen on clean tune engines. That check is never up for removal, because no
  tuning fault can show its worth.
- The start of a fault is drawn for each engine and sensor. The first bad cycle has 19 to 39 cycles left.
- "Within 20 cycles" means on the first 20 bad cycles. Delay is counted from 0. Any state other than TRUST counts as noticed,
  even if the wrong sensor is named; naming is reported separately.
- "Healthy mean" is the mean of the fit engines' first 30 cycles.
- "Copies wear" adds the change in the sensor's own trailing mean. It is 1 of the 13 headline settings.
- In multi-sensor faults the other sensors and the directions are random.
- Tuning errors come from a model trained on the 50 fit engines, evaluation errors from one trained on the 70.
- The model's *settings* were chosen earlier by cross-validation on all 100 training engines, these 30 included, so its errors
  may look slightly better than on new engines. The detector never used the 30.

Added to the report, with no change to any rule:
- False alarms by cycles left. On the tune engines they all came in the last 9 cycles of 3 engines, which one overall share hides.
- Coverage of the range on clean cycles, by cycles left. All faults start late in life, where ranges are widest compared with
  the errors, so the CAUTION coverage alone would flatter the method.

## B. Drive failure model (written 2026-12-26, before any drive model was fitted)

**What had been seen by then.** Counts for three shortlisted drive models on 2025-01-01 to 2025-09-30
(`results/drive_choice.json`, from `python -m drives.choose`). No outcome after 2025-09-30 had been counted, and nothing
from Q3 2026 had been downloaded.

**Question.** On this date, what is the chance that this drive fails within 90 days, and within 182 days?

**Drive model: ST12000NM0008.** Of the three it had the most failures (374, spread 104, 138, 132 over the quarters) and is
the only one that reports SMART 187 and 188, two standard warning counters. Its SMART columns did not change. 32 of 19,145
drives left without a recorded failure, more than the other two (9 of 10,195 and 8 of 37,705) but still 0.2%. This is a
choice of data to study. It says nothing about whether a brand or model is good.

**Row.** One drive that reported on one forecast date. Features use that day and earlier only. Training dates go back every
14 days from the last training date, as long as 30 earlier days of data exist. No healthy rows are sampled away.

**Label.** 1 if `failure` = 1 on any day in (date, date + window]. 0 if it did not fail and reported on any of the last 7
days of the window or later (most drives miss single days now and then). Otherwise censored: left out of training and of
the metrics, always counted and reported. Sensitivity check: every metric again with censored drives as 0.

**Dates.** Each window closes before the next period's forecast date.

| Window | Last training date | Validation date | Locked test date |
|---|---|---|---|
| 90 days | 2025-12-30 | 2026-03-31 | 2026-06-30 |
| 182 days | 2025-03-30 | 2025-09-29 | 2026-03-31 |

Both tests need Q3 2026. They are opened together, once, after a commit that freezes features, settings, K and code. The
182-day model is chosen and frozen first, using data to 2026-03-30 only, because the 90-day validation shows outcomes
inside the 182-day test window.

**Features.** Power-on hours, temperature, and every SMART column that was complete in training; for the counters also the
change over 7 and 30 days. Seagate packs several numbers into raw 188 and 240, so only their lowest 16 and 32 bits are used.
The serial number is never a feature.

**Same drive in several periods.** Expected: live drives have been seen before. Intervals resample whole drives, and results
are also given for drives that never appeared in training.

**Models, on identical rows.** Fleet failure rate; age alone; a warning rule (how many of SMART 5, 187, 188, 197 and 198 are
above zero, ties broken by 197, then 5, then age); logistic regression; LightGBM with at most 4 settings.
Chosen on validation PR-AUC. In that order of simplicity, the simplest model whose PR-AUC is within one standard error
of the best ships (standard error of the paired difference, resampling whole drives).

**Headline.** Precision in the top K = 100 for the 90-day window, with its lift over the fleet rate. K is a workable number
of drives to inspect and is below the roughly 125 failures expected in a quarter. Also: recall at K, PR-AUC, and
calibration (reliability table, Brier score against the fleet rate), all with 95% whole-drive intervals. Never accuracy.
A top-K drive that is censored is neither hit nor miss and is listed; precision is also given counting it as a miss.

**Expected noise.** With K = 100, one drive moves precision by 1 point and its standard error is about 5 points.

**After the test.** Whatever the result, it is published. Then the same frozen settings are retrained on all closed windows,
and that model makes the live forecast from 2026-09-30.

### Amendment to section B (2026-12-26, after validation, before any Q3 2026 data was downloaded)

A review of the validation code found three gaps between it and the plan. No feature or setting changed, and both
validations were rerun: the same models are chosen (182 days: LightGBM with 7 leaves; 90 days: LightGBM with 15 leaves).

1. **Failures on the forecast date.** A drive recorded as failed on the forecast date itself is no longer forecast. It is
   counted separately. There was one such drive on 2026-03-31 and none on 2025-09-29.
2. **Censored drives in the top 100.** The code removed censored drives before ranking, which a real forecast cannot do.
   Now every drive is ranked and censored ones keep their place. **The headline is hits / 100, so a censored drive counts as
   no hit.** This is the stricter of the two versions in the plan, and it lowers the validation result for 182 days from 60 to
   55 hits (7 censored). The version that leaves them out is reported beside it. Recall uses the same hits. PR-AUC and the Brier
   score still leave censored drives out, with the censored-as-0 version beside them.
3. **One more baseline, not eligible to be chosen.** The 30-day change in SMART 187 alone, as a one-variable logistic
   regression. It was thought of after validation, where it got 47 and 40 hits, so it is labelled post hoc.

Clarified: the test uses the models as validated, fitted on training dates up to the one in the table, with no refit in between.
"Drives that never appeared in training" are only counted: there are none on either test date. SMART 3 is left out because it
never changes. One drive in the data reports again after its recorded failure; its first failure is the one used. The test
compares the chosen model with every baseline, not with the LightGBM settings that lost.

**What had been seen by then.** Outcomes up to 2026-06-29, through the 90-day validation. Those days are inside the 182-day
test window (2026-04-01 to 2026-09-29), so that test is not fully unseen. The 182-day model was chosen and committed
(e7225c8) before the 90-day validation was run, and nothing about it has changed since. The 90-day test window lies wholly
in data that has not been downloaded.

**Drives that were silent on the forecast date.** Only drives that reported on the date are forecast, so recall is measured
among those. Some drives stop reporting shortly before their failure is recorded and are missed by design. They are counted:
5 failures beside 239 forecastable ones for the 182-day validation, 22 beside 122 for the 90-day one.

**Margin over the best simple signal.** In validation the lead over SMART 187 alone in the top 100 was not clear (95%
intervals: -1 to +17 hits for 182 days, -1 to +14 for 90 days).

## C. Public drive forecasts (written 2026-12-26, before the first one was made)

**What is published.** One folder per data cutoff, `forecasts/<cutoff>/`: the top 100 drives for each window with
probability, rank and main signals, the probability of every active ST12000NM0008 drive, the fitted models, two baseline
lists and a SHA-256 for each file. It is committed, tagged and released on GitHub. A published folder is never edited. A
correction is a new entry that names the old one.

**First forecast.** Data cutoff 2026-09-30, the last day of the newest public quarter. Two windows: 90 days, closing
2026-12-29, and 182 days, closing 2027-03-31. Settings are the ones frozen in section B, fitted again on every forecast date
whose window had closed by the cutoff.

**What can be claimed.** Backblaze releases a quarter some weeks after it ends. When the forecast is published, part of
each window has already happened, but its results are not public. So it is "published before the results were released".
Only days after the publishing date are about the future.

**Scoring rule.** A window is PENDING until data to its closing day is public, and is never scored early. Labels are those
of section B. Then, for each window:

1. *Whole window:* hits / 100 in the published list, a drive that left without a failure counting as no hit, with the same
   for each baseline list, the lift over the failure rate of all forecast drives, recall, PR-AUC and Brier score.
2. *After publishing:* the same lists, keeping only drives that had not failed on or before the publishing date and that
   reported on that date or later. A hit is a failure after the publishing date and inside the window. Hits are given out of
   the drives still on the list.

For the 182-day window the second part is the headline. For the 90-day window only a few days are left after publishing, so
its headline is the first part, labelled "published before the results were released".

**Baseline lists,** fixed in the same release: the warning rule of section B, and the 100 drives with the largest 30-day
increase in SMART 187. Neither depends on the window.

**Backtests** use the same code on an earlier cutoff, with a publishing date 87 days after it, the same delay as the first
live forecast. They are always labelled BACKTEST. The settings were chosen on 2025-09-29 and 2026-03-31, so a backtest whose
window overlaps the 182 or 90 days after those dates shows that the loop works. It is not new evidence that the model does.

**Gate.** Nothing is published unless a skeptic and a separate verifier each approve in writing, the same code has produced a
scored backtest, a rebuild gives identical files, and Q4 2026 is still not public.

**Disclosure (2026-12-26).** While the ledger code was being tried, a backtest from 2025-12-31 was scored. Its 182-day window
closes on 2026-07-01, so that run read one day of Q3 2026 outcomes, in totals only, before the locked tests of section B
were opened. The models and settings were already frozen and public (tag `drives-freeze`) and did not change.

### Amendment to C (2026-12-26, after a review, before the first forecast was made)

**Scoring.**
- *Data used.* A window is scored from data up to its closing day and nothing later, so a score does not depend on when it is
  run. The words "or later" in section B's label do not apply here.
- *Missing days.* If a released quarter lacks up to 3 daily files inside the window, the window is scored anyway. Those days
  count as days without reports and are listed in the result. A failure recorded only in a missing file cannot be counted.
  With more than 3 missing, or without the closing day, the window is not scored and is reported as an error. Other windows
  and forecasts are still scored. Training still needs every day.
- *Undefined numbers.* A ratio with nothing to divide by, such as recall when nothing failed, is null. Bootstrap draws where
  that happens are skipped.

**What a forecast file says.** Whether it is LIVE or BACKTEST, which model made each window (name and SHA-256), and the
SHA-256 of this document. A backtest's date is called `simulated_publishing_date`. Training failures are given as rows (one
drive on one forecast date) and as distinct drives.

**Baseline ties.** Exact ties follow the serial number: ascending in the SMART 187 list, descending in the warning rule,
after its own tie-breaks. SMART 1 and 7 are normalized scores, where lower is worse.

**What makes it tamper evident.** The checksums inside a folder only catch accidents, because whoever edits a file can edit
them too. The evidence is the pushed tag and the GitHub release. A correction goes in `forecasts/<cutoff>-r2/`, with a
`corrects` field in its `forecast.json` that names the old folder. Both stay public and both are scored.

**Correction to the disclosure above.** "In totals only" was wrong. For the window closing 2026-07-01 the run also wrote a
local file, `results/ledger.json`, with the outcome of each of the 100 listed drives. That file was never committed. It and
the trial forecast have been deleted.

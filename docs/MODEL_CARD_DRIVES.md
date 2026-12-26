# Model card: hard drive failure model

## What it is

Two LightGBM models that estimate the chance that one hard drive fails within 90 days, and within
182 days. They cover one drive model, ST12000NM0008. It was picked because it had the most
failures of three candidates and reports two standard warning counters. This says nothing about
whether any brand or model is good or bad.

The models mostly rank drives that are already showing errors. In the locked tests their top 100
showed no clear lead over a much simpler signal, the 30-day change in SMART 187 (reported
uncorrectable errors).

## Intended use

Learning, and publishing forecasts that can later be checked against public data.

**Not for** real maintenance, replacement, purchase or safety decisions. Not for comparing brands
or models. Neither Backblaze nor NASA has reviewed or endorsed this project.

## Data and credit

Daily drive statistics published by Backblaze:
[Hard Drive Test Data](https://www.backblaze.com/cloud-storage/resources/hard-drive-test-data).
Thank you to Backblaze for releasing it. This project cites it as the source and does not sell the
data. The licence in this repository covers the code. It does not cover the Backblaze data.

From 2025-01-01 to 2025-09-30, ST12000NM0008 had 19,145 drives, 5,161,403 drive days and 374
recorded failures. Of the failed drives, 312 had a warning counter above zero 7 days before.
So did 2,935 drives that never failed.

## Training and splits

- **Row:** one drive on one forecast date. Features use that day and earlier only. The serial
  number is never a feature.
- **Features:** power-on hours, temperature, SMART counters, and each counter's change over 7 and
  30 days.
- **Label:** failed within the window, or survived it. A drive that left without a recorded failure
  is censored.
- **Split by time:**

| Window | Last training date | Validation date | Locked test date |
|---|---|---|---|
| 90 days | 2025-12-30 | 2026-03-31 | 2026-06-30 |
| 182 days | 2025-03-30 | 2025-09-29 | 2026-03-31 |

- **Choice:** the simplest model within one standard error of the best validation PR-AUC. That
  gave LightGBM with 15 leaves for 90 days and 7 leaves for 182 days.
- The plan was written before any drive model was fitted
  ([PREREGISTRATION.md](PREREGISTRATION.md), section B).

"Failures" in training counts are rows, not separate drives: a drive that fails is counted once for
each forecast date up to a window before its failure. In the first live forecast, 4,543 failure rows
come from 858 drives (90 days) and 7,826 come from 869 (182 days).

## Validation results

These are **validation** numbers. The models were chosen on them, so they are likely to look better
than the test. Headline: hits among the 100 highest ranked drives. A censored drive counts as no
hit. Intervals are 95% and resample whole drives.

### Validation, 90 days (from 2026-03-31)

18,420 drives, 122 failures. Trained on 451,062 rows with 2,893 failures (rows, not drives).

| Model | Hits in top 100 | Recall | PR-AUC | Brier |
|---|---|---|---|---|
| Fleet failure rate | 0.7 (expected) | 0.5% | 0.007 | 0.0066 |
| Age alone | 1 | 0.8% | 0.008 | 0.0066 |
| Warning rule | 29 | 23.8% | 0.195 | 0.0060 |
| Logistic regression | 42 | 34.4% | 0.306 | 0.0055 |
| 30-day change in SMART 187 (post hoc) | 40 | 32.8% | 0.211 | 0.0060 |
| Chosen LightGBM | 45 | 36.9% | 0.375 | 0.0051 |

Chosen model intervals: hits 34 to 57, recall 30.1% to 44.4%, PR-AUC 0.298 to 0.467.

### Validation, 182 days (from 2025-09-29)

18,715 drives, 239 failures. Trained on 95,286 rows with 1,277 failures (rows, not drives).

| Model | Hits in top 100 | Recall | PR-AUC | Brier |
|---|---|---|---|---|
| Fleet failure rate | 1.3 (expected) | 0.5% | 0.013 | 0.0126 |
| Age alone | 0 | 0.0% | 0.013 | 0.0126 |
| Warning rule | 30 | 12.6% | 0.173 | 0.0113 |
| Logistic regression | 44 | 18.4% | 0.241 | 0.0114 |
| 30-day change in SMART 187 (post hoc) | 47 | 19.7% | 0.151 | 0.0119 |
| Chosen LightGBM | 55 | 23.0% | 0.318 | 0.0102 |

Chosen model intervals: hits 44 to 65, recall 18.6% to 27.2%, PR-AUC 0.252 to 0.384.

### Read these with care

- Most failures are missed. The top 100 held 36.9% at 90 days and 23.0% at 182 days.
- About half of the top 100 were not hits.
- Other LightGBM settings had more hits at 182 days (57 against 55). The rule picks on PR-AUC.
- The lead over the change in SMART 187 alone is not clear: -1 to +14 hits at 90 days and -1 to +17
  at 182 days. That baseline was thought of after validation.

## Test results

Both locked tests were opened once, together, after the settings and code were frozen and public.
The models are the validated ones, not fitted again.

### Locked test, 90 days (from 2026-06-30)

18,362 drives, 144 failures.

| Model | Hits in top 100 | Recall | PR-AUC | Brier |
|---|---|---|---|---|
| Fleet failure rate | 0.8 (expected) | 0.5% | 0.008 | 0.0078 |
| Age alone | 0 | 0.0% | 0.007 | 0.0078 |
| Warning rule | 33 | 22.9% | 0.194 | 0.0070 |
| Logistic regression | 44 | 30.6% | 0.319 | 0.0066 |
| 30-day change in SMART 187 (post hoc) | 45 | 31.2% | 0.244 | 0.0069 |
| Chosen LightGBM | 48 | 33.3% | 0.365 | 0.0061 |

Chosen model intervals: hits 38 to 58, recall 27.0% to 39.8%, PR-AUC 0.288 to 0.448.
Lead over the change in SMART 187 alone: -3 to +11 hits, PR-AUC +0.069 to +0.169.

### Locked test, 182 days (from 2026-03-31)

18,420 drives, 272 failures.

| Model | Hits in top 100 | Recall | PR-AUC | Brier |
|---|---|---|---|---|
| Fleet failure rate | 1.5 (expected) | 0.5% | 0.015 | 0.0147 |
| Age alone | 1 | 0.4% | 0.015 | 0.0147 |
| Warning rule | 42 | 15.4% | 0.200 | 0.0132 |
| Logistic regression | 57 | 21.0% | 0.296 | 0.0123 |
| 30-day change in SMART 187 (post hoc) | 59 | 21.7% | 0.200 | 0.0131 |
| Chosen LightGBM | 59 | 21.7% | 0.320 | 0.0120 |

Chosen model intervals: hits 49 to 71, recall 18.1% to 25.7%, PR-AUC 0.261 to 0.383.
Lead over the change in SMART 187 alone: -8 to +9 hits, PR-AUC +0.083 to +0.155.

Planned check, with censored drives counted as 0 instead of left out: the chosen model's PR-AUC goes
from 0.365 to 0.362 at 90 days and from 0.320 to 0.315 at 182 days. The Brier score goes from
0.0061 to 0.0061 at 90 days and from 0.0120 to 0.0119 at 182 days.

### What the tests show

- **No clear lead in the top 100 over SMART 187 alone.** The model had 48 hits against 45 at 90 days,
  and 59 against 59 at 182 days. Both intervals include zero.
- Its PR-AUC, which looks at the whole ranking and not only the top 100, was higher than that
  signal's in both tests. Against logistic regression it was clearly higher at 90 days only.
- It beat the warning rule in the top 100 in both tests.
- Most failures were still missed: the top 100 held 33.3% of them at 90 days and 21.7% at 182 days.

### Reliability in the locked tests

**The chances run low.** Added up over all drives, the model expected 124 failures at 90 days and 144
were seen. At 182 days it expected 218 and 272 were seen.

The tables leave out censored drives (152 at 90 days, 212 at 182 days), because their outcome is not
known. Leaving is not always final: some drives report again after a week or more of silence.
"Predicted" is the average chance given in the band. "Seen" is the share that failed.

90 days:

| Chance given | Drives | Failures | Predicted | Seen | Seen, 95% interval |
|---|---|---|---|---|---|
| 0% to 0.2% | 7,680 | 16 | 0.16% | 0.21% | 0.12% to 0.33% |
| 0.2% to 0.5% | 8,815 | 24 | 0.28% | 0.27% | 0.17% to 0.39% |
| 0.5% to 1% | 985 | 10 | 0.66% | 1.02% | 0.41% to 1.62% |
| 1% to 2% | 287 | 11 | 1.36% | 3.83% | 1.74% to 6.27% |
| 2% to 5% | 204 | 9 | 3.15% | 4.41% | 1.96% to 7.35% |
| 5% to 10% | 76 | 12 | 7.27% | 15.79% | 7.89% to 23.68% |
| 10% to 25% | 63 | 13 | 16.48% | 20.63% | 11.11% to 30.20% |
| 25% to 50% | 50 | 18 | 35.04% | 36.00% | 23.95% to 48.05% |
| 50% to 100% | 50 | 31 | 69.62% | 62.00% | 48.00% to 76.00% |

182 days:

| Chance given | Drives | Failures | Predicted | Seen | Seen, 95% interval |
|---|---|---|---|---|---|
| 0% to 0.2% | 74 | 0 | 0.19% | 0.00% | 0.00% to 0.00% |
| 0.2% to 0.5% | 8,529 | 47 | 0.38% | 0.55% | 0.40% to 0.72% |
| 0.5% to 1% | 6,403 | 44 | 0.66% | 0.69% | 0.50% to 0.89% |
| 1% to 2% | 2,219 | 27 | 1.31% | 1.22% | 0.81% to 1.67% |
| 2% to 5% | 528 | 35 | 3.13% | 6.63% | 4.55% to 8.90% |
| 5% to 10% | 193 | 17 | 7.03% | 8.81% | 5.18% to 13.47% |
| 10% to 25% | 143 | 34 | 15.19% | 23.78% | 16.78% to 30.77% |
| 25% to 50% | 66 | 30 | 36.22% | 45.45% | 33.33% to 57.58% |
| 50% to 100% | 53 | 38 | 66.96% | 71.70% | 60.33% to 83.02% |

- Not every band is low. At 90 days, drives given 50% or more averaged 69.62% and 62.00% failed. The high
  bands hold few drives, so their intervals are wide. The interval for the 74 drives with no failures
  is only zero because resampling cannot invent one.
- **What it means for "replace, watch or leave".** The demo compares the raw chance with a line set by
  the two costs: replace above early swap cost / failure cost, watch above half of that. With chances
  that run low, it tends to replace and watch fewer drives than those costs call for. For example, at 182
  days the 10% to 25% band averaged 15.19%, but 23.78% failed. With the line at
  20%, a drive given 15% is watched, not replaced.
- Nothing has been recalibrated. The live forecast uses the same settings fitted on later data, and
  its chances have not been scored yet.

## Backtests

The code that makes the live forecast, run on earlier cutoffs. The publishing date is simulated, 87
days after the cutoff. The backtests overlap dates used to choose or test the settings, so they show
that the loop works. They are not new evidence. Numbers are hits, and the last three columns give
hits / drives still on the list, counting only failures after the publishing date.

| Cutoff | Window | Model | SMART 187 change | Warning rule | Model, after | SMART 187 change, after | Warning rule, after |
|---|---|---|---|---|---|---|---|
| 2025-12-31 | 90 days | 46 | 38 | 25 | 1 / 52 | 0 / 59 | 0 / 73 |
| 2025-12-31 | 182 days | 65 | 54 | 39 | 19 / 51 | 16 / 59 | 14 / 74 |
| 2026-03-31 | 90 days | 47 | 40 | 29 | 1 / 52 | 1 / 59 | 1 / 71 |
| 2026-03-31 | 182 days | 63 | 59 | 42 | 22 / 59 | 20 / 61 | 14 / 72 |
| 2026-06-30 | 90 days | 45 | 45 | 33 | 1 / 53 | 1 / 53 | 1 / 64 |

- **Few hits come after the publishing date.** At 90 days it was 1 in each backtest, because only a
  few days of the window are left. At 182 days it was 19 of 65 and 22 of 63.
- Most hits in a 90-day forecast had therefore already happened when it was published. Their results
  were just not public yet.
- Windows still open are PENDING and are not counted anywhere.

## Limitations

- Each window was tested from a single forecast date. The intervals resample drives, so they do not
  cover how much results change from one quarter to the next.
- One drive model, in one company's data centres and workloads.
- Only drives that reported on the forecast date are forecast. Some stop reporting just before a
  failure is recorded and are missed by design: 22 for the 90-day validation, 5 for the 182-day
  validation, 3 for the 90-day test and 23 for the 182-day test.
- The 90-day validation shows outcomes inside the 182-day test window, so that test is not fully
  unseen. The 182-day model was chosen and committed first.
- There are no drives that never appeared in training on either test date, so nothing is known
  about new drives.
- The signals listed beside a forecast are model contributions, not causes.

## Rebuild

```
python3.11 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/python -m drives.extract Q1_2025   # repeat for each quarter to Q3_2026
.venv/bin/python -m drives.choose
.venv/bin/python -m drives.model 182         # then 90; move results/drives.json aside first
```

Extraction reads Backblaze's zip files over the network and keeps one small file per day.

## Version

Settings and code frozen at the git tag `drives-freeze`.

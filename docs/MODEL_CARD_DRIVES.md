# Model card: hard drive failure model

## What it is

Two LightGBM models that estimate the chance that one hard drive fails within 90 days, and within
182 days. They cover one drive model, ST12000NM0008. It was picked because it had the most
failures of three candidates and reports two standard warning counters. This says nothing about
whether any brand or model is good or bad.

The models mostly rank drives that are already showing errors.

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

## Validation results

These are **validation** numbers. The models were chosen on them, so they are likely to look better
than the test. Headline: hits among the 100 highest ranked drives. A censored drive counts as no
hit. Intervals are 95% and resample whole drives.

### Validation, 90 days (from 2026-03-31)

18,420 drives, 122 failures. Trained on 451,062 rows with 2,893 failures.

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

18,715 drives, 239 failures. Trained on 95,286 rows with 1,277 failures.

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

Locked test results: added after the test is opened.

## Limitations

- One drive model, in one company's data centres and workloads.
- Only drives that reported on the forecast date are forecast. Some stop reporting just before a
  failure is recorded and are missed by design: 22 for the 90-day validation, 5 for the 182-day
  validation.
- The 90-day validation shows outcomes inside the 182-day test window, so that test is not fully
  unseen. The 182-day model was chosen and committed first.
- There are no drives that never appeared in training on either test date, so nothing is known
  about new drives.
- The signals listed beside a forecast are model contributions, not causes.

## Rebuild

```
python3.11 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/python -m drives.extract Q1_2025   # repeat for each quarter to Q2_2026
.venv/bin/python -m drives.choose
.venv/bin/python -m drives.model 182         # then 90; move results/drives.json aside first
```

Extraction reads Backblaze's zip files over the network and keeps one small file per day.

## Version

Settings and code frozen at the git tag `drives-freeze`.

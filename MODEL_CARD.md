# Model card: jet engine remaining life, with a trust layer

## What it is

Two parts that run together.

- **Engine model (`fd001-v1`).** LightGBM. It estimates how many flight cycles a turbofan engine
  has left, capped at 125, with a range. It raises an alert when the estimate is below 30 cycles.
- **Trust layer (`trust-v1`).** It checks the sensor readings each cycle and answers TRUST,
  CAUTION or DON'T TRUST. In CAUTION, a suspect sensor is replaced by an estimate from the other
  sensors and the range is widened. In DON'T TRUST, no number is given.

## Intended use

Learning, demonstration and discussion of how to evaluate a failure model and what to do when its
inputs go wrong.

**Not for** real maintenance, airworthiness or safety decisions, on any engine. It was built on
simulated data. NASA has not reviewed or endorsed this project.

## Data and credit

NASA C-MAPSS, subset FD001. The data is **simulated**: one operating condition and one failure
mode. FD001 has 100 training engines run to failure and 100 test engines that stop earlier.
Source: [CMAPSSData.zip](https://data.nasa.gov/docs/legacy/CMAPSSData.zip). Reference: Saxena,
Goebel, Simon and Eklund, "Damage propagation modeling for aircraft engine run-to-failure
simulation", PHM 2008. The trust layer is also checked against FD002 and FD003.

The licence in this repository covers the code. It does not cover the NASA data.

## Training and splits

- 14 of 21 sensors. For each: the current reading, and its mean, standard deviation and slope over
  the last 30 cycles. Plus the cycle count. Only past and current cycles of the same engine.
- Settings were chosen by 5-fold cross-validation that keeps each engine in one fold.
- Features, model and alert cutoff were frozen (commit `ae87e52`) before the test set was scored.
  Public history cannot prove that order: see [What the public history
  shows](#what-the-public-history-shows).
- Trust layer: the 100 training engines were split into 50 to learn normal behaviour, 20 to set
  limits and 30 to evaluate. The plan was written first
  ([docs/PREREGISTRATION.md](docs/PREREGISTRATION.md), section A). The 30 were opened once.

## Engine model results (100 test engines)

| Model | RMSE, capped at 125 | RMSE, raw | NASA score (lower is better) |
|---|---|---|---|
| Mean baseline | 41.94 | 43.07 | 33,629 |
| Linear regression | 18.17 | 19.47 | 623 |
| Random forest | 12.05 | 13.39 | 244 |
| LightGBM (published) | 11.28 | 12.63 | 217 |

- Capped RMSE is 11.28, with a 95% interval of 9.3 to 13.1.
- The lead over the random forest is small, and 100 engines are not enough to confirm it.
- In cross-validation the same model scored 13.06 (standard deviation 0.96 between folds). Expect
  about 13 on new engines, not 11.
- **Alert:** 25 engines had fewer than 30 cycles left. It caught 22, missed 3 and raised 1 false
  alarm. Precision 96%, recall 88% (95% interval 74% to 100%).
- **Early warning** (secondary): caught 25, missed 0, with 2 false alarms.
- **Range** (secondary): meant to hold the true value 80% of the time. It held it for 85% of test
  engines and is 30 cycles wide on average. In validation it ranged from 72.2% to 86.5% across folds.

The random forest, early warning and range were added after the test set had been opened.

LightGBM's capped RMSE is 73% lower than the mean baseline and 38% lower than linear regression.

| Validation, capped RMSE | Mean of 5 folds | SD between folds |
|---|---|---|
| Mean baseline | 41.89 | 1.31 |
| Linear regression | 19.45 | 1.12 |
| Random forest | 14.30 | 1.46 |
| LightGBM | 13.06 | 0.96 |

| Recall in validation, by true cycles left | 0-14 | 15-19 | 20-24 | 25-29 | All |
|---|---|---|---|---|---|
| Alert | 100% | 99.6% | 89.2% | 62.4% | 91.9% |
| Early warning | 100% | 100% | 99.2% | 90.0% | 98.2% |

The early warning is the low end of the predicted range falling below 30. Its cost is more false
alarms: at the validation cut points, precision drops from 94% to 87%.

The test numbers have not changed since the first scoring. The random forest, early warning and
range had their design and acceptance rule committed before they were scored. The range then
changed twice: a margin was added after validation, and a bug in its upper end was fixed after a
first test run ([PLAN.md](PLAN.md)).

![Predicted against true cycles left](results/test_predictions.png)

## Method

1. **Target:** an engine's last cycle minus its current cycle, capped at 125 because healthy
   engines look alike.
2. **Sensors:** 7 of 21 are dropped. Six are constant, and s6 has only two values, with one filling
   98% of rows.
3. **Features:** as under Training and splits above.
4. **Validation:** 5 folds that keep engines whole. Sensors and scaling are chosen inside each fold.
   Each held-out engine is scored at 20 random cut points, because test engines also stop before
   failure. The mix differs: 27% of cuts have 125 or more cycles left, against 11% of test engines,
   so validation and test RMSE are not like for like.
5. **Improvement:** six ideas were listed, with an acceptance rule, before any was run
   ([PLAN.md](PLAN.md)). Five were kept; stronger regularisation was rejected
   ([log](results/experiments.txt)).
6. **Alert cutoff:** 30 catches 91.9% of at-risk cycles in validation (95% interval 90.0 to 93.5%),
   above the 90% target, so it was not raised.
7. **Range and early warning:** two more LightGBM models predict the 10th and 90th percentiles. The
   range is widened by a conformal margin of 2.5 cycles learned from out-of-fold errors. The early
   warning uses the 10th percentile without that margin.

![Sensor readings as three engines approach failure](results/sensors.png)

## Trust layer results (30 held-back engines)

These faults are injected into simulated data. The errors come from a model trained on the other
70 engines. The live system refits the same detector settings on all 100, so these numbers belong
to the evaluated version.

**Headline:** 84.3% of unseen single-sensor faults were noticed within 20 cycles (95% interval
83.1% to 85.9%), against 49.2% for fixed per-sensor limits (46.7% to 52.9%). The gain is 35.2
points (31.0 to 38.3).

**Chance alarms count as noticed.** "Noticed" means any answer other than TRUST, whatever the
cause. With no fault injected, the trust layer still left TRUST in 7.6% of the same 20-cycle windows
(32 of 420, 95% interval 1.4% to 16.0%), and the fixed limits in 5.7%. So part of the 84.3%, and
more of the low rows below, is chance.

**The first sensor named can be wrong.** For drift that copies wear, 91 of 420 faults were noticed,
and the first sensor named was the right one in 54 of those 91 (59%, 95% interval 41% to 83%).

These two checks are post hoc: added after the evaluation, with nothing tuned
([results/trust_posthoc.json](results/trust_posthoc.json)).

| Fault | Trust layer, noticed within 20 cycles | Fixed limits, noticed within 20 cycles | Trust layer, median delay in cycles | Trust layer, right sensor named first |
|---|---|---|---|---|
| Sudden offset, +3 SD | 100.0% | 41.2% | 5 | 95% |
| Added noise, 2 SD | 72.9% | 42.9% | 11 | 92% |
| Slow drift, +5 SD over 60 cycles | 51.9% | 14.5% | 19 | 73% |
| Slow drift, -5 SD over 60 cycles | 51.7% | 10.0% | 19 | 79% |
| Drift that copies normal wear | 21.7% | 11.0% | 27 | 59% |
| Wrong scale | 98.3% | 76.9% | 4 | 95% |
| One reading in three missing | 100.0% | 100.0% | 0 | 100% |

One setting of each unseen fault type, and both drift directions;
[results/trust.json](results/trust.json) has every setting.

- **Median delay** is the number of cycles from the first bad reading to the first answer other than
  TRUST (0 means on that reading). It covers every injected fault, including those noticed after 20
  cycles or never, which count as longest. So it can be above 20.
- **Right sensor named first** covers only the faults noticed within 20 cycles: the share where the
  first sensor named, at the first such answer, was the faulty one.

**False alarms on clean data:** 0.64% of cycles (95% interval 0.15% to 1.24%), and at least one on
20% of engines. They cluster at the end of life: 4.5% of cycles with under 20 left. The limits were
set for 0.5% on the tuning engines, and the evaluation engines came out higher. Fixed limits
flagged 0.71% of cycles and 43% of engines.

**After a fault** (all fault types pooled, RMSE in cycles, late in life):

| Answer | Share of cycles | Without trust layer | With trust layer |
|---|---|---|---|
| TRUST (fault not noticed) | 27.7% | 5.68 | 5.68 |
| CAUTION | 66.6% | 5.96 | 4.07 |
| DON'T TRUST | 5.7% | 11.75 | no number |

The repair in CAUTION did not always help. RMSE was higher with it for 4 of the 22 fault settings:

| Fault | Without repair | With repair |
|---|---|---|
| Drift that copies normal wear | 2.69 | 3.13 |
| Wrong scale | 3.62 | 3.86 |
| One reading in three missing | 3.86 | 3.92 |
| Added noise, 2 SD | 3.89 | 3.90 |

With four sensors offset at once it made almost no difference: 11.26 against 11.35 without. No
interval was computed for these differences.

**Range in CAUTION:** it held the true value 96.9% of the time after faults, against a nominal 80%.
This widening is a rule of thumb. Conformal coverage is not guaranteed once data has shifted.

**Unfamiliar engines:**

- FD002 (six operating conditions, 260 engines): 100.0% of cycles refused. A rule that only looks
  at the operating settings refused 90.0%.
- FD003 (an extra failure mode, 100 engines): 44.8% of cycles refused. RMSE on accepted cycles was
  12.35. FD003 also contains FD001's failure mode, so accepting it is not always wrong.

The `tune` block in `results/trust.json` holds the numbers used to set the limits. It is not a
result.

## What the public history shows

- **Engine model: the order cannot be proven.** The repository was first pushed on 2026-12-26 at
  06:01 UTC, with the test results already in it. The commit times say the freeze came first, but
  they are set on the author's own computer. The plan for the random forest, early warning and
  range was also pushed together with its results.
- **Trust layer: plan first.** The plan was pushed at 07:25 UTC, the limits at 07:36, the last
  amendment at 07:47 and the results at 07:49.
- **Drive tests: plan first.** The plan was pushed at 07:44 UTC, the amended plan and frozen models at
  08:06 and the locked test results at 08:17.

These are GitHub's own push times
(`gh api "repos/arushatre/jet-engine-failure-prediction/activity?per_page=100" --paginate`). They show
when things became public. They cannot show that nobody looked at a result earlier.

## Limitations

- The trust layer's intervals rest on 30 engines, and every injected fault started with 19 to
  39 cycles left. Nothing here shows how it does with faults early in an engine's life.
- The trust layer's fault types were not fully unseen: a reviewer ran them on the 20 tuning engines
  before the evaluation. No limit, check or rule changed after that.
- Simulated data, one operating condition, one failure mode. Nothing here says how it would do on
  a real fleet.
- 100 test engines, 25 at risk. One engine moves recall by 4 points.
- Recall is weakest near the alert line: in validation, 62% for engines with 25 to 29 cycles left.
- The model cannot tell healthy engines apart beyond 125 cycles.
- The API refuses a sensor whose every reading is outside wide physical limits (`LIMITS` in
  [api/index.py](api/index.py)), which catches Celsius, Fahrenheit, Kelvin, bar and kPa. A sensor
  with one believable reading, a zero, or one value repeated through the last 8 readings goes to the
  trust check as a broken sensor instead.
- Those limits cannot catch s20 or s21 in kg/s, or gauge instead of absolute pressure. With under 20
  cycles, those, a sensor reading zero, or a unit that changes partway can still get a number with
  only a "short history" CAUTION.
- The trust layer misses many slow faults, and most drifts that look like wear.
- It sometimes leaves TRUST with nothing wrong, mostly near the end of life.
- Test recall (88%) fell just short of the 90% validation target.
- Validation RMSE is slightly optimistic, because the six rounds were judged on the same folds.
- On validation, LightGBM did not beat linear regression on the NASA score (both 7.8 million over
  2,000 cuts). Long-lived engines above the cap dominate that score.
- The model's settings were chosen with all 100 training engines, the 30 evaluation engines
  included, so their errors may look slightly better than on new engines.

## Rebuild

Python 3.11. On a Mac, LightGBM also needs `brew install libomp`.

```
python3.11 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/python run.py --test       # data, validation and test scores
.venv/bin/python -m rul.artifact     # the saved engine model
.venv/bin/python -m rul.trust        # the live detector, from the limits in results/trust.json
```

NASA's server can be slow or drop connections. If the download still fails, put
`train_FD001.txt`, `test_FD001.txt` and `RUL_FD001.txt` from the zip above in `data/raw/`.

To repeat the trust evaluation, move `results/trust.json` aside, then run `trust_eval.py` and
`trust_eval.py --open`. `trust_posthoc.py` reproduces the headline first, then runs the post hoc checks.

## Version

Engine model `fd001-v1` (LightGBM 4.7.0, built at commit `14e969e`). Trust layer `trust-v1`.

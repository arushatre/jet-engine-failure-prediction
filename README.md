# Predicting jet engine failures

**[See the results for all 100 test engines](https://jet-engine-failure-prediction.vercel.app)**

Estimates how many flight cycles a turbofan engine has left, then flags engines close to
failure. Data: NASA C-MAPSS FD001, which is simulated: 100 engines run to failure for
training, and 100 test engines that stop at some point before failure.

## Results on the 100 test engines

The test set was first scored after features, model and alert rule were frozen (commit
`ae87e52`), and nothing was tuned on it. The headline numbers have not changed since.

| Model | RMSE, RUL capped at 125 (headline) | RMSE, raw RUL | NASA score (lower is better) |
|---|---|---|---|
| Mean baseline | 41.94 | 43.07 | 33,629 |
| Linear regression | 18.17 | 19.47 | 623 |
| Random forest (untuned, added later) | 12.05 | 13.39 | 244 |
| **LightGBM** | **11.28** | **12.63** | **217** |

LightGBM's headline RMSE is 73% lower than the mean baseline and 38% lower than linear
regression. With only 100 engines it is uncertain: the 95% bootstrap interval is 9.3 to 13.1.
The lead over the random forest is small, and 100 engines are not quite enough to confirm it.

**Alert (predicted RUL below 30 cycles):** 25 engines truly had fewer than 30 cycles left.
The alert caught 22, missed 3 and raised 1 false alarm (precision 96%, recall 88%). The
missed engines had 28 or 29 cycles left. The 95% interval for recall is 74 to 100%.

**Early warning (low end of the predicted range below 30):** a second, more cautious tier.
It caught all 25 at-risk engines, with 2 false alarms.

| Recall in validation, by true cycles left | 0-14 | 15-19 | 20-24 | 25-29 | All |
|---|---|---|---|---|---|
| Alert | 100% | 99.6% | 89.2% | 62.4% | 91.9% |
| Early warning | 100% | 100% | 99.2% | 90.0% | 98.2% |

The cost is more false alarms: at the validation cut points, precision drops from 94% to 87%.

**Range:** each prediction also has a range meant to hold the true value (capped at 125) 80% of
the time. It did so for 85 of the 100 test engines, and is 30 cycles wide on average.

The random forest, early warning and range were added after the test set had been opened, so
treat their test results as secondary. Their design and acceptance rule were committed before
they were scored. The range then changed twice: a margin was added after validation, and a bug
in its upper end was fixed after a first test run ([PLAN.md](PLAN.md)).

![Predicted against true cycles left](results/test_predictions.png)

## Method

1. **Target:** an engine's last cycle minus its current cycle, capped at 125 because
   healthy engines look alike.
2. **Sensors:** 7 of 21 are dropped. Six are constant, and s6 has only two values, with one
   filling 98% of rows.
3. **Features:** for each of the other 14 sensors, the current reading plus its mean,
   standard deviation and slope over the last 30 cycles, and the engine's cycle count.
   Only past and current cycles of the same engine are used.
4. **Validation:** 5 folds that keep engines whole. Sensors and scaling are chosen inside
   each fold. Each held-out engine is scored at 20 random cut points, because test
   engines also stop before failure. The mix differs: 27% of cuts have 125 or more cycles
   left, against 11% of test engines, so validation and test RMSE are not like for like.
5. **Improvement:** six ideas were listed, with an acceptance rule, before any was run
   ([PLAN.md](PLAN.md)).
   Five were kept; stronger regularisation was rejected ([log](results/experiments.txt)).
6. **Alert cutoff:** 30 catches 91.9% of at-risk cycles in validation (95% interval 90.0 to
   93.5%), above the 90% target, so it was not raised.
7. **Range and early warning:** two more LightGBM models predict the 10th and 90th
   percentiles. The range is widened by a conformal margin of 2.5 cycles learned from
   out-of-fold errors. The early warning uses the 10th percentile without that margin.

| Validation, capped RMSE | Mean of 5 folds | SD between folds |
|---|---|---|
| Mean baseline | 41.89 | 1.31 |
| Linear regression | 19.45 | 1.12 |
| Random forest | 14.30 | 1.46 |
| LightGBM | 13.06 | 0.96 |

![Sensor readings as three engines approach failure](results/sensors.png)

## Limitations

- FD001 is a simulation with one operating condition and one failure mode. These results
  say nothing about real fleets or the harder C-MAPSS subsets.
- The model cannot tell healthy engines apart beyond 125 cycles.
- 100 test engines, 25 of them at risk, is a small sample: one engine moves recall by 4
  points. Test recall (88%) fell just short of the 90% validation target.
- Validation RMSE is slightly optimistic, because the six rounds were judged on the same folds.
- On validation, LightGBM did not beat linear regression on the NASA score (both 7.8 million
  over 2,000 cuts). Long-lived engines above the cap dominate that score.
- Expect an RMSE nearer 13 than 11 on new engines, as in validation. The test draw was kind.
- The range is less reliable than its average suggests: validation coverage ran from 72% to 87%
  across folds.

## Run it

Needs Python 3.11. On a Mac, LightGBM also needs `brew install libomp`.

```
python3.11 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/python run.py --test         # downloads the data; validation, test scores and plots
.venv/bin/python experiments.py        # reproduces the six improvement rounds
.venv/bin/python -m pytest -q tests
```

NASA's server can be slow or drop connections. If the download still fails, put
`train_FD001.txt`, `test_FD001.txt` and `RUL_FD001.txt` from
https://data.nasa.gov/docs/legacy/CMAPSSData.zip in `data/raw/`.

`run.py` without `--test` runs validation only. `rul/` holds the data, features, models,
metrics and plots. `site/` is the web page; `run.py --test` writes its data.

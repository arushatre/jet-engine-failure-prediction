# Plan

**Goal:** predict remaining cycles for FD001 engines and flag those close to failure.
**Decision served:** which engines to pull for maintenance. A missed failure costs more
than a false alarm. **Headline metric (fixed before the test set is opened):** RMSE in
cycles against true RUL capped at 125. Also reported: raw RMSE, NASA score, alerts.

**Fixed before round 1.** This is the starting setup, kept as written. The final setup is at the
end.
- Target: last cycle minus current cycle, capped at 125 for training. Predictions are
  clipped to 0-125 for every model.
- Folds: 5, by whole engine, seed 42. Sensor choice and scaling happen inside each fold.
- Simulated inspections: 20 random cut points per held-out engine, uniform from cycle 30
  to one cycle before failure. The same cuts score every model.
- Features: 14 varying sensors, each with its 15-cycle trailing mean and std.
- A round is kept only if capped RMSE improves by more than 1 standard error of the paired
  fold differences, in at least 4 of 5 folds, and error near failure does not get clearly
  worse. Stop after 2 rejections in a row or 6 rounds.
- Alert: at risk means true RUL below 30. Alert when predicted RUL is below 30. If that
  catches under 90% of at-risk out-of-fold cycles, use the lowest cutoff that does, up
  to 45. Every engine contributes exactly 30 at-risk cycles.

| Phase | Pass if |
|---|---|
| A: data and features | 20,631 / 13,096 / 100 rows; tests prove no future or cross-engine leakage |
| B: models and alert | three models scored on identical folds and cuts; ordering stated honestly |
| C: improvement | rule above followed; every round logged, including rejections |
| D: final | config committed, then one test run; an independent rerun from a clean clone reproduces it |

**Final setup, after the six rounds** (`FINAL` in `rul/models.py`; rounds in
`results/experiments.txt`)
- Unchanged: target, cap, folds, cuts, the 14 sensors and the alert cutoff of 30.
- Features, 57 in all: each sensor's current reading plus its 30-cycle trailing mean, std and
  slope, and the engine's cycle count. All three models get the same features.
- LightGBM: 900 trees, learning rate 0.01, extremely randomised trees, other settings default.
- Five ideas kept: 30-cycle window, cycle count, slope, slower boosting, randomised trees.
  Stronger regularisation was rejected because error near failure rose.

**Upgrade, written before any of it was run.** The test set was already open, so these are
secondary results. The headline model, its features, folds and cutoff do not change.
- Baseline: a random forest (300 trees, at least 20 rows per leaf, a third of the features per
  split) on the same features. It is not tuned, and it is reported whatever it scores.
- Uncertainty: 95% bootstrap intervals over test engines, and validation recall by true RUL band.
- Range: two more LightGBM models with the final settings predict the 10th and 90th
  percentiles. Coverage of the capped RUL is reported against the nominal 80%.
- Early warning: alert when the 10th percentile or the point estimate is below 30. It is kept
  as a second tier only if, in validation, recall over at-risk cycles is at least 95% and
  precision at the random cuts is at least 75%. It is scored on the test set only if kept.

**Amendment after validation, before the test set was scored again.** The early warning passed
(recall 98.2%, precision 86.7%) and is kept unchanged. The raw range covered only 62%, so both
ends are widened by one conformal margin, taken from the out-of-fold random cuts. In validation
each fold uses a margin from the other four folds.

**Bug fix after the first test run of the range.** Fitted on all 100 engines, the 90th
percentile model stopped after one tree and always predicted 125, because its starting value was
already the cap. The test range came out 65 cycles wide against 29 in validation, which exposed
it. The cause was confirmed on training data, and that model now starts from zero. The test
range is therefore a second look; the headline and the early warning do not use this model.

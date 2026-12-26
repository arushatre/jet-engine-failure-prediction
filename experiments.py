"""Phase C: test one idea per round on training engines, keeping only real gains.

A round is kept if LightGBM's capped RMSE at the random cuts improves by more than one
standard error of the paired fold differences, in at least 4 of 5 folds, without the
error near failure (true RUL < 30) rising by more than one standard error.
"""
from dataclasses import replace

import numpy as np

from rul.data import fetch, load_train
from rul.metrics import AT_RISK, RUL_CAP, rmse
from rul.models import FOLDS, Config, engine_folds, out_of_fold, random_cuts

ROUNDS = [
    ("30-cycle window", {"window": 30}),
    ("add cycle count", {"cycle": True}),
    ("add trailing slope", {"slope": True}),
    ("stronger regularisation", {"lightgbm": {
        "num_leaves": 15, "min_child_samples": 100, "colsample_bytree": 0.5}}),
    ("slower, longer boosting", {"lightgbm": {"n_estimators": 900, "learning_rate": 0.01}}),
    ("extremely randomised trees", {"lightgbm": {"extra_trees": True}}),
]


def fold_errors(df, folds, cuts, config):
    predicted = out_of_fold("lightgbm", df, folds, config)
    true = df["RUL"].clip(upper=RUL_CAP)
    at_cuts, near_failure = df.index.isin(cuts), df["RUL"] < AT_RISK
    return np.array([[rmse(true[rows & (folds == k)], predicted[rows & (folds == k)])
                      for k in range(FOLDS)] for rows in (at_cuts, near_failure)])


def main():
    fetch()
    df = load_train()
    folds, cuts = engine_folds(df), random_cuts(df)
    best, failures = Config(), 0
    best_errors = fold_errors(df, folds, cuts, best)
    print(f"start: capped RMSE {best_errors[0].mean():.2f}, near failure {best_errors[1].mean():.2f}")
    for number, (idea, change) in enumerate(ROUNDS, 1):
        if "lightgbm" in change:
            change = {"lightgbm": best.lightgbm | change["lightgbm"]}
        candidate = replace(best, **change)
        errors = fold_errors(df, folds, cuts, candidate)
        difference = errors - best_errors
        mean, se = difference.mean(axis=1), difference.std(axis=1, ddof=1) / FOLDS**0.5
        wins = int((difference[0] < 0).sum())
        keep = mean[0] < -se[0] and wins >= 4 and mean[1] <= se[1]
        print(f"round {number}: {idea}: change {mean[0]:+.2f} (SE {se[0]:.2f}), "
              f"{wins}/5 folds better, near failure {mean[1]:+.2f} (SE {se[1]:.2f}) "
              f"-> {'KEEP' if keep else 'reject'}")
        if keep:
            best, best_errors, failures = candidate, errors, 0
        else:
            failures += 1
        if failures == 2:
            break
    print(f"best: capped RMSE {best_errors[0].mean():.2f}, {best}")


if __name__ == "__main__":
    main()

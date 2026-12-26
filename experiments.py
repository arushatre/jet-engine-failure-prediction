"""Phase C: test one idea per round on training engines, keeping only real gains.

A round is kept if LightGBM's capped RMSE at the random cuts improves by more than one
standard error of the paired fold differences, in at least 4 of 5 folds, without the
error near failure (true RUL < 30) rising by more than one standard error.
"""
from dataclasses import replace
from pathlib import Path

import numpy as np

from rul.data import fetch, load_train
from rul.metrics import AT_RISK
from rul.models import (
    FOLDS,
    Config,
    capped_rmse_by_fold,
    engine_folds,
    out_of_fold,
    random_cuts,
)

RESULTS = Path(__file__).parent / "results"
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
    return np.array([capped_rmse_by_fold(df["RUL"], predicted, folds, rows)
                     for rows in (df.index.isin(cuts), df["RUL"] < AT_RISK)])


def main():
    fetch()
    df = load_train()
    folds, cuts = engine_folds(df), random_cuts(df)
    best, failures = Config(), 0
    best_errors = fold_errors(df, folds, cuts, best)
    lines = [(f"start: capped RMSE {best_errors[0].mean():.2f}, "
              f"near failure {best_errors[1].mean():.2f}")]
    print(lines[-1])
    for number, (idea, change) in enumerate(ROUNDS, 1):
        if "lightgbm" in change:
            change = {"lightgbm": best.lightgbm | change["lightgbm"]}
        candidate = replace(best, **change)
        errors = fold_errors(df, folds, cuts, candidate)
        difference = errors - best_errors
        mean, se = difference.mean(axis=1), difference.std(axis=1, ddof=1) / FOLDS**0.5
        wins = int((difference[0] < 0).sum())
        keep = mean[0] < -se[0] and wins >= 4 and mean[1] <= se[1]
        lines.append(f"round {number}: {idea}: change {mean[0]:+.2f} (SE {se[0]:.2f}), "
                     f"{wins}/5 folds better, near failure {mean[1]:+.2f} (SE {se[1]:.2f}) "
                     f"-> {'KEEP' if keep else 'reject'}")
        print(lines[-1])
        if keep:
            best, best_errors, failures = candidate, errors, 0
        else:
            failures += 1
        if failures == 2:
            break
    lines.append(f"best: capped RMSE {best_errors[0].mean():.2f}, {best}")
    print(lines[-1])
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / "experiments.txt").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()

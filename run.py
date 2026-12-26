"""Reproduce every number. `--test` also scores the locked test set with the frozen setup."""
import argparse
import json
from pathlib import Path

import numpy as np

from rul.data import fetch, load_test, load_train
from rul.metrics import (
    AT_RISK,
    RUL_CAP,
    alert_report,
    choose_cutoff,
    recall_interval,
    regression_report,
    rmse,
)
from rul.models import (
    FINAL,
    capped_rmse_by_fold,
    engine_folds,
    fit_predict,
    out_of_fold,
    random_cuts,
)
from rul.plots import plot_predictions, plot_sensors

MODELS = ["mean", "linear", "lightgbm"]
ALERT_MODEL = "lightgbm"
RESULTS = Path(__file__).parent / "results"


def validate(train):
    folds, cuts = engine_folds(train), random_cuts(train)
    true, capped = train["RUL"], train["RUL"].clip(upper=RUL_CAP)
    at_cuts, at_risk = train.index.isin(cuts), true < AT_RISK
    predictions = {name: out_of_fold(name, train, folds, FINAL) for name in MODELS}
    report = {"models": {}}
    for name, predicted in predictions.items():
        by_fold = capped_rmse_by_fold(true, predicted, folds, at_cuts)
        report["models"][name] = {
            "rmse_capped_by_fold": by_fold,
            "rmse_capped_fold_mean": float(np.mean(by_fold)),
            "rmse_capped_fold_sd": float(np.std(by_fold, ddof=1)),
            "random_cuts": regression_report(true[at_cuts], predicted[at_cuts]),
            "rmse_capped_every_cycle": rmse(capped, predicted),
            "rmse_near_failure": rmse(true[at_risk], predicted[at_risk])}
    predicted = predictions[ALERT_MODEL]
    chosen = choose_cutoff(true, predicted)
    report["alerts"] = [
        {"cutoff": cutoff,
         "recall_every_at_risk_cycle": float((predicted[at_risk] < cutoff).mean()),
         "recall_95_interval": recall_interval(train["unit"], true, predicted, cutoff),
         "random_cuts": alert_report(true[at_cuts], predicted[at_cuts], cutoff)}
        for cutoff in sorted({AT_RISK, chosen})]
    report["chosen_cutoff"] = chosen
    return report


def score_test(train, cutoff):
    test, true = load_test()
    last_rows = test.groupby("unit")["cycle"].idxmax()
    predictions = {name: fit_predict(name, train, test, FINAL).loc[last_rows].set_axis(true.index)
                   for name in MODELS}
    final = predictions[ALERT_MODEL]
    plot_predictions(true, final, cutoff, RESULTS / "test_predictions.png")
    return {"models": {name: regression_report(true, predicted)
                       for name, predicted in predictions.items()},
            "at_risk_engines": int((true < AT_RISK).sum()),
            "alerts": [alert_report(true, final, c) for c in sorted({AT_RISK, cutoff})]}


def save(name, report):
    text = json.dumps(report, indent=2)
    (RESULTS / name).write_text(text + "\n")
    print(f"{name}\n{text}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--test", action="store_true", help="score the locked test set")
    args = parser.parse_args()
    fetch()
    train = load_train()
    RESULTS.mkdir(exist_ok=True)
    plot_sensors(train, RESULTS / "sensors.png")
    validation = validate(train)
    save("validation.json", validation)
    if args.test:
        save("test.json", score_test(train, validation["chosen_cutoff"]))


if __name__ == "__main__":
    main()

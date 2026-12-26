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
    engine_intervals,
    range_margin,
    range_report,
    recall_by_rul,
    recall_interval,
    regression_report,
    rmse,
    widen,
)
from rul.models import (
    FINAL,
    FOLDS,
    QUANTILES,
    capped_rmse_by_fold,
    engine_folds,
    fit_predict,
    out_of_fold,
    random_cuts,
)
from rul.plots import plot_predictions, plot_sensors

MODELS = ["mean", "linear", "random_forest", "lightgbm"]
ALERT_MODEL = "lightgbm"
RESULTS = Path(__file__).parent / "results"
SITE = Path(__file__).parent / "site"


def early_warning(predictions):
    """The earlier of the point estimate and the low end of the range, so no alert is lost."""
    return predictions["lightgbm_low"].clip(upper=predictions[ALERT_MODEL])


def validate(train):
    folds, cuts = engine_folds(train), random_cuts(train)
    true, capped = train["RUL"], train["RUL"].clip(upper=RUL_CAP)
    at_cuts, at_risk = train.index.isin(cuts), true < AT_RISK
    predictions = {name: out_of_fold(name, train, folds, FINAL)
                   for name in [*MODELS, *QUANTILES]}
    report = {"models": {}}
    for name in MODELS:
        predicted = predictions[name]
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
    report["recall_by_rul"] = recall_by_rul(true, predicted, chosen)
    low, high, warning = (predictions["lightgbm_low"], predictions["lightgbm_high"],
                          early_warning(predictions))
    by_fold = []
    for k in range(FOLDS):  # the margin for each fold comes from the other folds
        fit, held_out = at_cuts & (folds != k), at_cuts & (folds == k)
        margin = range_margin(true[fit], low[fit], high[fit])
        by_fold.append(range_report(true[held_out], *widen(low[held_out], high[held_out], margin)))
    report["range"] = {
        "before_margin": range_report(true[at_cuts], low[at_cuts], high[at_cuts]),
        "coverage_by_fold": [fold["coverage"] for fold in by_fold],
        "coverage": float(np.mean([fold["coverage"] for fold in by_fold])),
        "mean_width": float(np.mean([fold["mean_width"] for fold in by_fold])),
        "margin": range_margin(true[at_cuts], low[at_cuts], high[at_cuts])}
    report["early_warning"] = {
        "recall_every_at_risk_cycle": float((warning[at_risk] < chosen).mean()),
        "recall_by_rul": recall_by_rul(true, warning, chosen),
        "random_cuts": alert_report(true[at_cuts], warning[at_cuts], chosen)}
    return report


def score_test(train, cutoff, margin):
    test, true = load_test()
    last_rows = test.groupby("unit")["cycle"].idxmax()
    predictions = {name: fit_predict(name, train, test, FINAL).loc[last_rows].set_axis(true.index)
                   for name in [*MODELS, *QUANTILES]}
    final = predictions[ALERT_MODEL]
    plot_predictions(true, final, cutoff, RESULTS / "test_predictions.png")
    warning = early_warning(predictions)
    low, high = widen(predictions["lightgbm_low"], predictions["lightgbm_high"], margin)
    save_engines({"true": true, "predicted": final, "warning": warning, "low": low, "high": high})
    return {"models": {name: regression_report(true, predictions[name]) for name in MODELS},
            "at_risk_engines": int((true < AT_RISK).sum()),
            "alerts": [alert_report(true, final, c) for c in sorted({AT_RISK, cutoff})],
            "intervals_95": engine_intervals(true, final, cutoff),
            "range": range_report(true, low, high),
            "early_warning": alert_report(true, warning, cutoff)}


def save_engines(columns):
    """One row per test engine, for the web page."""
    rows = [{"unit": int(unit)} | {name: round(float(values[unit]), 2)
                                   for name, values in columns.items()}
            for unit in columns["true"].index]
    (SITE / "engines.json").write_text(json.dumps(rows, separators=(",", ":")) + "\n")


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
        save("test.json", score_test(train, validation["chosen_cutoff"],
                                     validation["range"]["margin"]))


if __name__ == "__main__":
    main()

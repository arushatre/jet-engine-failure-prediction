"""Fit the drive models and choose one on the validation date: `python -m drives.model 182`.

The plan is section B of docs/PREREGISTRATION.md. The 182-day choice is made first, because the
90-day validation shows outcomes that fall inside the 182-day test window.
"""
import json
import sys
from datetime import date, timedelta
from pathlib import Path

import lightgbm
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler

from drives.dataset import (
    FEATURES,
    failing,
    features,
    labels,
    outcomes,
    rows,
    training_days,
)

OUT = Path(__file__).parents[1] / "results" / "drives.json"
FIRST_DATA = date(2025, 1, 1)
DATES = {90: (date(2025, 12, 30), date(2026, 3, 31)), 182: (date(2025, 3, 30), date(2025, 9, 29))}
K = 100
SEED = 42
WARNINGS = [f"smart_{n}_raw" for n in (5, 187, 188, 197, 198)]
LIGHTGBM = {"n_estimators": 300, "learning_rate": 0.03, "min_child_samples": 200, "subsample": 0.8,
            "subsample_freq": 1, "colsample_bytree": 0.5, "reg_lambda": 10, "random_state": SEED,
            "n_jobs": 4, "deterministic": True, "force_row_wise": True, "verbosity": -1}


class Fleet:
    """Everyone gets the training failure rate."""
    def fit(self, x, y):
        self.rate = y.mean()
        return self

    def score(self, x):
        return np.zeros(len(x))

    def probability(self, x):
        return np.full(len(x), self.rate)


class Age(Fleet):
    def fit(self, x, y):
        self.model = make_pipeline(StandardScaler(), LogisticRegression()).fit(self.pick(x), y)
        return self

    def pick(self, x):
        return x[["smart_9_raw"]].fillna(x["smart_9_raw"].median())

    def score(self, x):
        return x["smart_9_raw"].fillna(0).to_numpy()

    def probability(self, x):
        return self.model.predict_proba(self.pick(x))[:, 1]


class Rule(Fleet):
    """How many warning counters are above zero, ties broken by 197, then 5, then age."""
    def count(self, x):
        return (x[WARNINGS] > 0).sum(axis=1)

    def fit(self, x, y):
        self.rates = y.groupby(self.count(x)).mean().reindex(range(len(WARNINGS) + 1)).ffill()
        return self

    def score(self, x):
        ties = [x[c].fillna(0).to_numpy() for c in ("smart_9_raw", "smart_5_raw", "smart_197_raw")]
        order = np.lexsort([*ties, self.count(x)])
        return np.argsort(order).astype(float)

    def probability(self, x):
        return self.count(x).map(self.rates).to_numpy()


def squash(x):
    """Counters span many powers of ten, so compare them on a log scale."""
    x = np.nan_to_num(np.asarray(x, float))
    return np.sign(x) * np.log1p(np.abs(x))


class Learned(Fleet):
    def __init__(self, model):
        self.model = model

    def fit(self, x, y):
        self.model.fit(x, y)
        return self

    def probability(self, x):
        return self.model.predict_proba(x)[:, 1]

    score = probability


def candidates():
    """Simplest first."""
    def trees(**settings):
        return Learned(lightgbm.LGBMClassifier(**LIGHTGBM | settings))

    return {"fleet rate": Fleet(), "age": Age(), "warning rule": Rule(),
            "logistic regression": Learned(make_pipeline(
                FunctionTransformer(squash), StandardScaler(),
                LogisticRegression(C=0.1, max_iter=2000))),
            "lightgbm 7 leaves": trees(num_leaves=7),
            "lightgbm 15 leaves": trees(num_leaves=15),
            "lightgbm 7 leaves, longer": trees(num_leaves=7, n_estimators=600),
            "lightgbm 15 leaves, bigger groups": trees(num_leaves=15, min_child_samples=1000)}


def post_hoc():
    """Added after validation (see the amendment to section B): compared, never chosen."""
    change = FunctionTransformer(lambda x: squash(x[["smart_187_raw_change_30"]]))
    return {"30-day change in SMART 187": Learned(make_pipeline(change, LogisticRegression()))}


def ratio(a, b):
    return a / b if b else None


def metrics(y, score, probability):
    """`y` is 1 failed, 0 survived, missing if the drive left without a failure (censored).

    Every drive is ranked. A censored one in the top K stays there and is no hit. PR-AUC and Brier
    leave censored drives out. A ratio with nothing to divide by is None.
    """
    known, failed = ~np.isnan(y), y == 1
    if np.ptp(score):
        top = np.argsort(-score, kind="stable")[:K]
        hits, censored = float(failed[top].sum()), float((~known[top]).sum())
    else:  # one score for everyone makes the top K a random pick, so give its expected counts
        hits, censored = float(K * failed.mean()), float(K * (~known).mean())
    any_failed = failed.any()
    return {"pr_auc": float(average_precision_score(y[known], score[known])) if any_failed else None,
            "hits_at_k": hits, "censored_at_k": censored, "precision_at_k": hits / K,
            "precision_at_k_without_censored": ratio(hits, K - censored),
            "lift_at_k": ratio(hits / K, float(failed.mean())),
            "recall_at_k": ratio(hits, float(failed.sum())),
            "brier": float(np.mean((probability[known] - y[known]) ** 2)) if known.any() else None,
            "pr_auc_censored_as_0": (float(average_precision_score(failed, score))
                                     if any_failed else None),
            "brier_censored_as_0": float(np.mean((probability - failed) ** 2)),
            "mean_probability": float(probability.mean())}


def bootstrap(y, scores, probabilities, draws=300):
    """Metrics of every model on the same resampled drives. Each drive is one row on one date."""
    rng = np.random.default_rng(SEED)
    picks = [rng.integers(0, len(y), len(y)) for _ in range(draws)]
    return {name: pd.DataFrame([metrics(y[p], scores[name][p], probabilities[name][p])
                                for p in picks], dtype=float) for name in scores}


def choose(auc, samples):
    """The simplest model within one standard error of the best; `auc` lists the simplest first."""
    best = max(auc, key=auc.get)
    for name in auc:
        if auc[best] - auc[name] <= (samples[best] - samples[name]).std():
            return name


def fit(window, models):
    """Fit on the training dates in DATES, reading no outcome after their last window closes.

    Returns the models, what they were fitted on, and the drives seen in training.
    """
    last = DATES[window][0]
    train = rows(training_days(last, FIRST_DATA), window, outcomes(last + timedelta(window)))
    known = train["label"].notna()
    x, y = train.loc[known, FEATURES], train.loc[known, "label"]
    fitted = {name: model.fit(x, y) for name, model in models.items()}
    info = {"last_training_date": str(last), "training_rows": int(known.sum()),
            "training_failures": int(y.sum()), "training_censored": int((~known).sum())}
    return fitted, info, train.index.unique()


def evaluate(window, day, fitted, draws=300):
    """Forecast from `day` and score it. Returns the report, the bootstrap and the raw forecast."""
    x = features(day)
    known = outcomes(day + timedelta(window))
    y = labels(x.index, day, window, known).to_numpy()
    silent = known[0].drop(x.index)["failed"]  # drives that did not report on the date
    scores = {name: model.score(x) for name, model in fitted.items()}
    probabilities = {name: model.probability(x) for name, model in fitted.items()}
    samples = bootstrap(y, scores, probabilities, draws)
    report = {}
    for name in fitted:
        limits = samples[name].quantile([0.025, 0.975])
        report[name] = metrics(y, scores[name], probabilities[name]) | {
            f"{metric}_95": limits[metric].tolist()
            for metric in ("pr_auc", "precision_at_k", "recall_at_k", "lift_at_k", "brier")}
    counts = {"drives": len(y), "failures": int((y == 1).sum()), "censored": int(np.isnan(y).sum()),
              "failed_on_the_date": len(failing(day)),
              "failures_of_drives_silent_on_the_date": int((silent > pd.Timestamp(day)).sum())}
    forecast = pd.DataFrame({"label": y} | {name: scores[name] for name in fitted}, index=x.index)
    return {**counts, "models": report}, samples, forecast


def validate(window):
    day = DATES[window][1]
    models = candidates()
    fitted, training, _ = fit(window, models | post_hoc())
    report, samples, _ = evaluate(window, day, fitted)
    chosen = choose({name: report["models"][name]["pr_auc"] for name in models},
                    {name: samples[name]["pr_auc"] for name in models})
    return {**training, "validation_date": str(day), "k": K, "chosen": chosen, **report}


if __name__ == "__main__":
    window_days = int(sys.argv[1])
    saved = json.loads(OUT.read_text()) if OUT.exists() else {}
    if window_days == 90 and "182" not in saved:
        raise SystemExit("choose and commit the 182-day model first")
    if str(window_days) in saved:
        raise SystemExit(f"the {window_days}-day choice is already saved in {OUT}")
    saved[str(window_days)] = {"validation": validate(window_days)}
    OUT.write_text(json.dumps(saved, indent=2) + "\n")
    print(json.dumps(saved[str(window_days)], indent=1))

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

from drives.dataset import FEATURES, features, labels, outcomes, rows, training_days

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


def bootstrap(y, scores, draws=300):
    """PR-AUC of every model on the same resampled drives. Each drive is one row on one date."""
    rng = np.random.default_rng(SEED)
    picks = [rng.integers(0, len(y), len(y)) for _ in range(draws)]
    return pd.DataFrame({name: [average_precision_score(y[p], s[p]) for p in picks]
                         for name, s in scores.items()})


def choose(auc, samples):
    """The simplest model within one standard error of the best; `auc` lists the simplest first."""
    best = max(auc, key=auc.get)
    for name in auc:
        if auc[best] - auc[name] <= (samples[best] - samples[name]).std():
            return name


def metrics(y, score, probability):
    top = np.argsort(-score, kind="stable")[:K]
    # With one score for everyone the top K is a random pick, so give its expected hits.
    hits = float(y[top].sum() if np.ptp(score) else K * y.mean())
    return {"pr_auc": float(average_precision_score(y, score)), "hits_at_k": hits,
            "precision_at_k": hits / K, "lift_at_k": hits / K / float(y.mean()),
            "recall_at_k": hits / float(y.sum()),
            "brier": float(np.mean((probability - y) ** 2)),
            "mean_probability": float(probability.mean())}


def validate(window):
    last, day = DATES[window]
    train = rows(training_days(last, FIRST_DATA), window, outcomes(last + timedelta(window)))
    held = features(day)
    held_labels = labels(held.index, day, window, outcomes(day + timedelta(window)))
    known = train["label"].notna()
    x, y = train.loc[known, FEATURES], train.loc[known, "label"]
    use = held_labels.notna().to_numpy()
    truth, held = held_labels[use].to_numpy(), held[use]
    fitted = {name: model.fit(x, y) for name, model in candidates().items()}
    scores = {name: model.score(held) for name, model in fitted.items()}
    report = {name: metrics(truth, scores[name], fitted[name].probability(held)) for name in fitted}
    samples = bootstrap(truth, scores)
    for name, scored in report.items():
        scored["pr_auc_95"] = np.quantile(samples[name], [0.025, 0.975]).tolist()
    auc = {name: r["pr_auc"] for name, r in report.items()}
    return {"last_training_date": str(last), "validation_date": str(day), "k": K,
            "training_rows": int(known.sum()), "training_failures": int(y.sum()),
            "training_censored": int((~known).sum()), "drives": int(use.sum()),
            "failures": int(truth.sum()), "censored": int((~use).sum()),
            "chosen": choose(auc, samples), "models": report}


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

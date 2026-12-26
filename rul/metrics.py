"""Regression and alert metrics."""
import numpy as np

RUL_CAP = 125
AT_RISK = 30
MAX_CUTOFF = 45
TARGET_RECALL = 0.90
RANGE_COVERAGE = 0.80


def rmse(true, predicted):
    return float(np.sqrt(np.mean((np.asarray(predicted) - np.asarray(true)) ** 2)))


def nasa_score(true, predicted):
    """Asymmetric C-MAPSS score: predicting too much remaining life costs more."""
    error = np.asarray(predicted) - np.asarray(true)
    return float(np.sum(np.where(error < 0, np.exp(-error / 13), np.exp(error / 10)) - 1))


def regression_report(true, predicted):
    return {"rmse_capped": rmse(true.clip(upper=RUL_CAP), predicted),
            "rmse_raw": rmse(true, predicted),
            "nasa_score": nasa_score(true, predicted)}


def alert_report(true, predicted, cutoff):
    at_risk, alert = true < AT_RISK, predicted < cutoff
    caught, missed = int((at_risk & alert).sum()), int((at_risk & ~alert).sum())
    false_alarms = int((~at_risk & alert).sum())
    return {"cutoff": cutoff, "caught": caught, "missed": missed,
            "false_alarms": false_alarms,
            "precision": caught / (caught + false_alarms) if caught + false_alarms else None,
            "recall": caught / (caught + missed) if caught + missed else None,
            "lowest_rul_missed": int(true[at_risk & ~alert].min()) if missed else None}


def choose_cutoff(true, predicted):
    """Lowest cutoff from 30 to 45 that catches 90% of at-risk rows, else 45."""
    at_risk = predicted[true < AT_RISK]
    for cutoff in range(AT_RISK, MAX_CUTOFF):
        if (at_risk < cutoff).mean() >= TARGET_RECALL:
            return cutoff
    return MAX_CUTOFF


def recall_interval(units, true, predicted, cutoff, seed=0):
    """95% bootstrap interval for recall, resampling engines and weighting them equally."""
    at_risk = true < AT_RISK
    per_engine = (predicted[at_risk] < cutoff).groupby(units[at_risk]).mean().to_numpy()
    samples = np.random.default_rng(seed).choice(per_engine, (10_000, len(per_engine)))
    return [float(q) for q in np.quantile(samples.mean(axis=1), [0.025, 0.975])]


def recall_by_rul(true, predicted, cutoff, width=5):
    """Recall within each band of true RUL, to show where the alert is weak."""
    return {f"{low}-{low + width - 1}":
            float((predicted[(true >= low) & (true < low + width)] < cutoff).mean())
            for low in range(0, AT_RISK, width)}


def range_margin(true, low, high):
    """Conformal margin: how far to widen both ends so that 80% of these rows are covered."""
    capped = true.clip(upper=RUL_CAP)
    return float(np.quantile(np.maximum(low - capped, capped - high), RANGE_COVERAGE))


def widen(low, high, margin):
    return (low - margin).clip(0, RUL_CAP), (high + margin).clip(0, RUL_CAP)


def range_report(true, low, high):
    """How often the predicted range holds the capped RUL, and how wide it is."""
    capped = true.clip(upper=RUL_CAP)
    return {"coverage": float(((low <= capped) & (capped <= high)).mean()),
            "mean_width": float((high - low).mean())}


def engine_intervals(true, predicted, cutoff, seed=0):
    """95% bootstrap intervals over engines, one row per engine. The model is not refitted."""
    rows = np.random.default_rng(seed).integers(0, len(true), (10_000, len(true)))
    squared = ((predicted - true.clip(upper=RUL_CAP)) ** 2).to_numpy()
    at_risk = (true < AT_RISK).to_numpy()
    caught = at_risk & (predicted < cutoff).to_numpy()
    n_at_risk = at_risk[rows].sum(axis=1)
    usable = n_at_risk > 0
    samples = {"rmse_capped": np.sqrt(squared[rows].mean(axis=1)),
               "recall": caught[rows].sum(axis=1)[usable] / n_at_risk[usable]}
    return {name: [float(q) for q in np.quantile(values, [0.025, 0.975])]
            for name, values in samples.items()}

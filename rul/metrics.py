"""Regression and alert metrics."""
import numpy as np

RUL_CAP = 125
AT_RISK = 30
MAX_CUTOFF = 45
TARGET_RECALL = 0.90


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

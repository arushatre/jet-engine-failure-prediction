"""Score the frozen drive models on the locked test dates, once: `python -m drives.locked_test --open`.

`--rehearse` runs the same code on the validation dates and saves nothing.
"""
import json
import subprocess
import sys
from datetime import date, timedelta

import numpy as np
import pandas as pd

from drives.dataset import outcomes
from drives.model import DATES, OUT, SEED, K, candidates, evaluate, fit, post_hoc

TEST = {182: date(2026, 3, 31), 90: date(2026, 6, 30)}
RESULT = OUT.with_name("drives_test.json")
BASELINES = ["fleet rate", "age", "warning rule", "logistic regression"]
TAG = "drives-freeze"
EDGES = [0, 0.002, 0.005, 0.01, 0.02, 0.05, 0.1, 0.25, 0.5, 1]


def reliability(label, probability, draws=2000):
    """Forecast against observed failure rate, by size of forecast. Censored drives are left out."""
    rng = np.random.default_rng(SEED)
    table = pd.DataFrame({"label": label, "p": probability}).dropna()
    groups = table.groupby(pd.cut(table["p"], EDGES, include_lowest=True, labels=False))
    return [{"from": EDGES[int(i)], "to": EDGES[int(i) + 1], "drives": len(g),
             "failures": int(g["label"].sum()), "mean_probability": float(g["p"].mean()),
             "observed": float(g["label"].mean()),
             # Resampling drives that are 0 or 1 is a binomial draw.
             "observed_95": np.quantile(rng.binomial(len(g), g["label"].mean(), draws) / len(g),
                                        [0.025, 0.975]).tolist()} for i, g in groups]


def compare(samples, chosen):
    """95% interval of chosen minus baseline, both measured on the same resampled drives."""
    return {name: {metric: (samples[chosen][metric] - other[metric]).quantile([0.025, 0.975]).tolist()
                   for metric in ("precision_at_k", "pr_auc", "brier")}
            for name, other in samples.items() if name != chosen}


def top_list(forecast, chosen, failed):
    top = forecast.sort_values(chosen, ascending=False, kind="stable").head(K)
    outcome = top["label"].map({1.0: "failed", 0.0: "survived"}).fillna("left without a failure")
    return [{"rank": rank, "serial_number": serial, "probability": float(top.at[serial, chosen]),
             "outcome": outcome[serial],
             "failed_on": str(failed[serial].date()) if outcome[serial] == "failed" else None}
            for rank, serial in enumerate(top.index, 1)]


def score(window, day):
    chosen = json.loads(OUT.read_text())[str(window)]["validation"]["chosen"]
    models = {name: candidates()[name] for name in dict.fromkeys([*BASELINES, chosen])}
    fitted, training, seen = fit(window, models | post_hoc())
    report, samples, forecast = evaluate(window, day, fitted, draws=2000)
    new = forecast[~forecast.index.isin(seen)]
    failed = outcomes(day + timedelta(window))[0]["failed"]
    return {**training, "forecast_date": str(day), "window_closes": str(day + timedelta(window)),
            "k": K, "chosen": chosen, **report,
            "chosen_minus_baseline_95": compare(samples, chosen),
            "never_in_training": {"drives": len(new), "failures": int((new["label"] == 1).sum())},
            "reliability": reliability(forecast["label"], forecast[chosen]),
            "top_k": top_list(forecast, chosen, failed)}


def git(*args):
    return subprocess.run(["git", *args], capture_output=True, text=True, check=True).stdout.strip()


def frozen_commit():
    """The commit being tested. Refuses unless it is tagged, public and the working tree."""
    if git("status", "--porcelain"):
        raise SystemExit("commit everything before opening the test")
    commit = git("rev-parse", "HEAD")
    if not git("branch", "-r", "--contains", commit):
        raise SystemExit("push the frozen commit before opening the test")
    if TAG not in git("tag", "--points-at", commit).split():
        raise SystemExit(f"tag the frozen commit {TAG} before opening the test")
    return commit


if __name__ == "__main__":
    if "--rehearse" in sys.argv:
        result = {str(w): score(w, validation) for w, (_, validation) in DATES.items()}
    elif sys.argv[1:] != ["--open"]:
        raise SystemExit(__doc__)
    else:
        if RESULT.exists():
            raise SystemExit(f"the locked test was already opened, see {RESULT}")
        result = {"commit": frozen_commit()}
        result |= {str(w): score(w, day) for w, day in TEST.items()}
        RESULT.write_text(json.dumps(result, indent=1) + "\n")
    print(json.dumps(result, indent=1))

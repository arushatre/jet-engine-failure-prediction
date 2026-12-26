"""The challenger search of docs/CHALLENGER_PLAN.md: `python -m drives.search` makes every planned run.

Each run is its own process with a time limit. A run that was started is used up, whatever happened to it.
"""
import json
import subprocess
import sys
import time
from datetime import timedelta
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

from drives import ledger
from drives.dataset import (
    COUNTERS,
    FEATURES,
    features,
    labels,
    outcomes,
    rows,
    training_days,
)
from drives.model import FIRST_DATA, SEED, candidates
from drives.quarterly import days_of

ROOT = Path(__file__).parents[1]
LOG = ROOT / "results" / "challenger_search.json"
SCRATCH = ROOT / "logs" / "search"  # forecasts and bootstrap draws of each run, a few MB, not committed
LIMIT = 600  # seconds per run
DRAWS = 2000
QUARTERS = {90: ["Q4_2025", "Q1_2026", "Q2_2026", "Q3_2026"], 182: ["Q1_2026", "Q3_2026"]}
BASELINE = "baseline"


def off(dropped):
    """A feature whose gain counts for nothing is never split on."""
    return {"feature_contri": [0.0 if f in dropped else 1.0 for f in FEATURES]}


TOTALS = [f"smart_{n}_raw" for n in (9, 12, 192, 193, 240, 241, 242)]
ERRORS = tuple(f"smart_{n}_raw" for n in (5, 187, 197, 198))
CHANGES = {  # simplest first, in the plan's order
    "running totals off": off(TOTALS),
    "7-day changes off": off([f"{c}_change_7" for c in COUNTERS]),
    "risk never falls as errors rise": {
        "monotone_constraints": [int(f.startswith(ERRORS)) for f in FEATURES]},
    "learning_rate 0.06": {"learning_rate": 0.06},
    "colsample_bytree 0.25": {"colsample_bytree": 0.25},
    "min_child_samples 50": {"min_child_samples": 50},
    "path_smooth 100": {"path_smooth": 100},
    "extra_trees": {"extra_trees": True},
}


def model_for(window, change):
    """The window's frozen settings with one change, or with two joined by ' + '."""
    learned = candidates()[ledger.frozen_settings()[window]]
    for name in change.split(" + "):
        learned.model.set_params(**({} if name == BASELINE else CHANGES[name]))
    return learned


def folds(window):
    """(forecast date, closing date, training dates) of each fold."""
    result = []
    for quarter in QUARTERS[window]:
        end = days_of(quarter)[-1]
        day = end - timedelta(window)
        result.append((day, end, training_days(day - timedelta(window), FIRST_DATA)))
    return result


def forecast(window, change):
    """The outcome and the probability of every drive in every fold."""
    parts = []
    for fold, (day, end, days) in enumerate(folds(window)):
        train = rows(days, window, outcomes(day))
        train = train[train["label"].notna()]
        x = features(day)
        learned = model_for(window, change).fit(train[FEATURES], train["label"])
        parts.append(pd.DataFrame({"fold": fold, "y": labels(x.index, day, window, outcomes(end)),
                                   "p": learned.probability(x)}).rename_axis("drive"))
    return pd.concat(parts).reset_index()


def measure(table):
    """PR-AUC and Brier score of each fold. Censored drives are left out, as in section B."""
    known = table[table["y"].notna()]
    return [{"pr_auc": float(average_precision_score(t["y"], t["p"])),
             "brier": float(((t["p"] - t["y"]) ** 2).mean())} for _, t in known.groupby("fold")]


def differences(table, baseline, draws=DRAWS):
    """Mean PR-AUC minus the baseline's on the same resampled drives. A drive keeps all its rows."""
    if not table[["drive", "fold", "y"]].equals(baseline[["drive", "fold", "y"]]):
        raise ValueError("the run and the baseline did not forecast the same drives")
    codes, drives = pd.factorize(table["drive"])
    known = table["y"].notna().to_numpy()
    parts = [np.flatnonzero(known & (table["fold"] == f)) for f in table["fold"].unique()]
    y, new, old = (c.to_numpy() for c in (table["y"], table["p"], baseline["p"]))
    rng = np.random.default_rng(SEED)
    result = []
    for _ in range(draws):
        count = np.bincount(rng.integers(0, len(drives), len(drives)), minlength=len(drives))[codes]
        result.append(np.mean([
            average_precision_score(y[i], new[i], sample_weight=count[i])
            - average_precision_score(y[i], old[i], sample_weight=count[i]) for i in parts]))
    return np.array(result)


def passing(runs):
    """Finished changes whose interval is wholly above zero and whose Brier score is no higher."""
    limit = next(r["brier"] for r in runs if r["change"] == BASELINE)
    return [r for r in runs if r["change"] != BASELINE and r["status"] == "finished"
            and r["difference_95"][0] > 0 and r["brier"] <= limit]


def keep(runs, samples):
    """The keep rule for one window. `runs` lists the simplest first. Returns a change or None."""
    passed = passing(runs)
    if not passed:
        return None
    best = max(passed, key=lambda r: r["difference"])
    for r in passed:
        error = (samples[best["change"]] - samples[r["change"]]).std()
        if best["difference"] - r["difference"] <= error:
            return r["change"]


def files(window, change):
    stem = f"{window}_{change.replace(' ', '_')}"
    return SCRATCH / f"{stem}.parquet", SCRATCH / f"{stem}.npy"


def run(window, change):
    """One run, in its own process. The last line it prints is the result."""
    table_file, draws_file = files(window, change)
    table = forecast(window, change)
    table.to_parquet(table_file)
    scores = measure(table)
    result = {"folds": [{"forecast_date": str(day), "closes": str(end)} | score
                        for (day, end, _), score in zip(folds(window), scores, strict=True)]}
    result |= {m: float(np.mean([s[m] for s in scores])) for m in ("pr_auc", "brier")}
    if change != BASELINE:
        baseline = pd.read_parquet(files(window, BASELINE)[0])
        draws = differences(table, baseline)
        np.save(draws_file, draws)
        base = np.mean([s["pr_auc"] for s in measure(baseline)])
        result |= {"difference": float(result["pr_auc"] - base),
                   "difference_95": np.quantile(draws, [0.025, 0.975]).tolist()}
    print(json.dumps(result))


def attempt(log, window, change):
    """Make a run unless it was already started, and log it."""
    if any((r["window"], r["change"]) == (window, change) for r in log["runs"]):
        return
    commit = subprocess.check_output(["git", "describe", "--always", "--dirty", "--exclude", "*"],
                                     cwd=ROOT, text=True).strip()
    record = {"commit": commit, "window": window, "change": change, "status": "started"}
    log["runs"].append(record)
    save(log)
    start = time.monotonic()
    try:
        done = subprocess.run([sys.executable, "-m", "drives.search", str(window), change], cwd=ROOT,
                              stdout=subprocess.PIPE, text=True, timeout=LIMIT, check=True)
        record |= json.loads(done.stdout.splitlines()[-1]) | {"status": "finished"}
    except subprocess.TimeoutExpired:
        record["status"] = "stopped"
    except subprocess.CalledProcessError:
        record["status"] = "crashed"
    record["seconds"] = round(time.monotonic() - start, 1)
    save(log)
    print(window, change, record["status"], record.get("pr_auc"), record.get("difference_95"),
          record["seconds"], flush=True)


def save(log):
    LOG.write_text(json.dumps(log, indent=1) + "\n")


def search():
    SCRATCH.mkdir(parents=True, exist_ok=True)
    log = json.loads(LOG.read_text()) if LOG.exists() else {"runs": [], "kept": {}}
    for window in QUARTERS:
        attempt(log, window, BASELINE)
    if any(r["status"] != "finished" for r in log["runs"] if r["change"] == BASELINE):
        raise SystemExit("a baseline did not finish")
    for window in QUARTERS:
        for change in CHANGES:
            attempt(log, window, change)
        runs = [r for r in log["runs"] if r["window"] == window]
        pair = sorted(passing(runs), key=lambda r: -r["difference"])[:2]
        if len(pair) == 2 and not any(" + " in r["change"] for r in runs):
            attempt(log, window, " + ".join(r["change"] for r in pair))
            runs = [r for r in log["runs"] if r["window"] == window]
        samples = {r["change"]: np.load(files(window, r["change"])[1]) for r in passing(runs)}
        kept = log["kept"][str(window)] = keep(runs, samples)
        for r in runs:
            r["decision"] = ("baseline" if r["change"] == BASELINE else r["status"]
                             if r["status"] != "finished" else
                             "keep" if r["change"] == kept else "discard")
        save(log)
        print(window, "kept:", kept, flush=True)


if __name__ == "__main__":
    if sys.argv[1:]:
        run(int(sys.argv[1]), sys.argv[2])
    else:
        search()

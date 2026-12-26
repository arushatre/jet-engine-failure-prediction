"""Score, check drift and retrain when Backblaze releases a quarter: `python -m drives.quarterly`.

It never publishes a forecast. It writes the next one to review/<cutoff>/ for a person or agent to
check. `python -m drives.quarterly forecast CUTOFF PUBLISHED` rebuilds that folder.
"""
import json
import sys
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from lightgbm import LGBMClassifier

from drives import ledger, source
from drives.dataset import (
    FEATURES,
    MODEL,
    features,
    labels,
    outcomes,
    readings,
    rows,
    training_days,
)
from drives.extract import DATA, KEYS, SMART, extract
from drives.model import (
    FIRST_DATA,
    LIGHTGBM,
    Learned,
    bootstrap,
    candidates,
)

ROOT = Path(__file__).parents[1]
RESULTS = ROOT / "results"
REVIEW = ROOT / "review"
SCHEMA = pa.schema([*KEYS.items(), *[(name, pa.int64()) for name in SMART]])
FIRST_QUARTER = "Q1_2025"
DONE_QUARTER = "Q3_2026"  # used by the first forecast, before this loop existed
LATE = 120  # days after a quarter ends; Q3 2026 was released after 34
DRIFTED = 0.2  # the usual PSI limit for a large shift

# Fixed before any data after PUBLIC_WHEN_LISTED was public. Changing the list moves that date.
# The 90-day one was picked by the search in docs/CHALLENGER_PLAN.md. A contribution of 0 switches a feature off.
RUNNING_TOTALS = [f"smart_{n}_raw" for n in (9, 12, 192, 193, 240, 241, 242)]
CHALLENGERS = {
    90: {"lightgbm 15 leaves, running totals off": {
        "num_leaves": 15, "feature_contri": [float(f not in RUNNING_TOTALS) for f in FEATURES]}},
    182: {
        "lightgbm 7 leaves, faster": {"num_leaves": 7, "learning_rate": 0.06},
        "lightgbm 15 leaves, longer": {"num_leaves": 15, "n_estimators": 600},
        "lightgbm 31 leaves, bigger groups": {"num_leaves": 31, "min_child_samples": 1000},
    },
}
PUBLIC_WHEN_LISTED = date(2026, 9, 30)


def period(name):
    return pd.Period(year=int(name[3:]), quarter=int(name[1]), freq="Q")


def quarter_name(when):
    return f"Q{when.quarter}_{when.year}"


def following(name):
    return quarter_name(period(name) + 1)


def days_of(name):
    span = period(name)
    return list(pd.date_range(span.start_time, span.end_time, freq="D").date)


def read_json(path, default):
    return json.loads(path.read_text()) if path.exists() else default


def fetch(name):
    """Extract every quarter up to `name` that is not already complete on disk."""
    wanted = FIRST_QUARTER
    while period(wanted) <= period(name):
        if not all((DATA / f"{day}.parquet").exists() for day in days_of(wanted)):
            extract(wanted)
        wanted = following(wanted)


def check_day(day, path, folder):
    if not pq.read_schema(path).equals(SCHEMA):
        raise ValueError(f"{day} has different columns or types")
    keys = pq.read_table(path, columns=list(KEYS)).to_pandas()
    if keys.isna().any().any() or (keys["date"] != day).any():
        raise ValueError(f"{day} has empty keys or another day's rows")
    if keys["serial_number"].duplicated().any():
        raise ValueError(f"{day} lists a drive twice")
    if not (keys["model"] == MODEL).any():
        raise ValueError(f"{day} has no rows for {MODEL}")
    readings(day, folder)  # raises if a needed column has no values at all


def validate(name, folder):
    """Check every daily file of the quarter. Returns the days that have none."""
    missing = []
    for day in days_of(name):
        path = folder / f"{day}.parquet"
        if not path.exists():
            missing.append(str(day))
            continue
        try:
            check_day(day, path, folder)
        except ValueError:
            path.unlink()  # so the next run downloads it again, in case Backblaze corrected it
            raise
    return missing


def psi(reference, current):
    """Population stability index over the reference deciles, with a bin for missing values."""
    edges = np.unique(np.nanquantile(reference, np.linspace(0.1, 0.9, 9)))

    def shares(x):
        bins = np.where(np.isnan(x), len(edges) + 1, np.searchsorted(edges, x))
        return np.clip(np.bincount(bins, minlength=len(edges) + 2) / len(x), 1e-4, None)

    a, b = shares(reference), shares(current)
    return float(np.sum((b - a) * np.log(b / a)))


def drift(name):
    """The quarter's last day against the dates the previous 90-day model was trained on."""
    day = days_of(name)[-1]
    days = training_days(days_of(name)[0] - timedelta(1 + 90), FIRST_DATA)
    reference = pd.concat([features(d, DATA) for d in days])
    current = features(day, DATA)
    values = {f: round(psi(reference[f].to_numpy(), current[f].to_numpy()), 4) for f in FEATURES}
    return {"quarter": name, "day": str(day), "training_dates": [str(days[0]), str(days[-1])],
            "limit": DRIFTED, "drifted": [f for f in FEATURES if values[f] > DRIFTED],
            "psi": values}


def all_settings():
    return candidates() | {name: Learned(LGBMClassifier(**LIGHTGBM | changes))
                           for listed in CHALLENGERS.values() for name, changes in listed.items()}


def current_settings(log):
    """The frozen choice for each window, replaced by the last promotion."""
    promoted = {r["window"]: r["challenger"] for r in log if r["decision"] == "promoted"}
    return ledger.frozen_settings() | promoted


def judge(y, probabilities, current, day, draws=2000):
    """The promotion rule: the whole 95% interval above zero, on data unseen by the list."""
    samples = bootstrap(y, probabilities, probabilities, draws)
    result = []
    for name in probabilities:
        if name == current:
            continue
        difference = (samples[name]["pr_auc"] - samples[current]["pr_auc"]).astype(float)
        low, high = difference.quantile([0.025, 0.975])
        result.append({"current": current, "challenger": name, "evaluation_date": str(day),
                       "difference": float(difference.mean()), "difference_95": [low, high],
                       "decision": "rejected"})
    unseen = day >= PUBLIC_WHEN_LISTED
    passed = [r for r in result if unseen and r["difference_95"][0] > 0]
    best = max(passed, key=lambda r: r["difference"], default=None)
    for row in result:
        if not unseen:
            row["reason"] = "part of the window was public when the challengers were listed"
        elif row is best:
            row["decision"], row["reason"] = "promoted", "the whole interval is above zero"
        elif row in passed:
            row["reason"] = "another challenger did better"
        else:
            row["reason"] = "the interval does not lie wholly above zero"
    return result


def challenge(name, log):
    """For each window, fit on what had closed by the newest closed date and compare there."""
    end, result = days_of(name)[-1], []
    for window, current in current_settings(log).items():
        day = end - timedelta(window)
        days = training_days(day - timedelta(window), FIRST_DATA)
        train = rows(days, window, outcomes(day, DATA), DATA)
        train = train[train["label"].notna()]
        x = features(day, DATA)
        y = labels(x.index, day, window, outcomes(end, DATA)).to_numpy()
        settings = all_settings()
        probabilities = {
            n: settings[n].fit(train[FEATURES], train["label"]).probability(x)
            for n in dict.fromkeys([current, *CHALLENGERS[window]])}
        result += [{"quarter": name, "window": window} | row
                   for row in judge(y, probabilities, current, day)]
    return result


def forecast(cutoff, published, log):
    """The next forecast, made by the ledger's own code with the current settings."""
    chosen = {w: (name, all_settings()[name]) for w, name in current_settings(log).items()}
    ledger.make(cutoff, published, REVIEW / str(cutoff), chosen)


def write_json(name, value):
    (RESULTS / name).write_text(json.dumps(value, indent=1) + "\n")


def run(today):
    """Score with every public quarter, then train on the next one. Returns whether anything was done.

    Scoring comes first and uses them all, so a quarter that training is stuck on cannot hold it up.
    """
    log = read_json(RESULTS / "challengers.json", [])
    name = following(log[-1]["quarter"] if log else DONE_QUARTER)
    waiting = []
    while source.is_public(name):
        waiting.append(name)
        name = following(name)
    if not waiting:
        if today > days_of(name)[-1] + timedelta(LATE):
            raise ValueError(f"{name} is very late. Check whether its address has changed.")
        print(f"{name.replace('_', ' ')} is not public yet. Nothing changed.")
        return False
    missing = {}
    for name in waiting:
        fetch(name)
        missing[name] = validate(name, DATA)
    ledger.score_all()  # allows for a few missing days, by the rule in section C
    name = waiting[0]
    if missing[name]:  # training does not
        raise ValueError(f"{name} has missing days: {', '.join(missing[name][:5])}")
    write_json("drift.json", drift(name))
    log += challenge(name, log)
    if len(waiting) > 1:
        print(f"No forecast from {name}: the quarter after it is already public.")
    else:
        forecast(days_of(name)[-1], today, log)
    # The log is what marks the quarter as done, so it is written after everything that can fail.
    write_json("challengers.json", log)
    return True


if __name__ == "__main__":
    if sys.argv[1:2] == ["forecast"]:
        cutoff, published = map(date.fromisoformat, sys.argv[2:])
        forecast(cutoff, published, read_json(RESULTS / "challengers.json", []))
    elif sys.argv[1:]:
        raise SystemExit(__doc__)
    else:
        run(date.today())

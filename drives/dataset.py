"""One row per drive and forecast date: features from that day and earlier, labels from after it.

Training and the live forecast build features with the same function.
"""
from datetime import date, timedelta

import numpy as np
import pandas as pd

from drives.extract import DATA

MODEL = "ST12000NM0008"
COUNTERS = [f"smart_{n}_raw" for n in (5, 10, 12, 187, 188, 192, 193, 197, 198, 199, 240, 241, 242)]
LEVELS = ["smart_9_raw", "smart_194_raw", "smart_1_normalized", "smart_7_normalized"]
LOW_BITS = {"smart_188_raw": 16, "smart_240_raw": 32}  # Seagate packs other numbers above these
LAGS = (7, 30)
FEATURES = LEVELS + COUNTERS + [f"{c}_change_{lag}" for lag in LAGS for c in COUNTERS]
SEEN_WITHIN = 7  # a drive counts as alive if it reported in the last 7 days of the window


def _day(day, columns, folder):
    table = pd.read_parquet(folder / f"{day}.parquet", columns=["serial_number", *columns],
                            filters=[("model", "==", MODEL)])
    return table.set_index("serial_number")


def failing(day, folder=DATA):
    """Drives whose failure is recorded on `day` itself: too late to forecast."""
    return _day(day, ["failure"], folder).query("failure == 1").index


def readings(day, folder=DATA):
    table = _day(day, LEVELS + COUNTERS, folder).astype(float)
    for column, bits in LOW_BITS.items():
        table[column] %= 2 ** bits
    empty = table.columns[table.isna().all()].tolist()
    if empty:
        raise ValueError(f"{day} has no values at all in {empty}")
    return table


def features(day, folder=DATA):
    """Every drive that reported on `day` and did not fail that day.

    A change is missing if the drive skipped the older day.
    """
    now = readings(day, folder).drop(failing(day, folder))
    parts = [now]
    for lag in LAGS:
        then = readings(day - timedelta(lag), folder)[COUNTERS].reindex(now.index)
        parts.append((now[COUNTERS] - then).add_suffix(f"_change_{lag}"))
    return pd.concat(parts, axis=1)[FEATURES]


def outcomes(cutoff, folder=DATA, missing=0):
    """When each drive failed and was last seen, reading nothing after `cutoff`.

    `missing` is how many absent daily files the caller has accepted.
    """
    days = sorted(d for d in map(date.fromisoformat, (p.stem for p in folder.glob("*.parquet")))
                  if d <= cutoff)
    if days[-1] != cutoff or (days[-1] - days[0]).days + 1 != len(days) + missing:
        raise ValueError(f"daily files up to {cutoff} are incomplete")
    rows = pd.concat([_day(d, ["failure"], folder).assign(day=pd.Timestamp(d)) for d in days])
    failed = rows.loc[rows["failure"] == 1, "day"].groupby(level=0).min()
    return pd.DataFrame({"last_seen": rows["day"].groupby(level=0).max(), "failed": failed}), cutoff


def labels(drives, day, window, known):
    """1 failed inside the window, 0 survived it, missing if the drive left without a failure."""
    table, cutoff = known
    end = day + timedelta(window)
    if end > cutoff:
        raise ValueError(f"the window from {day} closes on {end}, after the data ends ({cutoff})")
    table = table.reindex(drives)
    failed = (table["failed"] > pd.Timestamp(day)) & (table["failed"] <= pd.Timestamp(end))
    alive = table["last_seen"] > pd.Timestamp(end - timedelta(SEEN_WITHIN))
    return pd.Series(np.select([failed, alive], [1.0, 0.0], np.nan), index=drives, name="label")


def training_days(last, first_data, every=14):
    """Forecast dates going back from `last`, each with enough earlier data for the changes."""
    count = (last - first_data).days - max(LAGS)
    return [last - timedelta(back) for back in range(0, count + 1, every)][::-1]


def rows(days, window, known, folder=DATA):
    parts = []
    for day in days:
        x = features(day, folder)
        parts.append(x.assign(label=labels(x.index, day, window, known), day=pd.Timestamp(day)))
    return pd.concat(parts)

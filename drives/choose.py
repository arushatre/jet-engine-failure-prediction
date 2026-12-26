"""Data checks for the shortlisted models, on training days only: `python -m drives.choose`.

Writes results/drive_choice.json. Nothing after LAST_DAY is read.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

from drives.extract import DATA, SMART

LAST_DAY = "2025-09-30"
OUT = Path(__file__).parents[1] / "results" / "drive_choice.json"
WARNINGS = ["smart_5_raw", "smart_187_raw", "smart_188_raw", "smart_197_raw", "smart_198_raw"]


def load():
    days = sorted(p for p in DATA.glob("*.parquet") if p.stem <= LAST_DAY)
    columns = ["serial_number", "model", "failure", "smart_9_raw", "smart_194_raw", *WARNINGS]
    frames = [pd.read_parquet(p, columns=columns).assign(day=i).astype({"model": "category"})
              for i, p in enumerate(days)]
    return pd.concat(frames, ignore_index=True), [p.stem for p in days]


def summary(rows, last):
    rows = rows.sort_values(["serial_number", "day"], kind="stable")
    drive = rows["serial_number"]
    gap = rows["day"].diff().where(drive == drive.shift())
    ends = rows.groupby("serial_number").agg(last=("day", "max"), failures=("failure", "sum"))
    failed = rows[rows["failure"] == 1].drop_duplicates("serial_number")
    after = rows["day"] > drive.map(failed.set_index("serial_number")["day"])
    warned = rows[WARNINGS].fillna(0).gt(0).any(axis=1)
    before = rows["day"] <= drive.map(failed.set_index("serial_number")["day"]) - 7
    failed_drives = failed["serial_number"]
    hours = rows["smart_9_raw"].diff().where(gap.notna())
    temperature = rows["smart_194_raw"]
    return {
        "drives": len(ends), "drive_days": len(rows), "failures": len(failed),
        "failures_by_quarter": np.bincount(np.digitize(failed["day"], [90, 181]),
                                           minlength=3).tolist(),
        "left_without_failure": int(((ends["last"] < last) & (ends["failures"] == 0)).sum()),
        "duplicate_rows": int((gap == 0).sum()),
        "drives_with_a_gap": int(drive[gap > 1].nunique()),
        "drives_with_a_gap_over_7_days": int(drive[gap > 7].nunique()),
        "failed_drives_seen_again": int(drive[after].nunique()),
        "power_on_hours_went_back": int(drive[hours < 0].nunique()),
        "impossible_temperature": int(((temperature <= 0) | (temperature > 90)).sum()),
        "failed_drives_with_a_warning_7_days_before": int(
            drive[warned & before & drive.isin(failed_drives)].nunique()),
        "never_failed_drives_with_a_warning": int(
            drive[warned & ~drive.isin(failed_drives)].nunique()),
    }


def coverage(model):
    """Share of rows with a value, per SMART column, on four days across the period."""
    days = ["2025-01-01", "2025-04-01", "2025-07-01", LAST_DAY]
    parts = [pd.read_parquet(DATA / f"{d}.parquet", columns=["model", *SMART]) for d in days]
    parts = [p.loc[p["model"] == model, SMART].notna().mean() for p in parts]
    table = pd.concat(parts, axis=1)
    return {"complete": table.index[table.min(axis=1) > 0.99].tolist(),
            "unstable": table.index[(table.max(axis=1) - table.min(axis=1)) > 0.01].tolist()}


if __name__ == "__main__":
    everything, day_names = load()
    result = {"first_day": day_names[0], "last_day": day_names[-1], "days": len(day_names),
              "models": {name: {**summary(rows, len(day_names) - 1), "smart": coverage(name)}
                         for name, rows in everything.groupby("model", observed=True)}}
    OUT.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=1))

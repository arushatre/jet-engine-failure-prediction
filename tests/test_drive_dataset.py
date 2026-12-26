from datetime import date, timedelta
from itertools import pairwise
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from drives import dataset as ds

START = date(2025, 1, 1)
T = START + timedelta(30)


@pytest.fixture
def folder(tmp_path):
    """60 days. Each drive reports on the days given; `dies` fails on day 40, `late` on day 45."""
    seen = {"ok": range(60), "gap": [d for d in range(60) if d != 40], "dies": range(41),
            "late": range(46), "leaves": range(34), "edge": range(35), "today": range(31)}
    for d in range(60):
        rows = [{"serial_number": s, "model": ds.MODEL,
                 "failure": int((s, d) in {("dies", 40), ("late", 45), ("today", 30)}),
                 **dict.fromkeys(ds.LEVELS + ds.COUNTERS, d), "smart_188_raw": 2**32 + d}
                for s, days in seen.items() if d in days]
        rows.append({**rows[0], "serial_number": "other", "model": "another"})
        pd.DataFrame(rows).to_parquet(tmp_path / f"{START + timedelta(d)}.parquet")
    return tmp_path


def test_labels(folder):
    known = ds.outcomes(START + timedelta(59), folder)
    x = ds.features(T, folder)
    y = ds.labels(x.index, T, 10, known)
    assert y[["ok", "gap", "late", "edge", "dies"]].tolist() == [0, 0, 0, 0, 1]
    assert np.isnan(y["leaves"])  # last seen on day 33; the 7 days before the close start on day 34
    assert "today" not in x.index  # failed on the forecast date itself, so nothing to predict
    assert ds.failing(T, folder).tolist() == ["today"]


def test_features_use_only_the_past_and_unpack_seagate(folder):
    before = ds.features(T, folder)
    for path in folder.glob("*.parquet"):
        if path.stem > str(T):
            path.unlink()
    pd.testing.assert_frame_equal(before, ds.features(T, folder))
    assert "other" not in before.index
    assert before.loc["ok", ["smart_188_raw", "smart_5_raw_change_7", "smart_5_raw_change_30"]
                      ].tolist() == [30, 7, 30]


def test_a_column_that_disappears_stops_the_run(folder):
    path = folder / f"{T}.parquet"
    pd.read_parquet(path).assign(smart_187_raw=np.nan).to_parquet(path)
    with pytest.raises(ValueError, match="smart_187_raw"):
        ds.features(T, folder)


def test_outcomes_after_the_cutoff_cannot_leak(folder):
    known = ds.outcomes(START + timedelta(42), folder)
    assert known[0]["failed"].notna().sum() == 2  # not `late`, which fails on day 45
    with pytest.raises(ValueError, match="after the data ends"):
        ds.labels(["ok"], T, 20, known)
    (folder / f"{START + timedelta(5)}.parquet").unlink()
    with pytest.raises(ValueError, match="incomplete"):
        ds.outcomes(START + timedelta(42), folder)


def test_training_days_leave_room_for_history():
    days = ds.training_days(date(2025, 3, 30), START)
    assert days[-1] == date(2025, 3, 30) and days[0] >= START + timedelta(30)
    assert {(b - a).days for a, b in pairwise(days)} == {14}


def test_a_real_sample(tmp_path):
    """Ten real drives, 2025-04-09 to 05-23. Expectations were read off the raw rows by hand.

    Data: Backblaze Drive Stats, https://www.backblaze.com/cloud-storage/resources/hard-drive-test-data
    """
    sample = pd.read_parquet(Path(__file__).with_name("drives_sample.parquet"))
    for day, table in sample.groupby("date"):
        table.to_parquet(tmp_path / f"{day}.parquet")
    day, end = date(2025, 5, 9), date(2025, 5, 23)
    x = ds.features(day, tmp_path)
    # ZL004R4E failed on the date itself. ZL005JYY was silent on it and failed the day after.
    assert ds.failing(day, tmp_path).tolist() == ["ZL004R4E"]
    assert set(sample["serial_number"]) - set(x.index) == {"ZL004R4E", "ZL005JYY"}

    known = ds.outcomes(end, tmp_path)
    y = ds.labels(x.index, day, 14, known)
    assert y.dropna().to_dict() == {
        "ZHZ07RNQ": 0, "ZHZ62HZP": 0, "ZHZ3M9YZ": 0,
        "ZHZ4XBEA": 0,  # failed on 05-25, after the window
        "ZHZ3T6XX": 1, "ZL005DBY": 1,
        "ZHZ4VTRV": 1}  # failed on the closing day
    assert y.index[y.isna()].tolist() == ["ZHZ3HR98"]  # last seen on 05-14, never failed
    early = ds.labels(x.index, day, 5, ds.outcomes(date(2025, 5, 14), tmp_path))
    assert early.tolist() == [0] * 8  # nothing had failed or left yet

    drive = x.loc["ZHZ3HR98"]
    assert drive[["smart_9_raw", "smart_187_raw", "smart_187_raw_change_7",
                  "smart_187_raw_change_30"]].tolist() == [48499, 71, 2, 8]
    # Raw 188 was 12885295110 = 0x3_0006_0006, and 0x2_0005_0005 both 7 and 30 days earlier.
    assert drive[["smart_188_raw", "smart_188_raw_change_7", "smart_188_raw_change_30"]
                 ].tolist() == [6, 1, 1]
    missing = x["smart_187_raw_change_30"].isna()
    assert x.index[missing].tolist() == ["ZHZ3M9YZ"]  # it did not report 30 days earlier

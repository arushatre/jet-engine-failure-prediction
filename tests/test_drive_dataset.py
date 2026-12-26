from datetime import date, timedelta
from itertools import pairwise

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

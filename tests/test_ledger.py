import json
from datetime import date, timedelta

import numpy as np
import pandas as pd
import pytest

from drives import ledger

CUTOFF = date(2026, 3, 31)


def drive_table():
    """a: fails before publishing, b: after it, c: survives, d: leaves before it, e: fails too late."""
    end = pd.Timestamp("2026-07-31")
    rows = {"a": ("2026-04-10", "2026-04-10"), "b": ("2026-06-28", "2026-06-28"), "c": (end, None),
            "d": ("2026-04-02", None), "e": (end, "2026-07-20")}
    table = pd.DataFrame(rows, index=["last_seen", "failed"]).T.apply(pd.to_datetime)
    return table, date(2026, 7, 31)


@pytest.fixture
def forecast(monkeypatch):
    monkeypatch.setattr("drives.model.K", 4)
    monkeypatch.setattr(ledger, "bootstrap", lambda *args: {  # five drives are too few to resample
        "m": pd.DataFrame({"precision_at_k": [0.0, 1.0]})})
    return {"data_cutoff": str(CUTOFF), "published": "2026-06-26",
            "windows": {"90": {"top_k": [{"serial_number": s} for s in "abdc"]}},
            "baselines": {"warning rule": ["c", "e", "d", "a"]}}


def test_scoring_splits_at_the_publishing_date(forecast):
    table = pd.DataFrame({"p90": [0.9, 0.8, 0.1, 0.7, 0.05]}, index=list("abcde"))
    result = ledger.score_window(forecast, table, 90, drive_table())
    assert result["lists"]["model"] == {"listed": 4, "hits": 2, "misses": 1,
                                        "left_without_a_failure": 1}
    assert result["lists"]["warning rule"]["hits"] == 1
    after = result["after_publishing"]
    assert (after["drives"], after["failures"]) == (3, 1)  # b, c and e were still there
    assert after["lists"]["model"] == {"listed": 2, "hits": 1, "misses": 1,
                                       "left_without_a_failure": 0}
    assert result["hits_at_k"] == result["lists"]["model"]["hits"]
    assert [o["failed_on"] for o in result["outcomes"]] == ["2026-04-10", "2026-06-28", None, None]


def test_an_open_window_is_pending_and_a_changed_file_is_refused(tmp_path, monkeypatch):
    folder = tmp_path / "forecasts" / "2026-03-31"
    folder.mkdir(parents=True)
    (tmp_path / "data").mkdir()
    (tmp_path / "data" / "2026-05-01.parquet").touch()
    monkeypatch.setattr(ledger, "DATA", tmp_path / "data")
    (folder / "forecast.json").write_text(json.dumps(
        {"data_cutoff": str(CUTOFF), "published": "2026-06-26",
         "windows": {"90": {"closes": str(CUTOFF + timedelta(90))}}}))
    (folder / "all_drives.csv").write_text("serial_number,p90\na,0.1\n")
    ledger.write_sums(folder)
    result = ledger.score(folder)
    assert result["kind"] == "LIVE" and result["windows"]["90"]["status"] == "PENDING"
    (folder / "all_drives.csv").write_text("serial_number,p90\na,0.2\n")
    with pytest.raises(ValueError, match="changed after it was published"):
        ledger.score(folder)


def test_a_published_forecast_is_never_overwritten(tmp_path):
    with pytest.raises(FileExistsError):
        ledger.make(CUTOFF, CUTOFF, tmp_path)


def test_signals_are_named_in_plain_words():
    assert ledger.describe("smart_187_raw_change_30") == (
        "reported uncorrectable errors, change over 30 days")
    assert len({ledger.describe(f) for f in ledger.FEATURES}) == len(ledger.FEATURES)


def test_baseline_lists_rank_the_worst_first(monkeypatch):
    monkeypatch.setattr(ledger, "K", 2)
    x = pd.DataFrame(0.0, index=list("abc"), columns=ledger.FEATURES)
    x.loc["b", "smart_187_raw_change_30"], x.loc["c", "smart_197_raw"] = 5, 1
    x.loc["a", "smart_187_raw_change_30"] = np.nan
    lists = ledger.baseline_lists(x)
    assert lists["30-day change in SMART 187"] == ["b", "a"] and lists["warning rule"][0] == "c"

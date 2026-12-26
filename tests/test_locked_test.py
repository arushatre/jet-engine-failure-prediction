import numpy as np
import pandas as pd
import pytest

from drives import locked_test as lt
from drives.model import DATES


def test_dates_match_the_plan_and_close_after_the_validation_window():
    plan = (lt.OUT.parents[1] / "docs" / "PREREGISTRATION.md").read_text()
    for window, (train, validation) in DATES.items():
        assert f"| {window} days | {train} | {validation} | {lt.TEST[window]} |" in plan
        assert (validation - train).days >= window and (lt.TEST[window] - validation).days >= window


def test_reliability_counts_every_known_drive_once():
    rows = lt.reliability(np.array([0, 1, 1, np.nan]), np.array([0.0, 0.3, 0.5, 0.9]))
    assert [(r["from"], r["to"], r["drives"], r["failures"]) for r in rows] == [
        (0, 0.002, 1, 0), (0.25, 0.5, 2, 2)]


def test_top_list_keeps_order_and_names_each_outcome():
    forecast = pd.DataFrame({"label": [0, np.nan, 1], "m": [0.1, 0.9, 0.5]}, index=list("abc"))
    failed = pd.Series([pd.NaT, pd.NaT, pd.Timestamp("2026-07-01")], index=list("abc"))
    rows = lt.top_list(forecast, "m", failed)
    assert [(r["serial_number"], r["outcome"], r["failed_on"]) for r in rows] == [
        ("b", "left without a failure", None), ("c", "failed", "2026-07-01"), ("a", "survived", None)]


def test_refuses_uncommitted_work(monkeypatch):
    monkeypatch.setattr(lt, "git", lambda *args: " M drives/model.py")
    with pytest.raises(SystemExit, match="commit everything"):
        lt.frozen_commit()


def test_refuses_an_untagged_commit(monkeypatch):
    replies = {"status": "", "rev-parse": "abc", "branch": "origin/failcast", "tag": "other"}
    monkeypatch.setattr(lt, "git", lambda *args: replies[args[0]])
    with pytest.raises(SystemExit, match="tag the frozen"):
        lt.frozen_commit()
    replies["tag"] = f"other\n{lt.TAG}"
    assert lt.frozen_commit() == "abc"


def test_refuses_an_unpushed_commit(monkeypatch):
    monkeypatch.setattr(lt, "git", lambda *args: "abc" if args[0] == "rev-parse" else "")
    with pytest.raises(SystemExit, match="push"):
        lt.frozen_commit()

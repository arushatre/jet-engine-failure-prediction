"""results/insights.json must agree with the ledger, the saved forecasts and the daily data."""
import json
from datetime import date

import numpy as np
import pandas as pd
import pytest

from drives import insights
from drives.extract import DATA
from drives.ledger import FORECASTS, SCORES
from drives.model import WARNINGS

FILE = json.loads(insights.OUT.read_text())
CLOSED = [(e["data_cutoff"], int(days), w) for e in json.loads(SCORES.read_text())
          if e["kind"] == "BACKTEST" for days, w in e["windows"].items() if w["status"] == "SCORED"]
needs_data = pytest.mark.skipif(not (DATA / "2026-09-30.parquet").exists(), reason="no drive data")


def windows(block):
    found = FILE[block]["windows"]
    assert [(w["cutoff"], w["days"]) for w in found] == [(c, d) for c, d, _ in CLOSED]
    return zip(found, (w for *_, w in CLOSED))


def test_every_block_is_labelled_and_the_file_is_small():
    assert len(CLOSED) == 5
    assert insights.OUT.stat().st_size < 120_000
    for block in FILE.values():
        assert block["label"] == ("Exploratory. Made after these outcomes were known. "
                                  "Nothing was tuned on it.")


def test_the_rule_and_the_model_get_lists_of_the_same_length():
    for ours, ledger in windows("your_rule"):
        assert (ours["drives"], ours["failures"], ours["left"]) == (
            ledger["drives"], ledger["failures"], ledger["censored"])
        for name, key in (("model", "model"), ("rule", insights.BASELINE)):
            saved = ledger["lists"][key]
            assert ours["top_100"][name] == {"caught": saved["hits"], "survived": saved["misses"],
                                             "left": saved["left_without_a_failure"]}
        assert [r["at_least"] for r in ours["rises"]] == [1, 2, 5, 10, 20, 50, 100]
        for row in [*ours["rises"], ours["top_100"]]:
            assert sum(row["rule"].values()) == sum(row["model"].values()) == row["listed"]


def test_warning_days_and_misses_match_the_ledger():
    for (times, ledger), (missed, _) in zip(windows("warning_time"), windows("misses")):
        failed = [(o["serial_number"], pd.Timestamp(o["failed_on"])) for o in ledger["outcomes"]
                  if o["outcome"] == "failed"]
        model = times["model"]
        assert model["drives"] == [[s, (d - pd.Timestamp(times["cutoff"])).days,
                                    (d - pd.Timestamp(times["published"])).days] for s, d in failed]
        assert times["smart_187"]["failures"] == ledger["lists"][insights.BASELINE]["hits"]
        for part in (model, times["smart_187"]):
            days = [d for _, d, _ in part["drives"]]
            assert part["median_days_from_cutoff"] == np.median(days)
            assert 0 < min(days) and max(days) <= times["days"]
            assert part["failed_by_publishing"] == sum(d <= 0 for *_, d in part["drives"])
        # Drives that left without a failure are not among the survivors.
        assert [s for _, s, *_ in missed["listed_but_survived"]] == [
            o["serial_number"] for o in ledger["outcomes"] if o["outcome"] == "survived"]
        never = missed["never_listed"]
        assert never["failures"] == ledger["failures"] - ledger["lists"]["model"]["hits"]
        assert sum(never["warning_sign"].values()) == never["failures"]
        assert never["sign_before_failing"]["checked"] == never["warning_sign"]["none"]
        assert sum(r["failures"] for r in never["ranks"]) == never["failures"]


def test_missing_values_are_never_read_as_zero():
    x = pd.DataFrame(0.0, list("abcd"), WARNINGS + insights.CHANGES)
    x.loc["b", "smart_187_raw_change_30"] = np.nan
    x.loc["c", ["smart_5_raw", "smart_187_raw_change_30"]] = 1, np.nan
    x.loc["d", ["smart_187_raw", "smart_187_raw_change_30"]] = 5
    assert insights.warning_sign(x).tolist() == ["none", "unknown", "seen", "seen"]
    y = pd.Series([1, 0, 0, np.nan], x.index)
    got = insights.your_rule(x, x.index, y, {insights.BASELINE: ["d"]})
    assert got["no_reading"] == 2
    assert got["rises"][0] == {"at_least": 1, "listed": 1,
                               "rule": {"caught": 0, "survived": 0, "left": 1},
                               "model": {"caught": 1, "survived": 0, "left": 0}}


@needs_data
def test_warning_days_match_the_raw_daily_files():
    for times, _ in windows("warning_time"):
        for serial, from_cutoff, _ in (*times["model"]["drives"][:2],
                                       *times["smart_187"]["drives"][-2:]):
            day = date.fromisoformat(times["cutoff"]) + pd.Timedelta(from_cutoff, "D")
            row = pd.read_parquet(DATA / f"{day}.parquet",
                                  filters=[("serial_number", "==", serial)])
            assert row["failure"].tolist() == [1]


@needs_data
def test_committed_file_equals_a_fresh_build():
    assert insights.OUT.read_text() == insights.build()


def test_pairs_hold_one_failed_drive_and_one_survivor_with_published_chances():
    for (ours, ledger), (cutoff, days, _) in zip(windows("pairs"), CLOSED):
        folder = next(FORECASTS / e["folder"] for e in json.loads(SCORES.read_text())
                      if e["kind"] == "BACKTEST" and e["data_cutoff"] == cutoff)
        chance = pd.read_csv(folder / "all_drives.csv", index_col="serial_number")[f"p{days}"]
        outcome = {o["serial_number"]: o["outcome"] for o in ledger["outcomes"]}
        assert len(ours["pairs"]) == insights.PAIRS
        assert len({d[0] for pair in ours["pairs"] for d in pair}) == 2 * insights.PAIRS
        for pair in ours["pairs"]:
            for (serial, p, values), want in zip(pair, ("failed", "survived")):
                assert p == chance[serial] and len(values) == len(ours["shown"])
                assert outcome.get(serial, want) == want  # outcomes holds the top 100 only


def test_right_is_the_share_of_pairs_put_in_order():
    x = pd.DataFrame(0.0, list("abcd"), insights.SHOWN)
    x["smart_187_raw_change_30"] = [np.nan, 3, 0, 0]
    y, p = pd.Series([1, 1, 0, np.nan], x.index), pd.Series([.1, .9, .5, .99], x.index)
    with pytest.MonkeyPatch.context() as m:
        m.setattr(insights, "PAIRS", 1)
        assert insights.pairs(x, p, y)["right"] == {"model": .5, "smart_187": .5, "warning_count": .5}


def test_a_sign_counts_only_between_the_cutoff_and_the_failure(monkeypatch, tmp_path):
    for n in range(1, 5):
        (tmp_path / f"2026-01-0{n}.parquet").touch()
    counts = {"early": [1, 0, 0, 0], "on the day": [0, 0, 1, 0], "before": [0, 1, 0, 0]}
    monkeypatch.setattr(insights, "DATA", tmp_path)
    monkeypatch.setattr(insights, "readings", lambda day: pd.DataFrame(
        {c: {s: v[day.day - 1] for s, v in counts.items()} for c in WARNINGS}))
    failed = pd.Series(pd.Timestamp("2026-01-03"), counts)
    assert insights.sign_before_failing(list(counts), failed, date(2026, 1, 1)) == {
        "checked": 3, "later": 1}

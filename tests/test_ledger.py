import json
from datetime import date, timedelta

import numpy as np
import pandas as pd
import pytest

from drives import dataset, ledger, quarterly
from drives.model import Fleet

CUTOFF = date(2026, 3, 31)
START = date(2025, 1, 1)
DAY = START + timedelta(60)  # cutoff of the synthetic forecast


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
    return {"kind": "LIVE", "data_cutoff": str(CUTOFF), "published": "2026-06-26",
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


@pytest.fixture
def data(tmp_path, monkeypatch):
    """86 days of 500 drives. Every third drive fails, and its SMART 187 rises for 9 days before."""
    folder = tmp_path / "data"
    folder.mkdir()
    n = np.arange(500)
    dies = np.where(n % 3 == 0, 32 + n % 53, 999)
    for d in range(86):
        table = pd.DataFrame({c: n % 3 for c in ledger.FEATURES if "change" not in c})
        table["smart_187_raw"] = np.clip(d - dies + 10, 0, None)
        table = table.assign(serial_number=[f"s{i:03}" for i in n], model=dataset.MODEL,
                             failure=(dies == d).astype(int))
        table[dies >= d].to_parquet(folder / f"{START + timedelta(d)}.parquet")
    for f in (dataset.failing, dataset.readings, dataset.features, dataset.outcomes, dataset.rows):
        monkeypatch.setattr(f, "__defaults__", (folder, *f.__defaults__[1:]))
    chosen = {w: {"validation": {"chosen": "lightgbm 7 leaves"}} for w in ("10", "20")}
    (tmp_path / "drives.json").write_text(json.dumps(chosen))
    monkeypatch.setattr(ledger, "OUT", tmp_path / "drives.json")
    monkeypatch.setattr(ledger, "WINDOWS", (10, 20))
    monkeypatch.setattr(ledger, "DATA", folder)
    monkeypatch.setattr(ledger, "FORECASTS", tmp_path / "forecasts")
    monkeypatch.setattr(ledger, "SCORES", tmp_path / "ledger.json")
    return folder


def make(name="backtest/a"):
    folder = ledger.FORECASTS / name
    ledger.make(DAY, DAY + timedelta(5), folder)
    return folder


def test_nothing_after_the_cutoff_reaches_a_forecast(data):
    first = make()
    later = [p for p in data.glob("*.parquet") if p.stem > str(DAY)]
    for path in later[::2]:
        path.unlink()
    for path in later[1::2]:
        path.write_text("altered")
    second = make("backtest/b")
    assert len(later) == 25
    assert pd.read_csv(first / "all_drives.csv")["p10"].nunique() > 1  # the model did learn something
    assert {f.name: f.read_bytes() for f in first.iterdir()} == {
        f.name: f.read_bytes() for f in second.iterdir()}


def test_other_settings_can_be_passed_in(data):
    other = {w: ("other", ledger.candidates()["lightgbm 15 leaves"]) for w in ledger.WINDOWS}
    folder = ledger.FORECASTS / "other"
    ledger.make(DAY, DAY, folder, other)
    windows = json.loads((folder / "forecast.json").read_text())["windows"]
    assert {info["model"] for info in windows.values()} == {"other"}
    assert "[num_leaves: 15]" in (folder / "model_10.txt").read_text()


def test_challengers_train_only_on_windows_closed_by_the_comparison_date(data, monkeypatch):
    end, asked = START + timedelta(85), []
    monkeypatch.setattr(quarterly, "DATA", data)
    monkeypatch.setattr(quarterly, "days_of", lambda name: [end])
    monkeypatch.setattr(quarterly.judge, "__defaults__", (20,))
    monkeypatch.setattr(quarterly, "training_days", lambda last, first: asked.append(last)
                        or dataset.training_days(last, first))
    listed = {10: quarterly.CHALLENGERS[90], 20: quarterly.CHALLENGERS[182]}
    monkeypatch.setattr(quarterly, "CHALLENGERS", listed)
    log = quarterly.challenge("Q1_2025", [])
    assert [(r["window"], r["evaluation_date"], r["challenger"], r["decision"]) for r in log] == [
        (w, str(end - timedelta(w)), name, "rejected") for w in listed for name in listed[w]]
    assert asked == [end - timedelta(20), end - timedelta(40)]


def test_a_forecast_says_what_it_is(data):
    backtest = json.loads((make() / "forecast.json").read_text())
    live_folder = make("live")
    live = json.loads((live_folder / "forecast.json").read_text())
    assert backtest["kind"] == "BACKTEST" and "published" not in backtest
    assert backtest["simulated_publishing_date"] == live["published"] == str(DAY + timedelta(5))
    assert live["kind"] == "LIVE" and "before the results" in live["statement"]
    assert live["scoring_rule"]["sha256"] == ledger.sha256(ledger.RULE)
    info = live["windows"]["10"]
    assert info["model"] == "lightgbm 7 leaves" and len(info["model_sha256"]) == 64
    assert info["training_failed_drives"] <= info["training_failure_rows"]
    live_folder.rename(ledger.FORECASTS / "backtest" / "live")
    with pytest.raises(ValueError, match="LIVE"):
        ledger.score(ledger.FORECASTS / "backtest" / "live")


def test_missing_days(data):
    folder = make()
    whole = ledger.score(folder)["windows"]
    assert whole["10"]["status"] == whole["20"]["status"] == "SCORED"
    assert whole["10"]["missing_days"] == []
    gaps = [str(DAY + timedelta(d)) for d in (11, 12, 13, 14)]  # only in the 20-day window
    for day in gaps[:3]:
        (data / f"{day}.parquet").unlink()
    assert ledger.score(folder)["windows"]["20"]["missing_days"] == gaps[:3]
    (data / f"{gaps[3]}.parquet").unlink()
    result = ledger.score(folder)["windows"]
    assert result["10"] == whole["10"]
    assert result["20"]["status"] == "ERROR" and "4 daily files" in result["20"]["error"]


def test_a_missing_closing_day_is_an_error(data):
    folder = make()
    (data / f"{DAY + timedelta(20)}.parquet").unlink()
    assert ledger.score(folder)["windows"]["20"]["status"] == "ERROR"
    for path in data.glob("*.parquet"):  # also when it is the last day of the data
        if path.stem > str(DAY + timedelta(19)):
            path.unlink()
    assert ledger.score(folder)["windows"]["20"]["status"] == "ERROR"


def test_one_bad_forecast_does_not_stop_the_others(data):
    (make("backtest/a") / "all_drives.csv").write_text("changed")
    make("backtest/b")
    with pytest.raises(SystemExit) as stop:
        ledger.score_all()
    assert stop.value.code not in (0, None)
    bad, good = json.loads(ledger.SCORES.read_text())
    assert bad["folder"] == "backtest/a" and bad["status"] == "ERROR"
    assert good["windows"]["10"]["status"] == "SCORED"


@pytest.mark.parametrize("sums", ["", "all but one"])
def test_checksums_must_cover_every_file(tmp_path, sums):
    (tmp_path / "forecast.json").write_text("{}")
    ledger.write_sums(tmp_path)
    ledger.verify(tmp_path)
    if sums:
        (tmp_path / "extra").write_text("not listed")
    else:
        (tmp_path / "SHA256SUMS").write_text("")
    with pytest.raises(ValueError, match="every file"):
        ledger.verify(tmp_path)


def test_an_open_window_is_pending_and_a_changed_file_is_refused(tmp_path, monkeypatch):
    folder = tmp_path / "forecasts" / "2026-03-31"
    folder.mkdir(parents=True)
    (tmp_path / "data").mkdir()
    (tmp_path / "data" / "2026-03-31.parquet").touch()
    monkeypatch.setattr(ledger, "DATA", tmp_path / "data")
    (folder / "forecast.json").write_text(json.dumps(
        {"kind": "LIVE", "statement": "", "data_cutoff": str(CUTOFF), "published": "2026-06-26",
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


def test_baseline_ties_follow_the_serial_number(monkeypatch):
    monkeypatch.setattr(ledger, "K", 2)
    lists = ledger.baseline_lists(pd.DataFrame(0.0, index=list("abc"), columns=ledger.FEATURES))
    assert lists == {"warning rule": ["c", "b"], "30-day change in SMART 187": ["a", "b"]}


def test_baseline_lists_rank_the_worst_first(monkeypatch):
    monkeypatch.setattr(ledger, "K", 2)
    x = pd.DataFrame(0.0, index=list("abc"), columns=ledger.FEATURES)
    x.loc["b", "smart_187_raw_change_30"], x.loc["c", "smart_197_raw"] = 5, 1
    x.loc["a", "smart_187_raw_change_30"] = np.nan
    lists = ledger.baseline_lists(x)
    assert lists["30-day change in SMART 187"] == ["b", "a"] and lists["warning rule"][0] == "c"


def test_each_challenger_is_fitted_with_its_own_settings(data, monkeypatch):
    class Named(Fleet):
        def __init__(self, name):
            self.name = name

        def probability(self, x):
            return np.full(len(x), self.name)

    compared = []
    listed = {10: quarterly.CHALLENGERS[90], 20: quarterly.CHALLENGERS[182]}
    settings = {name: Named(name) for name in quarterly.all_settings()}
    monkeypatch.setattr(quarterly, "DATA", data)
    monkeypatch.setattr(quarterly, "days_of", lambda name: [START + timedelta(85)])
    monkeypatch.setattr(quarterly, "CHALLENGERS", listed)
    monkeypatch.setattr(quarterly, "all_settings", lambda: settings)
    monkeypatch.setattr(quarterly, "judge", lambda y, p, *rest: compared.append(p) or [])
    quarterly.challenge("Q1_2025", [])
    assert [list(p) for p in compared] == [["lightgbm 7 leaves", *listed[w]] for w in listed]
    assert all(set(values) == {name} for p in compared for name, values in p.items())

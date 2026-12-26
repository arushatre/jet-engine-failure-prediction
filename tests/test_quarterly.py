import json
from datetime import date
from functools import partial

import lightgbm
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from drives import ledger, quarterly, search
from drives.dataset import COUNTERS, LEVELS, MODEL

QUARTER = "Q4_2026"


def write_day(folder, day, serials=("a", "b"), drop=None, empty=None):
    n = len(serials)
    values = {"date": [day] * n, "serial_number": list(serials), "model": [MODEL] * n,
              "failure": [0] * n}
    values |= {name: [None if name == empty else 1] * n for name in quarterly.SCHEMA.names[4:]}
    table = pa.table(values, schema=quarterly.SCHEMA)
    pq.write_table(table.drop_columns([drop]) if drop else table, folder / f"{day}.parquet")


def write_quarter(folder, name=QUARTER):
    for day in quarterly.days_of(name):
        write_day(folder, day)


@pytest.fixture
def world(tmp_path, monkeypatch):
    """A repo and a data folder in tmp. Downloads and model fitting are replaced."""
    data, results, forecasts = (tmp_path / name for name in ("data", "results", "forecasts"))
    for folder in (data, results, forecasts):
        folder.mkdir()
    public, made = {QUARTER}, []
    monkeypatch.setattr(quarterly, "DATA", data)
    monkeypatch.setattr(quarterly, "RESULTS", results)
    monkeypatch.setattr(quarterly, "REVIEW", tmp_path / "review")
    monkeypatch.setattr(ledger, "DATA", data)
    monkeypatch.setattr(ledger, "FORECASTS", forecasts)
    monkeypatch.setattr(ledger, "SCORES", results / "ledger.json")
    monkeypatch.setattr(quarterly.source, "is_public", lambda name: name in public)
    monkeypatch.setattr(quarterly, "fetch", lambda name: write_quarter(data, name))
    monkeypatch.setattr(quarterly, "drift", lambda name: {"quarter": name})
    monkeypatch.setattr(quarterly, "challenge", lambda name, log: [{"quarter": name, "window": 90}])
    monkeypatch.setattr(quarterly, "forecast", lambda *args: made.append(args))
    return tmp_path, public, made


def snapshot(root):
    return {str(p.relative_to(root)): p.read_bytes() for p in root.rglob("*") if p.is_file()}


def test_no_new_quarter_changes_nothing(world):
    root, public, made = world
    public.clear()
    assert quarterly.run(date(2026, 12, 26)) is False
    assert snapshot(root) == {} and made == []


def test_a_quarter_that_never_appears_is_an_error(world):
    world[1].clear()
    with pytest.raises(ValueError, match="very late"):
        quarterly.run(date(2027, 6, 1))


def test_a_second_run_changes_nothing(world):
    root, _, made = world
    assert quarterly.run(date(2027, 2, 10)) is True
    before = snapshot(root)
    assert quarterly.run(date(2027, 2, 17)) is False
    assert snapshot(root) == before
    assert [args[:2] for args in made] == [(date(2026, 12, 31), date(2027, 2, 10))]


def test_a_failed_forecast_does_not_mark_the_quarter_as_done(world, monkeypatch):
    def fail(*args):
        raise OSError("disk full")
    monkeypatch.setattr(quarterly, "forecast", fail)
    with pytest.raises(OSError):
        quarterly.run(date(2027, 2, 10))
    assert not (world[0] / "results" / "challengers.json").exists()


def test_the_next_forecast_uses_promoted_settings_and_goes_to_review(tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr(ledger, "make", lambda *args: calls.append(args))
    monkeypatch.setattr(quarterly, "REVIEW", tmp_path)
    better = "lightgbm 15 leaves, running totals off"
    log = [{"window": 90, "decision": "promoted", "challenger": better}]
    quarterly.forecast(date(2026, 12, 31), date(2027, 2, 10), log)
    (_, _, folder, chosen), = calls
    assert folder == tmp_path / "2026-12-31"
    assert chosen[90][0] == better and chosen[90][1].model.feature_contri.count(0) == 7
    assert chosen[182][0] == ledger.frozen_settings()[182]


def test_switched_off_features_are_never_used():
    rng = np.random.default_rng(0)
    x = pd.DataFrame(rng.random((3000, len(quarterly.FEATURES))), columns=quarterly.FEATURES)
    y = (x[quarterly.RUNNING_TOTALS[0]] + x["smart_187_raw"] > 1.2).astype(int)
    (settings,) = quarterly.CHALLENGERS[90].values()

    def splits(**settings):
        model = lightgbm.LGBMClassifier(**quarterly.LIGHTGBM | settings).fit(x, y)
        return pd.Series(model.feature_importances_, quarterly.FEATURES)

    assert splits(num_leaves=15)[quarterly.RUNNING_TOTALS[0]] > 0
    used = splits(**settings)
    assert used[quarterly.RUNNING_TOTALS].sum() == 0 and used["smart_187_raw"] > 0


def test_no_live_forecast_when_the_following_quarter_is_already_public(world):
    _, public, made = world
    public.add("Q1_2027")
    assert quarterly.run(date(2027, 6, 1)) is True
    assert made == []


def test_open_windows_stay_pending(world):
    root = world[0]
    folder = root / "forecasts" / "2026-09-30"
    folder.mkdir()
    (folder / "forecast.json").write_text(json.dumps(
        {"kind": "LIVE", "statement": "", "data_cutoff": "2026-09-30", "published": "2026-12-26",
         "windows": {"182": {"closes": "2027-03-31"}}}))
    (folder / "all_drives.csv").write_text("serial_number,p182\na,0.1\n")
    ledger.write_sums(folder)
    quarterly.run(date(2027, 2, 10))
    scores = json.loads((root / "results" / "ledger.json").read_text())
    assert scores[0]["windows"]["182"]["status"] == "PENDING"


@pytest.mark.parametrize("damage, message", [
    ({"drop": "smart_5_raw"}, "columns"),
    ({"serials": ("a", "a")}, "twice"),
    ({"empty": "smart_187_raw"}, "no values"),
    ({"serials": ()}, "no rows"),
])
def test_a_bad_quarter_is_refused(tmp_path, damage, message):
    write_quarter(tmp_path)
    day = quarterly.days_of(QUARTER)[5]
    write_day(tmp_path, day, **damage)
    with pytest.raises(ValueError, match=message):
        quarterly.validate(QUARTER, tmp_path)
    assert not (tmp_path / f"{day}.parquet").exists()  # the next run downloads it again


def test_a_good_quarter_is_accepted_and_a_refused_one_records_nothing(world, monkeypatch):
    root = world[0]
    write_quarter(root / "data")
    assert quarterly.validate(QUARTER, root / "data") == []
    monkeypatch.setattr(quarterly, "fetch", lambda name: None)
    write_day(root / "data", date(2026, 11, 1), empty="smart_187_raw")
    with pytest.raises(ValueError):
        quarterly.run(date(2027, 2, 10))
    assert list((root / "results").iterdir()) == []


def test_a_missing_day_stops_training_but_not_scoring(world, monkeypatch):
    root, _, made = world
    write_quarter(root / "data")
    monkeypatch.setattr(quarterly, "fetch", lambda name: None)
    (root / "data" / "2026-11-01.parquet").unlink()
    with pytest.raises(ValueError, match="missing days: 2026-11-01"):
        quarterly.run(date(2027, 2, 10))
    assert [p.name for p in (root / "results").iterdir()] == ["ledger.json"] and made == []


def closed_later(root):
    """A live forecast whose 182-day window needs both quarters after its cutoff."""
    folder = root / "forecasts" / "2026-09-30"
    folder.mkdir()
    (folder / "forecast.json").write_text(json.dumps(
        {"kind": "LIVE", "statement": "", "data_cutoff": "2026-09-30", "published": "2026-12-26",
         "windows": {"182": {"closes": "2027-03-31"}}}))
    (folder / "all_drives.csv").write_text("serial_number,p182\na,0.1\n")
    ledger.write_sums(folder)


def two_quarters(world, monkeypatch, **damage):
    """Q4 2026 lacks a day and Q1 2027 is public too, with `damage` done to one of its days."""
    root, public, made = world
    public.add("Q1_2027")

    def fetch(name):
        write_quarter(root / "data", name)
        (root / "data" / "2026-11-01.parquet").unlink(missing_ok=True)
        if damage and name == "Q1_2027":
            write_day(root / "data", date(2027, 2, 1), **damage)

    monkeypatch.setattr(quarterly, "fetch", fetch)
    monkeypatch.setattr(ledger, "outcomes", partial(ledger.outcomes, folder=root / "data"))
    monkeypatch.setattr(ledger, "score_window", lambda *args: {"status": "SCORED"})
    closed_later(root)
    return root, made


def test_a_gap_in_one_quarter_does_not_stop_scoring_with_the_next(world, monkeypatch):
    root, made = two_quarters(world, monkeypatch)
    for today in (date(2027, 5, 10), date(2027, 5, 17)):  # the second run changes nothing
        with pytest.raises(ValueError, match="Q4_2026 has missing days: 2026-11-01"):
            quarterly.run(today)
        window = json.loads((root / "results" / "ledger.json").read_text())[0]["windows"]["182"]
        assert (window["status"], window["missing_days"]) == ("SCORED", ["2026-11-01"])
        assert [p.name for p in (root / "results").iterdir()] == ["ledger.json"] and made == []


def test_a_bad_second_quarter_is_not_scored(world, monkeypatch):
    root, made = two_quarters(world, monkeypatch, serials=("a", "a"))
    with pytest.raises(ValueError, match="twice"):
        quarterly.run(date(2027, 5, 10))
    assert list((root / "results").iterdir()) == [] and made == []


def test_waiting_quarters_are_trained_one_run_at_a_time_in_order(world):
    root, public, _ = world
    public.add("Q1_2027")
    for expected in (["Q4_2026"], ["Q4_2026", "Q1_2027"]):
        assert quarterly.run(date(2027, 5, 10)) is True
        log = json.loads((root / "results" / "challengers.json").read_text())
        assert [row["quarter"] for row in log] == expected
    assert quarterly.run(date(2027, 5, 10)) is False


def synthetic():
    rng = np.random.default_rng(0)
    y = (rng.random(2000) < 0.1).astype(float)
    weak = y + rng.normal(0, 2, len(y))
    strong = y + rng.normal(0, 0.3, len(y))
    squash = {"current": weak, "better": strong, "same": weak.copy(), "worse": rng.random(len(y))}
    return y, {name: 1 / (1 + np.exp(-s)) for name, s in squash.items()}


def test_only_a_clearly_better_challenger_is_promoted():
    y, p = synthetic()
    rows = quarterly.judge(y, p, "current", date(2026, 10, 2), draws=200)
    assert {r["challenger"]: r["decision"] for r in rows} == {
        "better": "promoted", "same": "rejected", "worse": "rejected"}
    assert rows[0]["difference_95"][0] > 0


def test_data_that_was_public_cannot_promote():
    y, p = synthetic()
    rows = quarterly.judge(y, p, "current", date(2026, 7, 2), draws=200)
    assert {r["decision"] for r in rows} == {"rejected"}
    assert "public" in rows[0]["reason"]


def test_current_settings_are_the_last_promoted(monkeypatch):
    log = [{"window": 90, "decision": "promoted", "challenger": "31 leaves"},
           {"window": 90, "decision": "rejected", "challenger": "x"}]
    frozen = quarterly.current_settings([])
    assert quarterly.current_settings(log) == frozen | {90: "31 leaves"}


def test_the_challengers_are_what_the_search_kept():
    kept = json.loads(search.LOG.read_text())["kept"]
    assert kept == {"90": "running totals off", "182": None}
    (name, _), = quarterly.CHALLENGERS[90].items()
    listed = quarterly.all_settings()[name].model.get_params()
    assert listed == search.model_for(90, kept["90"]).model.get_params()
    assert len(quarterly.CHALLENGERS[182]) == 3
    assert quarterly.PUBLIC_WHEN_LISTED == date(2026, 9, 30)


def test_drift_is_zero_for_the_same_data_and_large_for_a_shift():
    x = np.r_[np.zeros(900), np.arange(100.0)]
    assert quarterly.psi(x, x) == pytest.approx(0)
    assert quarterly.psi(x, x + 1) > 0.2
    assert quarterly.psi(x, np.full(100, np.nan)) > 0.2


def test_every_needed_column_is_extracted():
    assert set(LEVELS + COUNTERS) <= set(quarterly.SCHEMA.names)


def test_a_gain_that_could_be_chance_is_not_promoted():
    y, p = synthetic()
    slight = p["current"] + 0.04 * y + np.random.default_rng(1).normal(0, 0.1, len(y))
    (row,) = quarterly.judge(y, {"current": p["current"], "slight": slight}, "current",
                             date(2026, 10, 2), draws=200)
    assert row["difference"] > 0 > row["difference_95"][0]
    assert row["decision"] == "rejected"

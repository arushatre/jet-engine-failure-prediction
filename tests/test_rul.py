"""Tests for the target, leakage, splits, metrics and alerts, on small synthetic engines."""
import io
import json

import numpy as np
import pandas as pd
import pytest

import run
from rul import data
from rul.data import COLUMNS, SENSORS, add_rul
from rul.features import build_features, informative_sensors
from rul.metrics import (
    alert_report,
    choose_cutoff,
    engine_intervals,
    nasa_score,
    range_margin,
    range_report,
    recall_by_rul,
    recall_interval,
    regression_report,
    rmse,
    widen,
)
from rul.models import (
    CUTS_PER_ENGINE,
    FOLDS,
    MIN_HISTORY,
    Config,
    engine_folds,
    fit_predict,
    out_of_fold,
    random_cuts,
)

CONFIG = Config(window=5, slope=True, cycle=True)


@pytest.fixture
def engines():
    rng = np.random.default_rng(0)
    frames = []
    for unit in range(1, 11):
        life = 60 + 5 * unit
        frame = pd.DataFrame(rng.normal(size=(life, len(COLUMNS))), columns=COLUMNS)
        frame["unit"], frame["cycle"] = unit, np.arange(1, life + 1)
        frame["s2"] += frame["cycle"] / 10
        frame["s1"] = 7.0
        frame["s6"] = np.where(frame["cycle"] == 3, 21.60, 21.61)
        frames.append(frame)
    return add_rul(pd.concat(frames, ignore_index=True))


def test_target_counts_down_to_zero_per_engine(engines):
    first = engines[engines["unit"] == 1]["RUL"]
    assert first.iloc[0] == 64
    assert (engines.groupby("unit")["RUL"].last() == 0).all()
    assert (first.diff().dropna() == -1).all()


def test_near_constant_sensors_are_dropped(engines):
    assert set(SENSORS) - set(informative_sensors(engines)) == {"s1", "s6"}


def test_feature_values_match_hand_calculation(engines):
    features = build_features(engines, ["s2"], CONFIG)
    rows = engines[engines["unit"] == 2].index[10:15]
    window = engines.loc[rows]
    actual = features.loc[rows[-1]]
    assert actual["s2_mean"] == pytest.approx(window["s2"].mean())
    assert actual["s2_std"] == pytest.approx(window["s2"].std())
    assert actual["s2_slope"] == pytest.approx(np.polyfit(window["cycle"], window["s2"], 1)[0])


def test_features_ignore_future_cycles_and_other_engines(engines):
    sensors = informative_sensors(engines)
    full = build_features(engines, sensors, CONFIG)
    cut = engines[(engines["unit"] == 4) & (engines["cycle"] <= 40)]
    pd.testing.assert_frame_equal(build_features(cut, sensors, CONFIG), full.loc[cut.index])


def test_folds_keep_engines_whole_and_cover_all_rows(engines):
    folds = engine_folds(engines)
    assert (folds.groupby(engines["unit"]).nunique() == 1).all()
    assert set(folds) == set(range(FOLDS))


def test_random_cuts_have_history_and_precede_failure(engines):
    cuts = engines.loc[random_cuts(engines)]
    assert (cuts.groupby("unit").size() == CUTS_PER_ENGINE).all()
    assert cuts["cycle"].min() >= MIN_HISTORY
    assert cuts["RUL"].min() >= 1


@pytest.mark.parametrize("name", ["mean", "linear", "random_forest", "lightgbm",
                                  "lightgbm_low"])
def test_held_out_target_never_reaches_the_model(engines, name):
    train, held_out = engines[engines["unit"] <= 8], engines[engines["unit"] > 8]
    predicted = fit_predict(name, train, held_out.drop(columns="RUL"), CONFIG)
    assert predicted.between(0, 125).all()
    pd.testing.assert_series_equal(predicted, fit_predict(name, train, held_out, CONFIG))


def test_out_of_fold_trains_without_the_held_out_engines(engines):
    folds = engine_folds(engines)
    expected = fit_predict("linear", engines[folds != 0], engines[folds == 0], CONFIG)
    actual = out_of_fold("linear", engines, folds, CONFIG)
    pd.testing.assert_series_equal(actual[folds == 0], expected)
    assert actual.index.equals(engines.index)


def test_regression_metrics():
    report = regression_report(pd.Series([200, 10]), pd.Series([125, 14]))
    assert report["rmse_capped"] == pytest.approx(np.sqrt(16 / 2))
    assert report["rmse_raw"] == pytest.approx(np.sqrt((75**2 + 16) / 2))
    assert nasa_score([50, 50], [60, 37]) == pytest.approx(2 * (np.e - 1))


def test_alert_counts_use_strict_boundaries():
    true = pd.Series([5, 29, 30, 80])
    predicted = pd.Series([10, 30, 29.9, 100])
    report = alert_report(true, predicted, 30)
    assert (report["caught"], report["missed"], report["false_alarms"]) == (1, 1, 1)
    assert report["precision"] == report["recall"] == 0.5
    assert report["lowest_rul_missed"] == 29


@pytest.mark.parametrize("tenth, ninth, cutoff", [(99, 20, 30), (99, 36.5, 37), (99, 80, 45)])
def test_cutoff_is_the_lowest_reaching_90_percent_up_to_45(tenth, ninth, cutoff):
    predicted = pd.Series([10.0] * 8 + [ninth, tenth, 0.0])
    true = pd.Series([15] * 10 + [100])
    assert choose_cutoff(true, predicted) == cutoff


def test_recall_interval_resamples_whole_engines():
    units = pd.Series([1, 1, 2, 2, 2])
    true = pd.Series([5, 6, 5, 6, 90])
    caught_only_engine_1 = pd.Series([10, 10, 50, 50, 10])
    assert recall_interval(units, true, caught_only_engine_1, 30) == [0, 1]
    assert recall_interval(units, true, pd.Series([10] * 5), 30) == [1, 1]


def test_scoring_uses_the_last_row_of_each_test_engine(engines, monkeypatch, tmp_path):
    truth = pd.Series([10, 40, 20], index=pd.RangeIndex(1, 4, name="unit"))
    test = engines[engines["unit"] <= 3]
    test = test[test["RUL"] >= test["unit"].map(truth)].drop(columns="RUL")
    monkeypatch.setattr(run, "load_test", lambda: (test, truth))
    monkeypatch.setattr(run, "RESULTS", tmp_path)
    monkeypatch.setattr(run, "SITE", tmp_path)
    report = run.score_test(engines, cutoff=30, margin=0)
    last_rows = [test[test["unit"] == unit].index[-1] for unit in (1, 2, 3)]
    predicted = fit_predict("linear", engines, test, run.FINAL)[last_rows]
    assert report["models"]["linear"]["rmse_raw"] == pytest.approx(rmse(truth, predicted))
    assert report["at_risk_engines"] == 2


def test_download_retries_and_rejects_a_bad_archive(monkeypatch, tmp_path):
    responses = [TimeoutError(), io.BytesIO(b"not the archive")]

    def urlopen(url, timeout):
        response = responses.pop(0)
        if isinstance(response, Exception):
            raise response
        return response

    monkeypatch.setattr(data.urllib.request, "urlopen", urlopen)
    monkeypatch.setattr(data, "RAW", tmp_path / "raw")
    with pytest.raises(ValueError, match="checksum"):
        data.fetch()
    assert not responses and not (tmp_path / "raw").exists()


def test_quantile_models_give_an_ordered_range(engines):
    train, held_out = engines[engines["unit"] <= 8], engines[engines["unit"] > 8]
    low, high = (fit_predict(name, train, held_out, CONFIG)
                 for name in ("lightgbm_low", "lightgbm_high"))
    assert low.mean() < high.mean()


def test_early_warning_keeps_every_standard_alert():
    predictions = {"lightgbm_low": pd.Series([20, 35, 50]), "lightgbm": pd.Series([40, 25, 60])}
    assert run.early_warning(predictions).tolist() == [20, 25, 50]


def test_range_and_band_reports():
    true = pd.Series([2, 27, 28, 200])
    assert range_report(true, pd.Series([0, 30, 20, 100]), pd.Series([4, 40, 30, 125])) == {
        "coverage": 0.75, "mean_width": 12.25}
    bands = recall_by_rul(true, pd.Series([1, 29, 31, 5]), 30)
    assert bands["0-4"] == 1 and bands["25-29"] == 0.5


def test_engine_intervals_bracket_the_estimate():
    true = pd.Series([10, 20, 100, 200])
    assert engine_intervals(true, pd.Series([13, 23, 103, 122]), 30) == {
        "rmse_capped": pytest.approx([3, 3]), "recall": [1, 1]}


def test_margin_widens_the_range_to_cover_80_percent():
    true = pd.Series([10, 20, 30, 40, 50, 60])
    low, high = true + pd.Series([1, 2, 3, 4, 5, 6]), true + 10
    assert range_margin(true, low, high) == 5
    assert range_report(true, *widen(low, high, 5))["coverage"] == pytest.approx(5 / 6)


def test_high_end_still_learns_when_many_rows_sit_at_the_cap(engines):
    lives = engines.groupby("unit")["RUL"].transform("max")
    capped = engines.assign(RUL=engines["RUL"].where(engines["RUL"] < lives / 2, 125))
    assert fit_predict("lightgbm_high", capped, capped, CONFIG).min() < 100


def test_web_page_data_matches_the_published_results():
    published = json.loads((run.RESULTS / "test.json").read_text())
    engines = pd.read_json(run.SITE / "engines.json").set_index("unit")
    true, page = engines["true"], (run.SITE / "index.html").read_text()
    assert alert_report(true, engines["predicted"], 30) == published["alerts"][0]
    assert alert_report(true, engines["warning"], 30) == published["early_warning"]
    assert range_report(true, engines["low"], engines["high"])["coverage"] == (
        published["range"]["coverage"])
    error = published["models"]["lightgbm"]["rmse_capped"]
    assert rmse(true.clip(upper=125), engines["predicted"]) == pytest.approx(error, abs=0.01)
    for stat in (f"{error:.1f}", "22 of 25", "25 of 25"):
        assert f"<b>{stat}" in page.replace("&nbsp;", " ")


def test_the_archive_is_downloaded_once_and_kept(monkeypatch, tmp_path):
    downloads = [b"zip"]
    monkeypatch.setattr(data, "_download", downloads.pop)
    monkeypatch.setattr(data, "SHA256", data.hashlib.sha256(b"zip").hexdigest())
    monkeypatch.setattr(data, "RAW", tmp_path / "raw")
    assert data.archive() == data.archive() == b"zip"

"""Synthetic engines only: five sensors that wear together, each with its own noise."""
import json
from itertools import combinations

import numpy as np
import pandas as pd
import pytest

import trust_eval
from rul import trust
from rul.data import COLUMNS, SENSORS, add_rul
from rul.features import build_features
from rul.models import Config
from rul.trust import CAUTION, DONT_TRUST, TRUST, Detector

WEAR = {"s2": 4, "s3": -3, "s4": 5, "s7": -4, "s11": 3}
UNITS = np.arange(1, 9), np.arange(9, 13), np.arange(13, 16)  # fit, tune, evaluation


def fleet(units, shift=0.0):
    frames = []
    for unit in units:
        rng = np.random.default_rng(unit)
        cycles = np.arange(1, rng.integers(150, 200))
        wear = (cycles / cycles[-1]) ** 3
        frames.append(pd.DataFrame({c: 1.0 for c in COLUMNS}, index=cycles).assign(
            unit=unit, cycle=cycles, **{s: np.round(100 + k * wear + rng.normal(
                size=len(cycles)) + shift, 2) for s, k in WEAR.items()}))
    return add_rul(pd.concat(frames, ignore_index=True))


@pytest.fixture(scope="module")
def trained():
    fit, tune = fleet(UNITS[0]), fleet(UNITS[1])
    detector, baseline, healthy = trust_eval.prepare(fit)
    scores = trust_eval.first_scores(detector, tune, baseline.scale, healthy)
    limits = trust_eval.choose_limits(*scores, [*trust_eval.CHECKS, "unfamiliar"])["limits"]
    return detector.with_limits(limits), baseline, healthy


@pytest.fixture
def quick_models(monkeypatch):
    monkeypatch.setattr(trust_eval, "FINAL", Config(window=30, slope=True, cycle=True,
                                                    lightgbm={"n_estimators": 5}))


def test_future_readings_change_nothing(trained):
    detector, engine = trained[0], fleet([20])
    changed = engine.copy()
    changed.loc[100:, "s2"] += 50
    changed.loc[110:, "s3"] = np.nan
    before, after = detector.check(engine), detector.check(changed)
    alone = detector.check(engine[:100])
    for part in ("state", "rank", "cause"):
        np.testing.assert_array_equal(getattr(before, part)[:100], getattr(after, part)[:100])
        np.testing.assert_array_equal(getattr(before, part)[:100], getattr(alone, part))
    features = [detector.repaired_features(df, verdict, Config(window=30, slope=True))[:100]
                for df, verdict in ((engine, before), (changed, after))]
    pd.testing.assert_frame_equal(*features)


def test_a_wearing_engine_is_not_flagged(trained):
    state = trained[0].check(fleet([20, 21, 22, 23])).state
    seen = fleet([20, 21, 22, 23])["cycle"].to_numpy()
    assert (state[seen < 30] == CAUTION).all()  # short history
    assert (state[seen >= 30] != TRUST).mean() < 0.02


@pytest.mark.parametrize("fault", [
    {"kind": "frozen"}, {"kind": "noise", "size": 8}, {"kind": "offset", "size": 8},
    {"kind": "offset", "size": -8}, {"kind": "drift", "size": 12, "over": 20},
    {"kind": "missing"}, {"kind": "one in three"}], ids=lambda f: f"{f['kind']} {f.get('size', '')}")
def test_every_large_fault_is_noticed_and_named(trained, fault):
    detector, baseline, healthy = trained
    df, runs = trust_eval.inject(fleet([20, 21]), fault, detector.sensors, baseline.scale, healthy)
    verdict = detector.check(df)
    for run, wrong in runs["wrong"].items():
        window = ((df["unit"] == run) & df["since"].between(1, trust_eval.WITHIN)).to_numpy()
        named = verdict.rank[window, detector.sensors.index(wrong[0])] == 1
        assert named.any()
        assert (verdict.state[window][named] != TRUST).all()


def test_a_gap_is_missing_not_frozen(trained):
    detector, engine = trained[0], fleet([20])
    engine.loc[60:90, "s4"] = np.nan
    verdict = detector.check(engine)
    assert verdict.state[70] == CAUTION
    assert [(r["sensor"], r["problem"]) for r in verdict.reasons(70)] == [("s4", "missing")]
    engine.loc[75, ["s2", "s3"]] = np.nan
    assert detector.check(engine).state[75] == DONT_TRUST


def test_a_very_different_engine_gets_no_answer(trained):
    assert (trained[0].check(fleet([20], shift=30)).state[30:] == DONT_TRUST).all()


def test_estimates_replace_only_hidden_readings(trained):
    detector, engine = trained[0], fleet([20])
    broken = engine.copy()
    broken["s2"] = 500.0
    hidden = np.zeros((len(engine), len(detector.sensors)), bool)
    hidden[:, detector.sensors.index("s2")] = True
    estimated = detector.estimate(broken, hidden)
    assert (estimated["s2"] - engine["s2"]).abs().mean() < 2
    np.testing.assert_allclose(estimated["s3"], engine["s3"])


def test_many_missing_pairs_are_repaired_one_by_one_but_built_at_once(trained, monkeypatch):
    detector, engine, config = trained[0], fleet([20]), Config(window=30, slope=True, cycle=True)
    rows = {40 + 10 * k: list(pair) for k, pair in enumerate(combinations(detector.sensors, 2))}
    for row, pair in rows.items():
        engine.loc[row, pair] = np.nan
    calls = []
    monkeypatch.setattr(trust, "build_features",
                        lambda *args: calls.append(1) or build_features(*args))
    verdict = detector.check(engine)
    features = detector.repaired_features(engine, verdict, config)
    assert len(calls) == 2  # it was once per pair, which let one request take seconds
    for row, pair in rows.items():
        hidden = np.tile(verdict.rank[row] > 0, (len(engine), 1))
        alone = build_features(detector.estimate(engine, hidden), detector.sensors, config)
        suspects = [c for c in alone if c.split("_")[0] in pair]
        assert features.loc[row, suspects].tolist() == alone.loc[row, suspects].tolist()


def test_json_round_trip(trained):
    detector, engine = trained[0], fleet([20])
    engine.loc[100:, "s2"] += 6
    copy = Detector.from_json(detector.to_json())
    one, two = detector.check(engine), copy.check(engine)
    np.testing.assert_array_equal(one.state, two.state)
    np.testing.assert_array_equal(one.rank, two.rank)


def test_the_split_keeps_engines_apart():
    parts = trust_eval.split(pd.Series(np.repeat(np.arange(1, 101), 3)))
    assert [len(p) for p in parts] == [50, 20, 30]
    assert len(np.unique(np.concatenate(parts))) == 100


def test_evaluation_engines_never_reach_fitting_or_tuning(quick_models):
    clean = fleet(np.concatenate(UNITS))
    spoiled = clean.copy()
    spoiled.loc[spoiled["unit"].isin(UNITS[2]), SENSORS] = 1e6
    reports = [trust_eval.tune(df, *UNITS[:2]) for df in (clean, spoiled)]
    assert json.dumps(reports[0]) == json.dumps(reports[1])


def test_opening_uses_the_saved_limits_and_the_right_engines(quick_models, monkeypatch, trained):
    fitted_on, fit_models = [], trust_eval.fit_models

    def spy(train):
        fitted_on.extend(train["unit"].unique())
        return fit_models(train)

    monkeypatch.setattr(trust_eval, "fit_models", spy)
    monkeypatch.setattr(trust_eval, "load_unfamiliar", lambda name: fleet([30, 31], shift=30))
    frozen = {"limits": trained[0].limits, "baseline_margin": 0.0}
    report = trust_eval.open_evaluation(fleet(np.concatenate(UNITS)), UNITS, frozen)
    assert set(fitted_on) == {*UNITS[0], *UNITS[1]}
    assert report["engines"] == len(UNITS[2])
    assert len(report["faults"]) == 22
    assert report["unfamiliar"]["FD002"]["detector"]["refused"] == 1
    json.dumps(report, allow_nan=False)

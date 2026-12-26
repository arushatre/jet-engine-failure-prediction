import re
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from drives import search
from drives.dataset import FEATURES

PLAN = (Path(__file__).parents[1] / "docs" / "CHALLENGER_PLAN.md").read_text()


def test_the_folds_are_the_planned_ones():
    planned = re.findall(r"^\| (\d+) days \| (\S+) \| (\S+) \| (\S+) \| (\d+) \|$", PLAN, re.MULTILINE)
    assert planned == [(str(w), str(day), str(end), str(days[-1]), str(len(days)))
                       for w in search.QUARTERS for day, end, days in search.folds(w)]


def test_each_change_starts_from_the_frozen_settings():
    for window, leaves in ((90, 15), (182, 7)):
        base = search.model_for(window, search.BASELINE).model.get_params()
        assert base["num_leaves"] == leaves and len(search.CHANGES) == 8
        for name, change in search.CHANGES.items():
            assert search.model_for(window, name).model.get_params() == base | change
    pair = search.model_for(90, "running totals off + extra_trees").model.get_params()
    off = {f for f, gain in zip(FEATURES, pair["feature_contri"], strict=True) if gain == 0}
    assert pair["extra_trees"] and off == {f"smart_{n}_raw" for n in (9, 12, 192, 193, 240, 241, 242)}
    rising = search.CHANGES["risk never falls as errors rise"]["monotone_constraints"]
    assert sum(rising) == 12  # four counters, each with two changes


def result(change, difference, low, brier=0.01, status="finished"):
    return {"change": change, "difference": difference, "difference_95": [low, 1], "brier": brier,
            "status": status}


BASE = {"change": "baseline", "brier": 0.01, "status": "finished"}


def draws(center, noise=0.0):
    return center + noise * np.random.default_rng(0).normal(size=1000)


def test_only_a_clear_gain_with_no_worse_brier_passes():
    runs = [BASE, result("touches zero", 0.05, 0.0), result("worse brier", 0.05, 0.01, brier=0.011),
            {"change": "crash", "status": "crashed"}]
    assert search.keep(runs, {}) is None
    assert search.keep([*runs, result("good", 0.02, 0.001)], {"good": draws(0.02)}) == "good"


def test_the_simplest_within_one_standard_error_of_the_best_is_kept():
    runs = [BASE, result("simple", 0.02, 0.01), result("best", 0.03, 0.01)]
    assert search.keep(runs, {"simple": draws(0.02, 0.02), "best": draws(0.03)}) == "simple"
    assert search.keep(runs, {"simple": draws(0.02, 0.005), "best": draws(0.03)}) == "best"


def test_draws_are_paired_and_keep_a_drive_whole():
    rng = np.random.default_rng(0)
    y = np.r_[rng.random(300) < 0.2, rng.random(300) < 0.2].astype(float)
    y[5] = np.nan
    table = pd.DataFrame({"drive": np.tile(np.arange(300), 2), "fold": np.repeat([0, 1], 300),
                          "y": y, "p": rng.random(600)})
    assert (search.differences(table, table, 20) == 0).all()
    better = table.assign(p=table["y"].fillna(0))
    found = search.differences(better, table, 50)
    old, new = (np.mean([f["pr_auc"] for f in search.measure(t)]) for t in (table, better))
    assert new == 1 and found.min() > 0 and found.mean() == pytest.approx(new - old, abs=0.05)
    with pytest.raises(ValueError, match="same drives"):
        search.differences(table[::-1].reset_index(drop=True), table, 1)

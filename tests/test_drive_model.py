import numpy as np
import pandas as pd

from drives.model import Rule, choose, metrics


def test_rule_counts_warnings_then_breaks_ties():
    x = pd.DataFrame({"smart_5_raw": [0, 9, 1, 0], "smart_187_raw": [0, 0, 1, 0],
                      "smart_188_raw": 0, "smart_197_raw": [0, 0, 0, 5], "smart_198_raw": 0,
                      "smart_9_raw": [99, 1, 1, 1]})
    assert np.argsort(-Rule().score(x)).tolist() == [2, 3, 1, 0]


def test_simplest_model_within_one_standard_error_wins():
    noise = np.random.default_rng(0).normal(0, 0.02, 500)
    samples = pd.DataFrame({"simple": 0.30 + noise, "middle": 0.39 + noise * 2, "best": 0.40 + noise})
    assert choose({"simple": 0.30, "middle": 0.39, "best": 0.40}, samples) == "middle"


def test_metrics_at_k():
    y = np.array([1.0] * 50 + [0.0] * 950)
    m = metrics(y, y, y)
    assert (m["precision_at_k"], m["recall_at_k"], m["lift_at_k"], m["brier"]) == (0.5, 1, 10, 0)
    same = metrics(y, np.zeros(1000), np.full(1000, 0.05))
    assert (same["precision_at_k"], same["lift_at_k"]) == (0.05, 1)


def test_a_drive_that_left_keeps_its_place_in_the_top_k():
    y = np.array([np.nan] * 10 + [1.0] * 60 + [0.0] * 930)
    m = metrics(y, -np.arange(1000.0), np.zeros(1000))
    assert (m["hits_at_k"], m["censored_at_k"], m["precision_at_k"]) == (60, 10, 0.6)
    assert m["precision_at_k_without_censored"] == 60 / 90
    assert m["pr_auc"] == 1 and m["pr_auc_censored_as_0"] < 1

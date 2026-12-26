"""The models, and cross-validation that keeps engines whole."""
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from rul.features import build_features, informative_sensors
from rul.metrics import RUL_CAP, rmse

SEED = 42
FOLDS = 5
CUTS_PER_ENGINE = 20
MIN_HISTORY = 30
QUANTILES = {"lightgbm_low": 0.1, "lightgbm_high": 0.9}


@dataclass(frozen=True)
class Config:
    window: int = 15
    slope: bool = False
    cycle: bool = False
    lightgbm: dict = field(default_factory=dict)


FINAL = Config(window=30, slope=True, cycle=True, lightgbm={
    "n_estimators": 900, "learning_rate": 0.01, "extra_trees": True})


def make_model(name, config):
    if name == "mean":
        return DummyRegressor()
    if name == "linear":
        return make_pipeline(StandardScaler(), LinearRegression())
    if name == "random_forest":
        return RandomForestRegressor(n_estimators=300, min_samples_leaf=20, max_features=1 / 3,
                                     random_state=SEED, n_jobs=4)
    params = {"n_estimators": 300, "learning_rate": 0.03} | config.lightgbm
    if name in QUANTILES:
        params |= {"objective": "quantile", "alpha": QUANTILES[name]}
    if name == "lightgbm_high":
        # The 90th percentile is the cap itself; starting there leaves nothing to split on.
        params["boost_from_average"] = False
    return LGBMRegressor(**params, random_state=SEED, deterministic=True,
                         force_col_wise=True, n_jobs=4, verbose=-1)


def fit_predict(name, train, held_out, config):
    """Fit on whole training engines; predict capped RUL for every held-out row."""
    sensors = informative_sensors(train)
    model = make_model(name, config)
    model.fit(build_features(train, sensors, config), train["RUL"].clip(upper=RUL_CAP))
    predicted = model.predict(build_features(held_out, sensors, config))
    return pd.Series(predicted, index=held_out.index).clip(0, RUL_CAP)


def engine_folds(df):
    """Fold number for every row; all rows of an engine share one fold."""
    folds = pd.Series(-1, index=df.index)
    splitter = GroupKFold(FOLDS, shuffle=True, random_state=SEED)
    for number, (_, held_out) in enumerate(splitter.split(df, groups=df["unit"])):
        folds.iloc[held_out] = number
    return folds


def out_of_fold(name, df, folds, config):
    return pd.concat([fit_predict(name, df[folds != k], df[folds == k], config)
                      for k in range(FOLDS)]).loc[df.index]


def capped_rmse_by_fold(true, predicted, folds, rows):
    capped = true.clip(upper=RUL_CAP)
    return [rmse(capped[rows & (folds == k)], predicted[rows & (folds == k)])
            for k in range(FOLDS)]


def random_cuts(df):
    """Rows where each engine is cut off at random points before failure, like the test set."""
    eligible = df[(df["cycle"] >= MIN_HISTORY) & (df["RUL"] >= 1)]
    rng = np.random.default_rng(SEED)
    return np.concatenate([rng.choice(rows, CUTS_PER_ENGINE, replace=False)
                           for rows in eligible.groupby("unit").groups.values()])

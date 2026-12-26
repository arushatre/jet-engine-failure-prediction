"""Sensor selection and trailing-window features."""
import pandas as pd

from rul.data import SENSORS


def informative_sensors(train):
    """Drop sensors where a single reading makes up 95% or more of the rows."""
    return [s for s in SENSORS if train[s].value_counts(normalize=True).iloc[0] < 0.95]


def _slope(df, sensors, window):
    """Least-squares slope per cycle over the trailing window; 0 with one reading."""
    products = df[sensors].mul(df["cycle"], axis=0)
    parts = pd.concat(
        {"x": df[sensors], "tx": products,
         "t": df[["cycle"]], "tt": df[["cycle"]] ** 2}, axis=1)
    means = (parts.groupby(df["unit"]).rolling(window, min_periods=1).mean()
             .droplevel(0).loc[df.index])
    t = means["t"]["cycle"]
    covariance = means["tx"] - means["x"].mul(t, axis=0)
    variance = means["tt"]["cycle"] - t**2
    return covariance.div(variance.where(variance > 0), axis=0).fillna(0)


def build_features(df, sensors, config):
    """Current readings plus trailing statistics, using only past and current cycles."""
    rolling = df.groupby("unit")[sensors].rolling(config.window, min_periods=1)
    blocks = [df[sensors],
              rolling.mean().droplevel(0).add_suffix("_mean"),
              rolling.std().droplevel(0).fillna(0).add_suffix("_std")]
    if config.slope:
        blocks.append(_slope(df, sensors, config.window).add_suffix("_slope"))
    if config.cycle:
        blocks.append(df["cycle"])
    return pd.concat(blocks, axis=1)

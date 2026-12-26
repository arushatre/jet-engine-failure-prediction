"""Decide, cycle by cycle, whether an engine's readings can be trusted, and which sensors look wrong.

Sensors wear together, so each one can be estimated from the others. The normal behaviour of all
sensors is one Gaussian (mean and covariance) per trailing window. It gives the estimate of any
sensor from any set of others, so a suspect can be left out before the next one is judged.
"""
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from rul.features import build_features

SERVING = Path(__file__).parents[1] / "artifacts" / "trust-v1.json"
TRUST, CAUTION, DONT_TRUST = STATES = ("TRUST", "CAUTION", "DONT_TRUST")
SHORT_HISTORY = 30  # cycles; also the window for counting gaps
MAX_GAPS = 3
REFUSE_AT = 3  # suspect sensors
NOISE_WINDOW = 10
LEVEL_WINDOWS = {"jump": 5, "drift": 20}  # tuning dropped "jump"; it stays so that can be rebuilt
CHECKS = ("missing", "frozen", "noisy", *LEVEL_WINDOWS)


def rolling(values, units, window):
    return values.groupby(np.asarray(units)).rolling(window, min_periods=1)


def repeat_lengths(history, sensors):
    """How many cycles in a row each sensor has shown its current value."""
    engine = history["unit"]
    runs = {}
    for sensor in sensors:
        changed = (history[sensor] != history[sensor].shift()) | (engine != engine.shift())
        runs[sensor] = changed.groupby(changed.cumsum()).cumcount() + 1
    return history[[]].assign(**runs)


def noise_scale(df, sensors):
    """SD of each sensor around its own trailing 30-cycle mean."""
    trailing = rolling(df[sensors], df["unit"], 30).mean().droplevel(0).loc[df.index]
    return (df[sensors] - trailing).std()


def by_pattern(hidden):
    """Rows that share the same set of hidden sensors, with the sensors still in use."""
    codes = hidden @ (1 << np.arange(hidden.shape[1]))
    for code in np.unique(codes):
        rows = np.flatnonzero(codes == code)
        yield rows, np.flatnonzero(~hidden[rows[0]])


@dataclass
class Verdict:
    """One row per cycle. `rank` is 1 for the first suspect sensor, 0 for a sensor in good standing."""
    sensors: list
    state: np.ndarray
    rank: np.ndarray
    cause: np.ndarray  # index into CHECKS
    strength: np.ndarray  # how many times over its limit
    unfamiliar: np.ndarray
    seen: np.ndarray

    def reasons(self, row):
        """Plain words, in the order the sensors were suspected."""
        words = {"missing": "no reading now, or too many missing lately",
                 "frozen": "has repeated one value for longer than sensors normally do",
                 "noisy": "is jumping around more than normal",
                 "jump": "has moved away from what the other sensors imply",
                 "drift": "has been sitting away from what the other sensors imply"}
        found = []
        for s in sorted(np.flatnonzero(self.rank[row]), key=lambda s: self.rank[row, s]):
            problem = CHECKS[self.cause[row, s]]
            found.append({"sensor": self.sensors[s], "problem": problem, "detail": words[problem]})
        if self.unfamiliar[row]:
            found.append({"sensor": None, "problem": "unfamiliar",
                          "detail": "the readings together are unlike any training engine"})
        if self.seen[row] < SHORT_HISTORY:
            found.append({"sensor": None, "problem": "short history",
                          "detail": f"{self.seen[row]} cycles seen; tested from {SHORT_HISTORY}"})
        return found


class Detector:
    def __init__(self, params):
        self.params = params
        self.sensors = params["sensors"]
        self.limits = params["limits"]  # a sensor check with no limit is not run
        self.mean, self.scale, self.noise, self.repeat = (
            np.array(params[k]) for k in ("mean", "scale", "noise", "longest_repeat"))
        self.normal = {name: (np.array(p["mean"]), np.array(p["cov"]))
                       for name, p in params["normal"].items()}

    @classmethod
    def fit(cls, df, sensors):
        """Learn normal behaviour from clean engines. Limits are set later, on other engines."""
        mean, scale = df[sensors].mean(), noise_scale(df, sensors)
        z = (df[sensors] - mean) / scale
        settled = (df.groupby("unit").cumcount() + 1).to_numpy() >= SHORT_HISTORY
        normal = {}
        for name, window in {"reading": 1, **LEVEL_WINDOWS}.items():
            level = cls._trailing(z, df["unit"], window)[settled]
            normal[name] = {"mean": level.mean(axis=0).tolist(),
                            "cov": np.cov(level, rowvar=False).tolist()}
        spread = rolling(z, df["unit"], NOISE_WINDOW).std().to_numpy()[settled]
        return cls({
            "sensors": list(sensors), "mean": mean.tolist(), "scale": scale.tolist(),
            "noise": np.sqrt((spread**2).mean(axis=0)).tolist(), "normal": normal,
            "longest_repeat": repeat_lengths(df, sensors).max().tolist(), "limits": {}})

    def with_limits(self, limits):
        return Detector({**self.params, "limits": limits})

    def to_json(self):
        return json.dumps(self.params, separators=(",", ":"))

    @classmethod
    def from_json(cls, text):
        return cls(json.loads(text))

    @staticmethod
    def _trailing(z, units, window):
        return rolling(z, units, window).mean().to_numpy(copy=True)

    def _z(self, df):
        return (df[self.sensors] - self.mean) / self.scale

    def _levels(self, df):
        """Trailing means, once their window is full; a shorter one would look noisier than normal."""
        z, seen = self._z(df), df.groupby("unit").cumcount().to_numpy() + 1
        levels = {}
        for name, window in LEVEL_WINDOWS.items():
            level = self._trailing(z, df["unit"], window)
            level[seen < window] = self.normal[name][0]
            levels[name] = level
        return levels

    def _misfit(self, name, level, hidden):
        """How far each sensor is from its estimate by the other visible sensors, in SDs."""
        mean, cov = self.normal[name]
        score = np.zeros(level.shape)
        for rows, keep in by_pattern(hidden):
            if len(keep):
                precision = np.linalg.inv(cov[np.ix_(keep, keep)])
                gap = (level[np.ix_(rows, keep)] - mean[keep]) @ precision
                score[np.ix_(rows, keep)] = np.abs(gap) / np.sqrt(np.diag(precision))
        return score

    def _distance(self, level, hidden):
        """How unlike the training engines the visible sensors are together: squared SDs per sensor."""
        mean, cov = self.normal["drift"]
        distance = np.zeros(len(level))
        for rows, keep in by_pattern(hidden):
            if len(keep):
                gap = level[np.ix_(rows, keep)] - mean[keep]
                solved = np.linalg.solve(cov[np.ix_(keep, keep)], gap.T).T
                distance[rows] = (gap * solved).sum(axis=1) / len(keep)
        return distance

    def direct_scores(self, df):
        """Evidence that needs only the sensor itself, so no other sensor can spoil it."""
        missing = df[self.sensors].isna()
        gaps = rolling(missing, df["unit"], SHORT_HISTORY).sum().to_numpy()
        spread = rolling(self._z(df), df["unit"], NOISE_WINDOW).std().fillna(0).to_numpy()
        return {"missing": (missing.to_numpy() | (gaps > MAX_GAPS)).astype(float),
                "frozen": repeat_lengths(df, self.sensors).to_numpy() / self.repeat,
                "noisy": spread / self.noise}

    def first_scores(self, df):
        """Every check before any suspect is left out: enough to tell TRUST from the rest."""
        hidden = df[self.sensors].isna().to_numpy()
        levels = self._levels(df)
        scores = self.direct_scores(df) | {
            name: self._misfit(name, level, hidden) for name, level in levels.items()}
        return {name: score.max(axis=1) for name, score in scores.items()} | {
            "unfamiliar": self._distance(levels["drift"], hidden)}

    def check(self, df):
        """Judge every cycle from that cycle and earlier ones. Rows are grouped by unit, in order."""
        shape = len(df), len(self.sensors)
        cause, strength = np.zeros(shape, int), np.zeros(shape)
        for name, score in self.direct_scores(df).items():
            if name in self.limits:
                over = score / self.limits[name]
                better = (over > 1) & (over > strength)
                if name == "noisy":  # a gap or a freeze explains itself
                    better &= strength == 0
                cause[better], strength[better] = CHECKS.index(name), over[better]
        order = np.argsort(np.argsort(-strength, axis=1, kind="stable"), axis=1) + 1
        rank = np.where(strength > 0, order, 0)

        every_level = self._levels(df)
        levels = {name: level for name, level in every_level.items() if name in self.limits}
        rows = np.flatnonzero((rank > 0).sum(axis=1) < REFUSE_AT)
        while levels and len(rows):  # name the worst, leave it out, and look again
            over = np.stack([self._misfit(name, level[rows], rank[rows] > 0) / self.limits[name]
                             for name, level in levels.items()])
            worst = over.max(axis=0)
            sensor = worst.argmax(axis=1)
            found = worst.max(axis=1) > 1
            rows, sensor = rows[found], sensor[found]
            which = over.argmax(axis=0)[found, sensor]
            rank[rows, sensor] = rank[rows].max(axis=1) + 1
            cause[rows, sensor] = [CHECKS.index(list(levels)[k]) for k in which]
            strength[rows, sensor] = worst[found, sensor]
            rows = rows[rank[rows].max(axis=1) < REFUSE_AT]

        suspects = rank > 0
        unfamiliar = self._distance(every_level["drift"], suspects) > self.limits["unfamiliar"]
        seen = df.groupby("unit").cumcount().to_numpy() + 1
        count = suspects.sum(axis=1)
        state = np.select([(count >= REFUSE_AT) | unfamiliar, (count > 0) | (seen < SHORT_HISTORY)],
                          [DONT_TRUST, CAUTION], TRUST)
        return Verdict(self.sensors, state, rank, cause, strength, unfamiliar, seen)

    def _filled(self, z, hidden, weights):
        """Estimates as readings. `weights` keeps the solution for each set of hidden sensors."""
        hidden = hidden | np.isnan(z)
        mean, cov = self.normal["reading"]
        filled = z.copy()
        for rows, keep in by_pattern(hidden):
            out = np.flatnonzero(hidden[rows[0]])
            if len(out):
                key = out.tobytes()
                if key not in weights:
                    weights[key] = np.linalg.solve(cov[np.ix_(keep, keep)], cov[np.ix_(keep, out)])
                filled[np.ix_(rows, out)] = (
                    mean[out] + (z[np.ix_(rows, keep)] - mean[keep]) @ weights[key])
        return filled * self.scale + self.mean

    def estimate(self, df, hidden):
        """Readings with every hidden or missing one replaced by its estimate from the others."""
        filled = self._filled(self._z(df).to_numpy(), hidden, {})
        return df.assign(**dict(zip(self.sensors, filled.T)))

    def repaired_features(self, df, verdict, config):
        """Model features with each cycle's suspects estimated over the whole trailing window."""
        nothing = np.zeros(verdict.rank.shape, bool)
        features = build_features(self.estimate(df, nothing), self.sensors, config)
        z, weights = self._z(df).to_numpy(), {}
        units, cycles = df["unit"].to_numpy(), df["cycle"].to_numpy()
        repairs, size = [], 0
        row, sensor, source = [], [], []  # features[row, sensor] comes from repair row `source`
        for rows, keep in by_pattern(verdict.rank > 0):
            suspects = [s for s in range(len(self.sensors)) if s not in keep]
            if not 0 < len(suspects) < REFUSE_AT:
                continue
            engines = np.isin(units, units[rows])
            hidden = np.zeros((engines.sum(), len(self.sensors)), bool)
            hidden[:, suspects] = True
            estimated = self._filled(z[engines], hidden, weights)
            for s in suspects:
                repairs.append(pd.DataFrame({
                    "repair": len(repairs), "unit": units[engines], "cycle": cycles[engines],
                    "reading": estimated[:, s]}))
                row.append(rows)
                sensor.append(np.full(len(rows), s))
                source.append(size + np.cumsum(engines)[rows] - 1)
                size += len(estimated)
        if not repairs:
            return features
        # Building features is slow per call, so each repair joins one table as engines of its own.
        table = pd.concat(repairs, ignore_index=True)
        table["unit"] = table.groupby(["repair", "unit"]).ngroup()
        rebuilt = build_features(table, ["reading"], config).drop(columns="cycle", errors="ignore")
        row, sensor, source = (np.concatenate(part) for part in (row, sensor, source))
        for column in rebuilt:
            names = [s + column.removeprefix("reading") for s in self.sensors]
            values = features[names].to_numpy(copy=True)
            values[row, sensor] = rebuilt[column].to_numpy()[source]
            features[names] = values
        return features


class SensorLimits:
    """The baseline: fixed lower and upper limits per sensor, plus the missing check."""

    def __init__(self, df, sensors, margin=0.0):
        self.sensors, self.margin = sensors, margin
        self.low, self.high = df[sensors].min(), df[sensors].max()
        self.scale = noise_scale(df, sensors)

    def excess(self, df):
        """How far outside the range of the fit engines each reading is, in SDs."""
        x = df[self.sensors]
        return np.maximum(self.low - x, x - self.high).div(self.scale).to_numpy()

    def check(self, df):
        """Whether each cycle is flagged, and the first sensor to blame."""
        missing = df[self.sensors].isna()
        gaps = rolling(missing, df["unit"], SHORT_HISTORY).sum().to_numpy()
        over = np.where(missing | (gaps > MAX_GAPS), np.inf, self.excess(df) - self.margin)
        return over.max(axis=1) > 0, over.argmax(axis=1)


def build():
    """The live detector: the evaluated limits, with normal behaviour learned from all 100 engines."""
    from rul.data import fetch, load_train
    from rul.features import informative_sensors

    fetch()
    train = load_train()
    limits = json.loads((SERVING.parents[1] / "results" / "trust.json").read_text())["tune"]["limits"]
    SERVING.write_text(Detector.fit(train, informative_sensors(train)).with_limits(limits).to_json()
                       + "\n")


if __name__ == "__main__":
    build()

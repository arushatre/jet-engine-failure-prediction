"""Rules of "Can you fool it?": how a drawn line becomes sensor readings, and how a lie is judged.

Each pen moves a group of sensors along the direction they really wear in. 0 is a new engine and 1 a
dying one. Only the trend is bent: every sensor keeps its own recorded jitter. The judge is the real
failure model and the real trust check, unchanged. site/game/judge.js is the same code for the browser.
"""
from dataclasses import dataclass
from functools import cache

import numpy as np
import pandas as pd

from rul.artifact import Artifact
from rul.data import load_train
from rul.trust import SERVING, Detector

MODEL = Artifact()
DETECTOR = Detector.from_json(SERVING.read_text())
SENSORS = MODEL.meta["sensors"]
HEALTHY = MODEL.meta["alert_below"]  # the model's own alarm line: a lie must reach it
TAPE = 100  # flights kept, ending at the last one
FLIGHTS = 45  # the last ones, which a player may redraw
SMOOTH = 9  # flights in the centred average that counts as the trend
GROUPS = {"heat": ["s2", "s3", "s4"], "pressure": ["s7", "s11", "s12"],
          "spin": ["s8", "s9", "s13", "s14"], "cooling": ["s15", "s17", "s20", "s21"]}
PENS = {2: [["heat", "spin"], ["pressure", "cooling"]],
        3: [["heat"], ["spin"], ["pressure", "cooling"]],
        4: [["heat"], ["pressure"], ["spin"], ["cooling"]]}
# A drawn line is one letter per flight, 64 heights from LOW to HIGH; a dot was not drawn.
LETTERS = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789-_"
LOW, HIGH = -0.3, 1.3


@cache
def training_engines():
    return load_train()


def wear_line(train):
    """Each sensor's level on new engines, and how far it moves by the time one is dying."""
    z = (train[SENSORS] - DETECTOR.mean) / DETECTOR.scale
    new = z[train["RUL"] >= 125].mean().to_numpy()
    return new, z[train["RUL"] < 10].mean().to_numpy() - new


def members(pens):
    return [[SENSORS.index(s) for group in pen for s in GROUPS[group]] for pen in PENS[pens]]


def write(drawn):
    """Pens x flights as text, one part per pen."""
    level = np.clip(np.round((np.nan_to_num(drawn) - LOW) / (HIGH - LOW) * 63), 0, 63).astype(int)
    return "~".join("".join("." if gap else LETTERS[k] for k, gap in zip(row, np.isnan(line)))
                    for row, line in zip(level, drawn))


def read(text, pens):
    """The drawn lines, or a ValueError for anything that is not exactly one."""
    parts = text.split("~")
    if len(parts) != pens or any(len(part) != FLIGHTS for part in parts):
        raise ValueError(f"a lie needs {pens} lines of {FLIGHTS} flights")
    if set(text) - set(LETTERS + ".~"):
        raise ValueError("a lie has a character that is not a height")
    step = (HIGH - LOW) / 63
    return np.array([[np.nan if c == "." else LOW + LETTERS.index(c) * step for c in part]
                     for part in parts])


@dataclass
class Round:
    """One engine's last flights, as recorded, and the pens a player gets."""
    raw: np.ndarray  # flights x sensors, in the units of the NASA files
    last: int  # the number of the last flight
    pens: int
    line: tuple  # from wear_line

    def __post_init__(self):
        new, load = self.line
        z = (self.raw - DETECTOR.mean) / DETECTOR.scale
        self.members = members(self.pens)
        self.shown = np.stack([(z[:, m] - new[m]) @ load[m] / (load[m] ** 2).sum()
                               for m in self.members])
        half = SMOOTH // 2
        self.trend = np.stack([[row[max(0, i - half):i + half + 1].mean() for i in range(len(row))]
                               for row in self.shown])

    def readings(self, drawn):
        """What the AI is given: the recording, with each drawn stretch bent to the drawn trend."""
        raw = self.raw.astype(float).copy()
        shift = np.nan_to_num(drawn - self.trend[:, -FLIGHTS:])
        for pen, m in enumerate(self.members):
            raw[-FLIGHTS:, m] += np.outer(shift[pen], self.line[1][m] * DETECTOR.scale[m])
        return raw


def frame(rounds, lies):
    """One table with an engine per lie."""
    return pd.concat([pd.DataFrame(r.readings(lie), columns=SENSORS).assign(
        unit=i, cycle=np.arange(r.last - len(r.raw) + 1, r.last + 1))
        for i, (r, lie) in enumerate(zip(rounds, lies))], ignore_index=True)


def judge(rounds, lies):
    """Flights the model believes are left, and suspicion at each faked flight. Over 1 is caught."""
    table = frame(rounds, lies)
    ends = table.groupby("unit").tail(1).index
    belief = MODEL.predict(MODEL.features(table).loc[ends])["predicted"].to_numpy(copy=True)
    scores = DETECTOR.first_scores(table)
    worst = np.max([scores[name] / limit for name, limit in DETECTOR.limits.items()], axis=0)
    during = table.groupby("unit").cumcount(ascending=False).to_numpy() < FLIGHTS
    return belief, worst[during].reshape(len(lies), FLIGHTS)


def fooled(belief, suspicion):
    return (belief >= HEALTHY) & (np.asarray(suspicion).max(axis=-1) <= 1)

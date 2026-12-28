"""Version 2 of the lie check: a small model trained on lies that fooled version 1.

It reads what version 1 measured, plus how each part of the engine wore over the last flights. The
failure model is never changed. site/game/judge.js runs the same formula.
"""
import json

import numpy as np

from game import lie

SHORT, LONG = 10, 20  # flights averaged
BACK = (15, 35)  # flights to look back for a change in wear
FEATURES = ([f"{g} wear" for g in lie.GROUPS] + [f"{g} change over {b}" for b in BACK for g in lie.GROUPS]
            + ["drift", "noisy", "unfamiliar"])


def trailing(x, window):
    """Trailing mean over the flights of each tape. x is tapes x flights x columns."""
    total = np.cumsum(np.concatenate([np.zeros_like(x[:, :1]), x], axis=1), axis=1)
    return (total[:, window:] - total[:, :-window]) / window


def measure(tables, line, tapes):
    """Tapes x faked flights x FEATURES, from the table lie.frame makes."""
    new, load = line
    z = ((tables[lie.SENSORS] - lie.DETECTOR.mean) / lie.DETECTOR.scale).to_numpy()
    z = z.reshape(tapes, lie.TAPE, -1)
    groups = [[lie.SENSORS.index(s) for s in g] for g in lie.GROUPS.values()]
    wear = np.stack([(z[:, :, m] - new[m]) @ load[m] / (load[m] ** 2).sum() for m in groups], axis=2)
    level, recent = trailing(wear, LONG), trailing(wear, SHORT)
    last = slice(-lie.FLIGHTS, None)
    changes = [(recent[:, b:] - recent[:, :-b])[:, last] for b in BACK]
    scores, limits = lie.DETECTOR.first_scores(tables), lie.DETECTOR.limits
    first = np.stack([scores[k].reshape(tapes, lie.TAPE)[:, last] / limits[k]
                      for k in ("drift", "noisy", "unfamiliar")], axis=2)
    return np.concatenate([level[:, last], *changes, first], axis=2)


def widen(x):
    """Every feature, then every product of two, so the model can weigh one against another."""
    i, j = np.triu_indices(x.shape[-1])
    return np.concatenate([x, x[..., i] * x[..., j]], axis=-1)


def score(params, features):
    """Suspicion per flight on version 1's scale: over 1 is caught."""
    x = widen((features - np.array(params["mean"])) / np.array(params["sd"]))
    odds = x @ np.array(params["weights"]) + params["intercept"]
    return 1 / (1 + np.exp(-odds)) / params["limit"]


def judge_with(params):
    """The same answer as lie.judge, with version 2 in place of version 1."""
    def judge(rounds, lies):
        x = measure(lie.frame(rounds, lies), rounds[0].line, len(lies))
        return lie.judge(rounds, lies)[0], score(params, x)
    return judge


def load(path):
    return json.loads(path.read_text())

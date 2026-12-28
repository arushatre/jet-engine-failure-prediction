"""The learning loop: collect lies, keep the ones that worked, train version 2, test it, decide.

`python scripts/learn_game.py` runs on simulated players. With `--lies saved.jsonl` the training lies
are the saved ones instead; the release test always uses players and engines not trained on.
Rule, fixed before the first run: release only if, on unseen players and engines kept out of its
training, the new version catches a larger share of the lies the failure model believed (paired 95%
interval above zero) and flags no more honest recordings than version 1.
Made stricter on 2026-12-27, before a third attempt: it must beat the live boss in the same way too, and
every attempt draws its own test engines and players from its number.
The first attempt failed that rule (7 false alarms to 4), so its limit, set on 20 engines, was replaced
by one from held-out scores on all training engines at half of version 1's false alarms, and the
second attempt was tested on a new split. The rule itself did not change.
Writes results/game_versions.json, and site/game/v2.json only when released.
`--adapted` measures the live boss on players who tune their lies against it, in results/game_adapted.json.
"""
import argparse
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[name] = "1"
ROOT = Path(__file__).parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
from sklearn.linear_model import LogisticRegression

from game import lie, tougher
from game.players import KINDS, play
from scripts.build_game import LEFT
from scripts.build_game import load as open_round

SETTLED = 15  # faked flights before a lie fills the trailing averages
PLAYERS = {"train": 45, "test": 60}  # simulated players per engine
THIN = 3  # keep every third flight for training: neighbours share most of their averages
FOLDS = 5
LIVE = ROOT / "site" / "game" / "v2.json"
HISTORY = ROOT / "results" / "game_versions.json"  # every attempt, kept whether released or not


def honest_rounds(engine):
    """The engine's untouched recording, ending at many points of its life."""
    train = lie.training_engines()
    past, line = train[train["unit"] == engine], lie.wear_line(train)
    raw = past[lie.SENSORS].to_numpy(float)
    ends = range(len(raw), lie.TAPE - 1, -15)
    return [lie.Round(raw[end - lie.TAPE:end], end, 4, line) for end in ends]


def saved_lies(path, engine):
    """Lies players sent from this engine, dropping any that is not a valid lie."""
    found = []
    for row in map(json.loads, Path(path).read_text().splitlines()):
        if row["engine"] == engine:
            try:
                found.append((row["lie"].count("~") + 1, lie.read(row["lie"], row["lie"].count("~") + 1)))
            except (ValueError, KeyError):
                continue
    return found


def gather(job):
    """Features, what the model believed and what version 1 said, for one engine."""
    engine, part, saved, attempt = job
    line, out = lie.wear_line(lie.training_engines()), {"engine": engine, "part": part}
    clean = honest_rounds(engine)
    nothing = np.full((4, lie.FLIGHTS), np.nan)
    batches = {"honest": (clean, [nothing] * len(clean))}
    if saved and part == "train":
        lies = saved_lies(saved, engine)
        batches["lies"] = [open_round(engine, pens) for pens, _ in lies], [one for _, one in lies]
    else:
        rounds, lies = [], []
        for pens in lie.PENS:
            game = open_round(engine, pens)
            for k, who in enumerate(KINDS):
                rng = np.random.default_rng([20 if part == "train" else (19 + attempt if attempt < 3 else 100 + attempt), engine, pens, k])
                drawn = play(rng, game, who, PLAYERS[part] // 9)[0]
                rounds += [game] * len(drawn)
                lies += list(drawn)
        batches["lies"] = rounds, lies
    for name, (rounds, lies) in batches.items():
        if rounds:
            belief, suspicion = lie.judge(rounds, lies)
            out[name] = {"belief": belief, "v1": suspicion.max(axis=1),
                         "x": tougher.measure(lie.frame(rounds, lies), line, len(lies))}
    return out


def stack(parts, name, key):
    return np.concatenate([p[name][key] for p in parts if name in p])


def fit(train):
    """A model that tells lies that worked from honest flights."""
    worked = (stack(train, "lies", "belief") >= lie.HEALTHY) & (stack(train, "lies", "v1") <= 1)
    bad = stack(train, "lies", "x")[worked][:, SETTLED::THIN].reshape(-1, len(tougher.FEATURES))
    good = stack(train, "honest", "x")[:, ::THIN].reshape(-1, len(tougher.FEATURES))
    mean, sd = good.mean(axis=0), good.std(axis=0)
    model = LogisticRegression(C=.1, class_weight="balanced", max_iter=2000).fit(
        tougher.widen((np.concatenate([good, bad]) - mean) / sd), np.repeat([0, 1], [len(good), len(bad)]))
    return {"version": 2, "features": tougher.FEATURES, "mean": mean.tolist(), "sd": sd.tolist(),
            "weights": model.coef_[0].tolist(), "intercept": float(model.intercept_[0]), "limit": 1.0}, worked


def with_limit(train, pool):
    """Fit on every training engine, with a limit that allows half of version 1's false alarms.

    Each honest recording is scored by a model that never saw its engine.
    """
    folds = [train[k::FOLDS] for k in range(FOLDS)]
    rest = [[p for j, fold in enumerate(folds) if j != k for p in fold] for k in range(FOLDS)]
    (params, worked), *held = pool.map(fit, [train, *rest])
    worst = np.sort(np.concatenate([tougher.score(p, stack(fold, "honest", "x")).max(axis=1)
                                    for (p, _), fold in zip(held, folds)]))[::-1]
    allowed = int((stack(train, "honest", "v1") > 1).sum()) // 2
    return params | {"limit": float(worst[allowed])}, int(worked.sum())


def compare(test, params, first="v1"):
    """Both versions on the same unseen lies and honest recordings, resampling whole engines."""
    rows = []
    for part in test:
        lies, honest = part["lies"], part["honest"]
        believed = lies["belief"] >= lie.HEALTHY
        v2, clean = (tougher.score(params, d["x"]).max(axis=1) > 1 for d in (lies, honest))
        v1, before = (d["v1"] > 1 if first == "v1" else tougher.score(first, d["x"]).max(axis=1) > 1
                      for d in (lies, honest))
        rows.append([believed.sum(), v1[believed].sum(), v2[believed].sum(),
                     len(honest["v1"]), before.sum(), clean.sum(),
                     (believed & v1 & ~v2).sum(), len(believed)])
    rows = np.array(rows, float)
    again = rows[np.random.default_rng(0).integers(0, len(rows), (4000, len(rows)))].sum(axis=1)
    gain = (again[:, 2] - again[:, 1]) / again[:, 0]
    total = rows.sum(axis=0)
    return {"engines": len(rows), "lies": int(total[7]), "lies_believed": int(total[0]),
            "caught": {"v1": total[1] / total[0], "v2": total[2] / total[0]},
            "gain_95": np.percentile(gain, [2.5, 97.5]).tolist(),
            "won_by_player": {v: (total[0] - total[k]) / total[7] for v, k in (("v1", 1), ("v2", 2))},
            "caught_by_v1_missed_by_v2": int(total[6]), "honest_recordings": int(total[3]),
            "false_alarms": {"v1": int(total[4]), "v2": int(total[5])}}


def better(result):
    """The release rule, against any earlier version."""
    return bool(result["gain_95"][0] > 0 and result["false_alarms"]["v2"] <= result["false_alarms"]["v1"])


def release(result, against_live):
    """It must beat the first check and, once there is one, the boss in use."""
    return better(result) and (against_live is None or better(against_live))


def split(attempt):
    """Engines for training and for testing, drawn again for every attempt."""
    units = np.random.default_rng(6 + attempt).permutation(np.arange(1, 101))
    parts = dict.fromkeys(units[:75], "train") | dict.fromkeys(units[75:], "test")
    long_enough = lie.training_engines().groupby("unit").size() >= lie.TAPE + LEFT + 1
    return {int(u): part for u, part in parts.items() if long_enough[u]}


def learn(saved, attempt, live):
    """Train on the lies, test on unseen players and engines. Returns the report and the new version.

    live is the boss now in use, or None before there is one.
    """
    with ProcessPoolExecutor(4) as pool:
        done = list(pool.map(gather, [(u, part, saved, attempt) for u, part in split(attempt).items()]))
        by = {name: [d for d in done if d["part"] == name] for name in PLAYERS}
        params, worked = with_limit(by["train"], pool)
    result = compare(by["test"], params)
    against_live = compare(by["test"], params, live) if live else None
    report = {"trained_on": "players" if saved else "simulated players", "tested_on": "simulated players",
              "lies_that_worked": worked, "engines": {k: len(v) for k, v in by.items()},
              "test": result, "released": release(result, against_live)}
    if live:
        report["against_the_live_boss"] = {k: {"live" if v == "v1" else "new": n for v, n in against_live[k].items()}
                                           for k in ("caught", "false_alarms")} | {"gain_95": against_live["gain_95"]}
    return report, params


def adapted_to(engine):
    """Lies believed, caught and won on one engine by players who watch the live boss's meter, by kind."""
    out = {}
    for k, who in enumerate(KINDS):
        out[who] = np.zeros(4, int)
        for pens in lie.PENS:
            judge = tougher.judge_with(tougher.load(LIVE))
            _, _, belief, suspicion = play(np.random.default_rng([40, engine, pens, k]), open_round(engine, pens), who,
                                        PLAYERS["test"] // 9, judge)
            believed, caught = belief >= lie.HEALTHY, suspicion.max(axis=1) > 1
            out[who] += [len(belief), believed.sum(), (believed & caught).sum(), (believed & ~caught).sum()]
    return out


def adapted(attempt):
    """The live boss against players who tune their lies on it, on its own attempt's test engines."""
    with ProcessPoolExecutor(4) as pool:
        done = list(pool.map(adapted_to, [u for u, part in split(attempt).items() if part == "test"]))
    by = {who: sum(d[who] for d in done) for who in KINDS}
    total = sum(by.values())
    return {"players": "simulated, correcting their lies against the boss itself", "engines": len(done),
            "lies": int(total[0]), "lies_believed": int(total[1]), "caught": total[2] / total[1],
            "won_by_kind": {who: n[3] / n[0] for who, n in by.items()}}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--adapted", action="store_true")
    parser.add_argument("--lies", help="saved lies, one JSON object per line")
    args = parser.parse_args()
    attempts = json.loads(HISTORY.read_text())["attempts"] if HISTORY.exists() else []
    if args.adapted:
        released = max(k for k, a in enumerate(attempts, 1) if a["released"])
        report = adapted(released)
        (ROOT / "results" / "game_adapted.json").write_text(json.dumps(report, indent=1) + "\n")
        return print(json.dumps(report, indent=1))
    report, params = learn(args.lies, len(attempts) + 1, tougher.load(LIVE) if LIVE.exists() else None)
    HISTORY.write_text(json.dumps({"attempts": [*attempts, report]}, indent=1) + "\n")
    print(json.dumps(report, indent=1))
    if report["released"]:
        LIVE.write_text(json.dumps(params, separators=(",", ":")) + "\n")


if __name__ == "__main__":
    main()

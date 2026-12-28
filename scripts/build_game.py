"""Pick the game's engines by simulated play, and write everything the browser needs to judge a lie.

`python scripts/build_game.py` scans all 100 training engines, then measures the chosen ones again with
new random players, so a lucky scan cannot flatter them. Takes about a minute on 4 cores.
Writes site/game/{rules.json,model.bin.gz,e<engine>.json} and results/game_players.json.
"""
import gzip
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

from game import lie, tougher
from game.players import FIRST_IDEAS, KINDS, play
from rul.artifact import ARTIFACT

SITE = ROOT / "site" / "game"
LEFT = 12  # flights every engine in the game really has left
LADDER = [(2, .45), (3, .33), (3, .26), (4, .19), (4, .13)]  # pens, first-time win rate aimed at
DAILY = 28
# The last level is judged by version 2. Picked by hand from the same scan played against version 2:
# most engines are close to unwinnable there, and this one loses to a player who lets it age a little.
BOSS = (28, 3)


def load(engine, pens):
    train = lie.training_engines()
    past = train[(train["unit"] == engine) & (train["RUL"] >= LEFT)].tail(lie.TAPE)
    return lie.Round(past[lie.SENSORS].to_numpy(float), int(past["cycle"].iloc[-1]), pens,
                     lie.wear_line(train))


def rates(job):
    """Win rates on one engine for each kind of player."""
    engine, pens, seed, counts, *version = job
    judge = tougher.judge_with(tougher.load(SITE / "v2.json")) if version else lie.judge
    game, row = load(engine, pens), {"engine": engine, "pens": pens}
    belief, suspicion = judge([game], [np.full((pens, lie.FLIGHTS), np.nan)])
    row |= {"honest": float(belief[0]), "suspicion": float(suspicion.max())}
    # The careful lie: every gauge simply carries on from where it was, level or slightly worse.
    joins = game.trend[:, -lie.FLIGHTS - 5:-lie.FLIGHTS].mean(axis=1, keepdims=True)
    lies = [joins + rise * np.linspace(0, 1, lie.FLIGHTS) for rise in (0, .1, .2)]
    belief, suspicion = judge([game] * 3, lies)
    row["careful"] = float(suspicion.max()) if (belief >= lie.HEALTHY).all() else 9.0
    for who, count in counts.items():
        rng = np.random.default_rng([seed, engine, pens, list(KINDS).index(who)])
        _, _, belief, suspicion = play(rng, game, who, count, judge)
        row[who] = float(lie.fooled(belief, suspicion).mean())
    return row


def choose(scan):
    """Engines that look honest untouched, beat a careless lie and lose to a careful one."""
    fair = [r for r in scan if len(load(r["engine"], 2).raw) == lie.TAPE and r["suspicion"] < .9
            and r["honest"] < 20 and r["expert"] >= .7 and r["careful"] < .95]
    ladder, used = [], set()
    for pens, aim in LADDER:
        best = min((r for r in fair if r["pens"] == pens and r["engine"] not in used),
                   key=lambda r: abs(r["first-time"] - aim))
        used.add(best["engine"])
        ladder.append((best["engine"], pens))
    pool = sorted((r for r in fair if r["pens"] == 4 and r["engine"] not in used),
                  key=lambda r: abs(r["first-time"] - .25))[:DAILY]
    daily = [(r["engine"], 4) for r in pool]
    np.random.default_rng(2026).shuffle(daily)
    return ladder, [tuple(map(int, pick)) for pick in daily]


def pack_model():
    """The point model's trees: per tree a leaf count, then features, children, thresholds, leaves."""
    trees = []
    for block in (ARTIFACT / "point.txt").read_text().split("\nTree=")[1:]:
        fields = dict(row.split("=", 1) for row in block.split("\n\n")[0].splitlines()[1:])
        numbers = {k: np.array(fields[k].split(), float) for k in (
            "split_feature", "left_child", "right_child", "threshold", "leaf_value",
            "decision_type")}
        assert set(numbers["decision_type"]) <= {0, 2}, "only plain numeric splits are supported"
        trees.append(numbers)

    def joined(key, kind):
        return np.concatenate([t[key] for t in trees]).astype(kind).tobytes()

    sizes = np.array([len(t["leaf_value"]) for t in trees], "<u4")
    # Widest numbers first, so that every array starts on a boundary the browser can read.
    return (np.array([len(trees), sizes.sum()], "<u4").tobytes() + joined("threshold", "<f8")
            + joined("leaf_value", "<f8") + sizes.tobytes() + joined("left_child", "<i2")
            + joined("right_child", "<i2") + joined("split_feature", "u1"))


def main():
    with ProcessPoolExecutor(4) as pool:
        scan = list(pool.map(rates, [(e, p, 1, {"first-time": 40, "expert": 20})
                                     for e in range(1, 101) for p in lie.PENS], chunksize=5))
        ladder, daily = choose(scan)
        counts = dict.fromkeys(KINDS, 200)
        fresh = list(pool.map(rates, [(*pick, 2, counts) for pick in ladder + daily]
                              + [(*BOSS, 2, counts, "v2")]))
    new, load_by = lie.wear_line(lie.training_engines())
    SITE.mkdir(parents=True, exist_ok=True)
    detector = lie.DETECTOR
    (SITE / "rules.json").write_text(json.dumps({
        "model": lie.MODEL.meta["version"], "sensors": lie.SENSORS, "healthy": lie.HEALTHY,
        "cap": lie.MODEL.meta["rul_cap"], "window": lie.MODEL.meta["features"]["window"],
        "flights": lie.FLIGHTS, "smooth": lie.SMOOTH, "low": lie.LOW, "high": lie.HIGH,
        "groups": lie.GROUPS, "pens": lie.PENS, "new": new.tolist(), "load": load_by.tolist(),
        "ladder": [e for e, _ in ladder], "daily": [e for e, _ in daily], "boss": BOSS[0],
        "check": {k: detector.params[k] for k in ("mean", "scale", "noise", "longest_repeat", "limits")}
        | {"normal": detector.params["normal"]["drift"]},
    }, separators=(",", ":")) + "\n")
    (SITE / "model.bin.gz").write_bytes(gzip.compress(pack_model(), mtime=0))
    for old in SITE.glob("e*.json"):
        old.unlink()
    for engine, pens in [*ladder, *daily, BOSS]:
        game = load(engine, pens)
        (SITE / f"e{engine}.json").write_text(json.dumps({
            "engine": engine, "pens": pens, "last": game.last, "left": LEFT,
            "raw": game.raw.tolist()}, separators=(",", ":")) + "\n")
    groups = {"ladder": fresh[:len(ladder)], "daily": fresh[len(ladder):-1], "boss": fresh[-1:]}
    (ROOT / "results" / "game_players.json").write_text(json.dumps({
        "players": "simulated", "per_engine_and_kind": 200, "first_time_ideas": FIRST_IDEAS,
        "kinds": KINDS,
        "mean": {name: {who: round(float(np.mean([r[who] for r in rows])), 3) for who in KINDS}
                 for name, rows in groups.items()},
        "all_100_engines": {pens: {who: round(float(np.mean(
            [r[who] for r in scan if r["pens"] == pens])), 3) for who in ("first-time", "expert")}
            for pens in lie.PENS},
        **groups}, indent=1) + "\n")


if __name__ == "__main__":
    main()

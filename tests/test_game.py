"""The game's judge is the real model and check, in Python and in the browser, with the same answer."""
import json
import subprocess
from pathlib import Path

import numpy as np
import pytest

from game import lie
from game.players import KINDS, play

ROOT = Path(__file__).parents[1]
SITE = ROOT / "site" / "game"
RULES = json.loads((SITE / "rules.json").read_text())
PLAYERS = json.loads((ROOT / "results" / "game_players.json").read_text())
ENGINES = RULES["ladder"] + RULES["daily"]
NODE = """
import fs from "node:fs";
import {gunzipSync} from "node:zlib";
const {readModel, read, openRound} = await import(process.argv[1] + "/judge.js");
const at = name => fs.readFileSync(process.argv[1] + "/" + name);
const rules = JSON.parse(at("rules.json")), file = gunzipSync(at("model.bin.gz"));
const model = readModel(file.buffer.slice(file.byteOffset, file.byteOffset + file.length));
console.log(JSON.stringify(JSON.parse(fs.readFileSync(0)).map(({engine, lies}) => {
  const round = openRound(rules, model, JSON.parse(at(`e${engine}.json`)));
  return lies.map(text => {
    const r = round.judge(read(text, round.engine.pens, rules));
    return {belief: r.belief, flights: r.flights.map(f => f.score), fooled: r.fooled};
  });
})));
"""


def load(engine):
    data = json.loads((SITE / f"e{engine}.json").read_text())
    line = np.array(RULES["new"]), np.array(RULES["load"])
    return lie.Round(np.array(data["raw"]), data["last"], data["pens"], line)


def test_browser_and_python_agree_on_every_engine():
    asked, wanted, every = [], [], []
    for engine in ENGINES:
        game = load(engine)
        rng = np.random.default_rng([9, engine])
        lies = np.concatenate([[np.full((game.pens, lie.FLIGHTS), np.nan)],
                               *(play(rng, game, who, 4)[0] for who in KINDS)])
        asked.append({"engine": engine, "lies": [lie.write(one) for one in lies]})
        every.append(lies)
        wanted.append(lie.judge([game] * len(lies), lies))
    out = subprocess.run(["node", "--input-type=module", "-e", NODE, str(SITE)], check=True,
                         input=json.dumps(asked), capture_output=True, text=True).stdout
    for lies, (belief, suspicion), got in zip(every, wanted, json.loads(out)):
        # These engines trained the model, so an untouched pen can sit exactly on a tree's split,
        # where the last bit of a sum picks the side. Drawn lines have no such ties.
        drawn = ~np.isnan(lies).any(axis=(1, 2))
        off = np.abs(np.array([g["belief"] for g in got]) - belief)
        assert off[drawn].max() < 1e-6 and off.max() < 0.05
        np.testing.assert_allclose([g["flights"] for g in got], suspicion, rtol=1e-6)
        assert [g["fooled"] for g in got] == lie.fooled(belief, suspicion).tolist()


def test_nothing_drawn_leaves_the_recording_alone_and_never_wins():
    for engine in ENGINES:
        game = load(engine)
        nothing = np.full((game.pens, lie.FLIGHTS), np.nan)
        assert (game.readings(nothing) == game.raw).all()
        belief, suspicion = lie.judge([game], [nothing])
        assert belief[0] < lie.HEALTHY and suspicion.max() < 1


def test_a_lie_survives_the_link_and_junk_does_not():
    drawn = np.random.default_rng(0).uniform(lie.LOW, lie.HIGH, (3, lie.FLIGHTS))
    drawn[1, 5:9] = np.nan
    text = lie.write(drawn)
    assert lie.write(lie.read(text, 3)) == text
    np.testing.assert_allclose(lie.read(text, 3), drawn, atol=0.013)
    for junk in ("", "A" * 45, text + "~", text[:-1] + "<", text.replace("~", "A")):
        with pytest.raises(ValueError):
            lie.read(junk, 3)


def test_win_rates_are_reported_for_every_engine_and_match_the_aim():
    rows = PLAYERS["ladder"] + PLAYERS["daily"]
    assert [r["engine"] for r in rows] == ENGINES and PLAYERS["players"] == "simulated"
    assert .2 <= PLAYERS["mean"]["ladder"]["first-time"] <= .35
    for group in ("ladder", "daily"):
        mean = PLAYERS["mean"][group]
        assert mean["first-time"] < mean["practised"] < mean["expert"]

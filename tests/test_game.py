"""The game's judge is the real model and check, in Python and in the browser, with the same answer."""
import json
import subprocess
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient

from api import index
from game import lie, tougher
from game.players import KINDS, play
from scripts import build_record
from scripts.learn_game import release, split

ROOT = Path(__file__).parents[1]
SITE = ROOT / "site" / "game"
RULES = json.loads((SITE / "rules.json").read_text())
PLAYERS = json.loads((ROOT / "results" / "game_players.json").read_text())
ENGINES = [*RULES["ladder"], *RULES["daily"], RULES["boss"]]
V2 = tougher.load(SITE / "v2.json")
NODE = """
import fs from "node:fs";
import {gunzipSync} from "node:zlib";
const {readModel, read, openRound} = await import(process.argv[1] + "/judge.js");
const at = name => fs.readFileSync(process.argv[1] + "/" + name);
const rules = JSON.parse(at("rules.json")), file = gunzipSync(at("model.bin.gz"));
const model = readModel(file.buffer.slice(file.byteOffset, file.byteOffset + file.length));
const v2 = JSON.parse(at("v2.json"));
console.log(JSON.stringify(JSON.parse(fs.readFileSync(0)).map(({engine, lies, tougher}) => {
  const round = openRound(rules, model, JSON.parse(at(`e${engine}.json`)), tougher ? v2 : null);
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


@pytest.mark.parametrize("version", [1, 2])
def test_browser_and_python_agree_on_every_engine(version):
    judge = lie.judge if version == 1 else tougher.judge_with(V2)
    asked, wanted, every = [], [], []
    for engine in ENGINES:
        game = load(engine)
        rng = np.random.default_rng([9, engine])
        lies = np.concatenate([[np.full((game.pens, lie.FLIGHTS), np.nan)],
                               *(play(rng, game, who, 4)[0] for who in KINDS)])
        asked.append({"engine": engine, "tougher": version == 2, "lies": [lie.write(one) for one in lies]})
        every.append(lies)
        wanted.append(judge([game] * len(lies), lies))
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
    rows = PLAYERS["ladder"] + PLAYERS["daily"] + PLAYERS["boss"]
    assert [r["engine"] for r in rows] == ENGINES and PLAYERS["players"] == "simulated"
    assert .2 <= PLAYERS["mean"]["ladder"]["first-time"] <= .35
    for group in ("ladder", "daily", "boss"):
        mean = PLAYERS["mean"][group]
        assert mean["first-time"] < mean["practised"] < mean["expert"]


def test_a_sent_lie_is_judged_again_and_kept_without_its_sender(monkeypatch):
    stored = {}
    monkeypatch.setattr(index, "store", stored.__setitem__)
    client, engine = TestClient(index.app), RULES["ladder"][0]
    game = load(engine)
    joins = game.trend[:, -lie.FLIGHTS - 5:-lie.FLIGHTS].mean(axis=1, keepdims=True)
    good = {"engine": engine, "lie": lie.write(joins + np.linspace(0, .1, lie.FLIGHTS))}
    monkeypatch.delenv("BLOB_STORE_ID", raising=False)
    monkeypatch.delenv("BLOB_READ_WRITE_TOKEN", raising=False)
    off = client.post("/api/lie", json=good).json()
    assert off["fooled"] and not off["saved"] and not stored
    monkeypatch.setenv("BLOB_STORE_ID", "test")
    assert client.post("/api/lie", json=good).json()["saved"]
    (name, record), = stored.items()
    assert name.startswith("lies/worked/") and set(record) == {"engine", "version", "lie", "fooled", "said"}
    for junk in ({"engine": 3}, {"version": 1}, {"lie": ""}, {"lie": "." * 45 + "~" + "." * 45},
                 {"lie": "A" * 5000}, {"lie": good["lie"].replace("~", "<")}, {"fooled": True}):
        assert client.post("/api/lie", json=good | junk).status_code == 422
    assert len(stored) == 1

    def broken(*_):
        raise OSError("store is down")
    monkeypatch.setattr(index, "store", broken)
    assert client.post("/api/lie", json=good).json() == off


def test_the_page_shows_the_published_record():
    page = build_record.PAGE.read_text()
    assert build_record.START + build_record.render() + build_record.END in page


def result(caught_more, alarms, before):
    return {"gain_95": [caught_more, .5], "false_alarms": {"v1": before, "v2": alarms}}


def test_a_version_is_released_only_if_it_catches_more_without_more_false_alarms():
    good = result(.1, 3, 3)
    assert release(good, None) and release(good, good)
    for bad in (result(.1, 4, 3), result(-.01, 1, 3), result(0, 1, 3)):
        assert not release(bad, None) and not release(good, bad)


def test_the_rehearsal_is_refused_because_it_does_not_beat_the_live_boss():
    rehearsal = json.loads((ROOT / "results" / "game_rehearsal.json").read_text())
    against = rehearsal["against_the_live_boss"]["caught"]
    assert against["new"] < against["live"] and not rehearsal["would_be_released"]


def test_every_attempt_draws_its_own_test_engines():
    tests = [{u for u, part in split(k).items() if part == "test"} for k in (1, 2, 3, 4)]
    assert all(a != b for i, a in enumerate(tests) for b in tests[i + 1:])

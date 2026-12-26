import json
import shutil
from functools import cache

import pytest

from rul import data
from scripts import build_demo

SABOTAGES = ["freeze", "noise", "shift", "unplug", "swap", "drift"]
needs_node = pytest.mark.skipif(not shutil.which("node"), reason="no node")


@cache
def load(name):
    return json.loads((build_demo.OUT / name).read_text())


def recorded(kind):
    return load("recordings.json")[kind]


def send(**scenario):
    """One body from site/sabotage.js, on the committed demo data."""
    return build_demo.requests(load("engines.json"), [scenario])[0]


@needs_node
def test_recordings_are_what_the_api_says_now():
    assert load("recordings.json") == build_demo.recordings(load("engines.json"))
    assert list(load("recordings.json")) == SABOTAGES


@needs_node
def test_noise_repeats_and_earlier_readings_are_untouched():
    real = load("engines.json")[0]["sensors"]["s2"]
    for kind, size in [("freeze", None), ("noise", 4), ("shift", -4), ("unplug", None),
                       ("drift", 3)]:
        scenario = {"sabotage": kind, "engine": 40, "sensor": "s2", "from": 100, "size": size}
        first, again = send(**scenario), send(**scenario)
        assert first == again
        broken = first["sensors"]["s2"]
        assert broken[:99] == real[:99] and broken[99:] != real[99:]
        others = load("engines.json")[0]["sensors"]
        assert all(first["sensors"][s] == others[s] for s in others if s != "s2")
        if kind == "unplug":
            assert set(broken[99:]) == {None}
        if kind == "freeze":
            assert set(broken[99:]) == {real[99]}


@needs_node
def test_sizes_are_in_healthy_spreads():
    files = load("engines.json")
    real, spread = files[0]["sensors"]["s2"], build_demo.node("m.SPREAD")["s2"]
    scenario = {"engine": 40, "sensor": "s2", "from": 2}
    shifted = send(sabotage="shift", size=2, **scenario)["sensors"]["s2"]
    assert shifted[50] - real[50] == pytest.approx(2 * spread, abs=1e-4)
    drifted = send(sabotage="drift", size=3, **scenario)["sensors"]["s2"]
    assert drifted[100] - real[100] == pytest.approx(3 * spread, abs=1e-4)  # 100 flights of drift


@needs_node
@pytest.mark.skipif(not (data.RAW / data.FILES[0]).exists(), reason="no NASA files")
def test_spread_is_the_training_data():
    assert build_demo.node("m.SPREAD") == build_demo.spread()


def test_the_drift_example_beats_the_detector():
    """What the page claims: never noticed, still Trust, and more wrong than with no drift."""
    drift, files = recorded("drift"), load("engines.json")
    start = drift["scenario"]["from"]
    e = next(e for e in files if e["unit"] == drift["scenario"]["engine"])
    after = [step for step in drift["reply"]["trace"] if step["cycle"] >= start]
    assert all(step["state"] == "TRUST" and not step["reasons"] for step in after)
    clean = build_demo.reply({"cycles": e["cycles"], "sensors": e["sensors"]})
    assert clean["state"] == "TRUST"
    if build_demo.shutil.which("node"):  # the number the page quotes
        assert build_demo.node("m.DRIFT_CLEAN") == round(clean["predicted"])
    assert drift["reply"]["predicted"] < clean["predicted"] - 5 < e["true_left"] - 5


@needs_node
def test_shared_links_round_trip():
    files, scenarios = load("engines.json"), list(build_demo.defaults().values())
    scenarios += [{"sabotage": "shift", "engine": 77, "sensor": "s21", "from": 2, "size": 2},
                  {"sabotage": "freeze", "engine": 12, "sensor": "s15", "from": 216}]
    parsed = build_demo.node("input.scenarios.map(s => m.parseLink(input.files, m.linkFor(s)))",
                             {"files": files, "scenarios": scenarios})
    assert parsed == [{"chosen": s, "bad": []} for s in scenarios]


@needs_node
def test_malformed_links_fall_back_to_a_default():
    links = ["?sabotage=__proto__", "?sabotage=<script>", "?engine=999&sensor=toString&from=1e9",
             "?sabotage=swap&engine=40&from=3", "?sabotage=noise&size=7&from=2.5", "?engine=77"]
    parsed = build_demo.node("input.links.map(l => m.parseLink(input.files, l))",
                             {"files": load("engines.json"), "links": links})
    default = build_demo.defaults()
    assert [p["bad"] for p in parsed] == [
        ["sabotage"], ["sabotage"], ["engine", "sensor", "from"], ["engine", "from"],
        ["from", "size"], []]
    assert [p["chosen"] for p in parsed[:5]] == [
        default["freeze"], default["freeze"], default["freeze"], default["swap"],
        default["noise"]]
    assert parsed[5]["chosen"] == {**default["freeze"], "engine": 77}


@needs_node
def test_the_page_shows_what_moved_the_last_prediction():
    for kind in SABOTAGES:  # the recorded fallback must be able to show it too
        reply = recorded(kind)["reply"]
        assert ("contributions" in reply) == (reply["state"] != "DONT_TRUST"), kind
        if "contributions" not in reply:
            continue
        sensors = {k: v for k, v in reply["contributions"]["sensors"].items() if k != "cycle"}
        top = build_demo.node("m.movers(input)", reply["contributions"])
        assert top == [[k, sensors[k]] for k in sorted(sensors, key=lambda k: -abs(sensors[k]))[:3]]
        assert (reply["cycle"], reply["predicted"]) == (
            reply["trace"][-1]["cycle"], reply["trace"][-1]["predicted"])
    code = (build_demo.ROOT / "site" / "demo.js").read_text()
    assert "contributions, predicted, cycle, state} = run.reply" in code
    for label in ("not what is causing the wear", "so there is no prediction to explain"):
        assert label in code


def test_the_guided_run_starts_where_both_answers_agree():
    freeze = recorded("freeze")
    before = [s for s in freeze["reply"]["trace"] if s["cycle"] < freeze["scenario"]["from"]]
    assert all(s["predicted"] == s["unprotected"] for s in before)


def test_the_other_examples_are_noticed():
    for kind in ["freeze", "noise", "shift", "unplug"]:
        scenario, trace = recorded(kind)["scenario"], recorded(kind)["reply"]["trace"]
        assert any(r["sensor"] == scenario["sensor"] for step in trace for r in step["reasons"])
    assert recorded("swap")["reply"]["state"] == "DONT_TRUST"


@pytest.mark.skipif(not all((data.RAW / f).exists() for f in data.FILES), reason="no NASA files")
def test_demo_engines_match_the_nasa_files():
    assert load("engines.json")[:-1] == build_demo.fd001_engines()


@pytest.mark.skipif(not build_demo.ARCHIVE.exists(), reason="no NASA archive (FD002)")
def test_the_unfamiliar_engine_matches_the_nasa_files():
    assert load("engines.json")[-1] == build_demo.unfamiliar_engine()


def test_demo_data_stays_small():
    assert sum(f.stat().st_size for f in build_demo.OUT.iterdir()) < 400_000

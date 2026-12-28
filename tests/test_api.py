import json
import zipfile
from importlib.metadata import requires
from pathlib import Path

import pandas as pd
import pytest
from fastapi.testclient import TestClient
from packaging.requirements import Requirement
from packaging.utils import canonicalize_name

from api.index import DETECTOR, LIMITS, MAX_BYTES, SENSORS, app
from rul.artifact import Artifact
from rul.data import COLUMNS, RAW

client = TestClient(app)


@pytest.fixture
def history():
    """The first 60 cycles of the healthy demo engine, which is in the repo."""
    engines = json.loads((Path(__file__).parents[1] / "site/demo/engines.json").read_text())
    engine = next(e for e in engines if e["unit"] == 12)
    return {"cycles": engine["cycles"][:60],
            "sensors": {s: engine["sensors"][s][:60] for s in SENSORS}}


def ask(body, **extra):
    return client.post("/api/predict", json=body | extra)


def test_live_answer_equals_the_batch_pipeline(history):
    batch = pd.DataFrame(history["sensors"])[SENSORS].assign(unit=7, cycle=history["cycles"])
    model = Artifact()
    expected = model.predict(model.features(batch))["predicted"].round(2)
    steps = ask(history, trace=True, unprotected=True).json()["trace"]
    assert [step["unprotected"] for step in steps] == expected.tolist()


def test_trace_equals_one_call_per_cycle(history):
    trace = ask(history, trace=True).json()["trace"]
    for n in (1, 29, 30, 45, 60):
        cut = {"cycles": history["cycles"][:n],
               "sensors": {s: v[:n] for s, v in history["sensors"].items()}}
        reply = ask(cut).json()
        assert {key: reply[key] for key in trace[n - 1]} == trace[n - 1]


def test_short_history_is_flagged_and_long_one_is_trusted(history):
    trace = ask(history, trace=True).json()["trace"]
    assert [s["state"] for s in trace] == ["CAUTION"] * 29 + ["TRUST"] * 31


def freeze(history, *sensors):
    for s in sensors:
        history["sensors"][s][-20:] = [history["sensors"][s][-20]] * 20


def test_live_states_and_repairs_are_the_evaluated_detectors(history):
    freeze(history, "s4")
    history["sensors"]["s9"][-1] = None
    batch = pd.DataFrame(history["sensors"], dtype=float)[SENSORS].assign(
        unit=1, cycle=history["cycles"])
    verdict, model = DETECTOR.check(batch), Artifact()
    repaired = model.predict(DETECTOR.repaired_features(batch, verdict, model.config))
    trace = ask(history, trace=True).json()["trace"]
    assert [s["state"] for s in trace] == verdict.state.tolist()
    assert [s["predicted"] for s in trace] == repaired["predicted"].round(2).tolist()


def test_the_live_limits_are_the_evaluated_ones():
    evaluated = json.loads((Path(__file__).parents[1] / "results/trust.json").read_text())["tune"]["limits"]
    assert DETECTOR.limits == evaluated


def test_one_frozen_sensor_is_named_and_the_range_covers_both_answers(history):
    freeze(history, "s4")
    reply = ask(history, unprotected=True).json()
    assert reply["state"] == "CAUTION"
    assert [(r["sensor"], r["problem"]) for r in reply["reasons"]] == [("s4", "frozen")]
    low, high = reply["range"]
    assert low <= reply["unprotected"] <= high and low <= reply["predicted"] <= high


def test_three_bad_sensors_get_no_number(history):
    freeze(history, "s4", "s9", "s15")
    reply = ask(history, unprotected=True).json()
    assert (reply["state"], reply["predicted"], reply["range"]) == ("DONT_TRUST", None, None)
    assert {"s4", "s9", "s15"} <= {r["sensor"] for r in reply["reasons"]}
    assert reply["unprotected"] is not None and "contributions" not in reply


@pytest.mark.parametrize("factor, status", [(0.97, 200), (0.7, 422)])  # 0.7 leaves the unit limits
def test_unfamiliar_engine_gets_no_number(history, factor, status):
    history["sensors"] = {
        s: [v * factor for v in values] for s, values in history["sensors"].items()}
    scaled = pd.DataFrame(history["sensors"]).assign(unit=1, cycle=history["cycles"])
    assert DETECTOR.check(scaled).state[-1] == "DONT_TRUST"
    reply = ask(history)
    assert reply.status_code == status and reply.json().get("predicted") is None


@pytest.mark.parametrize("spoil", [
    lambda h: h["cycles"].reverse(),
    lambda h: h["cycles"].__setitem__(5, 99),
    lambda h: h["cycles"].__setitem__(0, 0),
    lambda h: h["sensors"].pop("s2"),
    lambda h: h["sensors"].update(s1=[1.0] * 60),
    lambda h: h["sensors"]["s2"].pop(),
    lambda h: h["sensors"]["s2"].__setitem__(3, 1e9),
    lambda h: h["sensors"]["s2"].__setitem__(0, None),
    lambda h: h["sensors"]["s2"].__setitem__(3, "hot"),
    lambda h: h.update(cycles=[], sensors={s: [] for s in SENSORS}),
    lambda h: h.update(cycles=list(range(1, 602)), sensors={s: [1.0] * 601 for s in SENSORS}),
    lambda h: h.update(surprise=1),
    lambda h: h.update(cycles=list(range(10**30, 10**30 + 60))),
])
def test_bad_input_is_refused(history, spoil):
    spoil(history)
    assert ask(history).status_code == 422


CELSIUS, FAHRENHEIT, KELVIN = (
    lambda r: r / 1.8 - 273.15, lambda r: r - 459.67, lambda r: r / 1.8)
BAR, KPA = lambda p: p * 0.0689476, lambda p: p * 6.89476


@pytest.mark.parametrize("cycles", [1, 5, 30, 60])
@pytest.mark.parametrize("sensors, convert, unit", [
    *[(s, f, "degrees Rankine") for f in (CELSIUS, FAHRENHEIT, KELVIN)
      for s in (["s2"], ["s3"], ["s4"], ["s2", "s3", "s4"])],
    *[(s, f, "psia") for f in (BAR, KPA) for s in (["s7"], ["s11"], ["s7", "s11"])]])
def test_wrong_units_are_refused_by_name(history, sensors, convert, unit, cycles):
    cut = {"cycles": history["cycles"][:cycles],
           "sensors": {s: v[:cycles] for s, v in history["sensors"].items()}}
    for s in sensors:
        cut["sensors"][s] = [convert(v) for v in cut["sensors"][s]]
    reply = ask(cut)
    assert reply.status_code == 422
    problem = reply.json()["detail"][0]["problem"]
    assert f"every {sensors[0]} reading" in problem and unit in problem


@pytest.mark.parametrize("sensor", SENSORS)
@pytest.mark.parametrize("wrong", [
    lambda values: [0.0] * 60,  # dead from the start
    lambda values: values[:1] + [0.0] * 59,
    lambda values: values[:30] + [9999.0] * 30,  # breaks later
    lambda values: [9999.0] * 60,  # an error code from the start
    lambda values: [-999.0] * 60,
    lambda values: [65535.0] * 59 + [None],
])
def test_a_broken_sensor_gets_a_verdict_not_an_error(history, sensor, wrong):
    history["sensors"][sensor] = wrong(history["sensors"][sensor])
    reply = ask(history).json()
    assert reply["state"] != "TRUST" and sensor in {r["sensor"] for r in reply["reasons"]}


@pytest.mark.parametrize("sensor", LIMITS)
@pytest.mark.parametrize("cycles", [1, 2, 7, 8])
def test_a_stuck_impossible_value_is_refused_until_it_can_be_named(history, sensor, cycles):
    cut = {"cycles": history["cycles"][:cycles],
           "sensors": {s: v[:cycles] for s, v in history["sensors"].items()}}
    cut["sensors"][sensor] = [9999.0 if LIMITS[sensor][1] < 9999 else 65535.0] * cycles
    reply = ask(cut)
    if cycles < 8:
        assert reply.status_code == 422
    else:
        assert reply.json()["state"] == "CAUTION"
        assert sensor in {r["sensor"] for r in reply.json()["reasons"]}


@pytest.mark.parametrize("sensor", LIMITS)
@pytest.mark.parametrize("gap", range(1, 9))
def test_an_impossible_value_with_a_gap_never_gets_an_unnamed_number(history, sensor, gap):
    """A missing reading restarts the count of repeats."""
    cut = {"cycles": history["cycles"][:9],
           "sensors": {s: v[:9] for s, v in history["sensors"].items()}}
    cut["sensors"][sensor] = [9999.0 if LIMITS[sensor][1] < 9999 else 65535.0] * 9
    cut["sensors"][sensor][gap] = None
    reply = ask(cut)
    assert reply.status_code == 422 or sensor in {r["sensor"] for r in reply.json()["reasons"]}


@pytest.mark.skipif(not (RAW / "CMAPSSData.zip").exists(), reason="no NASA archive")
def test_every_nasa_engine_is_well_inside_the_limits():
    """All four data sets, so all six operating settings and both failure types."""
    with zipfile.ZipFile(RAW / "CMAPSSData.zip") as zipped:
        for name in (f"{part}_FD00{n}.txt" for part in ("train", "test") for n in range(1, 5)):
            df = pd.read_csv(zipped.open(name), sep=r"\s+", header=None, names=COLUMNS)
            for s, (low, high, _) in LIMITS.items():
                assert low * 1.03 < df[s].min() and df[s].max() < high * 0.97, (name, s)


def test_refuses_nan_and_oversized_bodies(history):
    history["sensors"]["s2"][3] = float("nan")
    assert client.post("/api/predict", content=json.dumps(history),
                       headers={"content-type": "application/json"}).status_code == 422
    assert client.post("/api/predict", content=b"x" * (MAX_BYTES + 1)).status_code == 413


def test_errors_do_not_echo_the_input():
    reply = client.post("/api/predict", json={"cycles": [1], "sensors": {"a": [""] * 40_000}})
    assert reply.status_code == 422 and len(reply.content) < 2_000


def test_missing_readings(history):
    history["sensors"]["s2"][-3] = None
    assert ask(history).json()["state"] == "TRUST"  # one old gap is normal
    history["sensors"]["s2"][-1] = None
    reply = ask(history).json()
    assert (reply["state"], reply["reasons"][0]["problem"]) == ("CAUTION", "missing")
    for s in SENSORS:
        history["sensors"][s][-1] = None
    assert ask(history).json()["predicted"] is None


def test_estimate_is_inside_its_range_and_contributions_add_up(history):
    trace = ask(history, trace=True).json()
    assert all(s["range"][0] <= s["predicted"] <= s["range"][1] for s in trace["trace"])
    parts = trace["contributions"]
    assert sum(parts["sensors"].values()) + parts["start"] == pytest.approx(
        parts["total_before_cap"], abs=0.1)


def test_health_and_model_info():
    assert client.get("/api/health").json()["status"] == "ok"
    assert client.get("/api/model-info").json()["version"] == "fd001-v1"


def test_deployed_packages_are_all_pinned_all_needed_and_the_tested_versions():
    root = Path(__file__).parents[1]
    tested, deployed = ([line for line in (root / name).read_text().splitlines()
                         if line and not line.startswith("#")]
                        for name in ("requirements.txt", "api/requirements.txt"))
    assert set(deployed) <= set(tested) and all("==" in line for line in deployed)
    vercel = {"python_version": "3.12", "python_full_version": "3.12.0", "sys_platform": "linux",
              "platform_system": "Linux", "os_name": "posix", "extra": ""}
    needed = {"fastapi", "pydantic", "lightgbm", "numpy", "pandas", "scipy", "vercel-blob"}  # the API's imports
    queue = list(needed)
    while queue:
        for need in map(Requirement, requires(queue.pop()) or []):
            name = canonicalize_name(need.name)
            if name not in needed and (not need.marker or need.marker.evaluate(vercel)):
                needed.add(name)
                queue.append(name)
    assert {line.split("==")[0] for line in deployed} == needed

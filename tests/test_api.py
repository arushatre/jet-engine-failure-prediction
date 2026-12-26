import json

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from api.index import LONGEST_REPEAT, MAX_BYTES, SENSORS, app
from rul.artifact import Artifact

client = TestClient(app)


@pytest.fixture
def history():
    """A made-up engine whose readings always change, so the tests need no download."""
    rng = np.random.default_rng(0)
    return {"cycles": list(range(1, 61)),
            "sensors": {s: (500 + rng.normal(size=60).cumsum()).tolist() for s in SENSORS}}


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


def test_frozen_sensor_gets_no_number_and_is_named(history):
    limit = LONGEST_REPEAT["s4"]
    history["sensors"]["s4"][-limit - 1:] = [500.0] * (limit + 1)
    reply = ask(history, unprotected=True).json()
    assert (reply["state"], reply["predicted"], reply["range"]) == ("DONT_TRUST", None, None)
    assert [r["sensor"] for r in reply["reasons"]] == ["s4"]
    assert reply["unprotected"] is not None and "contributions" not in reply


def test_missing_reading_gets_no_number(history):
    history["sensors"]["s2"][-1] = None
    reply = ask(history).json()
    assert reply["predicted"] is None and reply["reasons"][0]["problem"] == "missing"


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


def test_refuses_nan_and_oversized_bodies(history):
    history["sensors"]["s2"][3] = float("nan")
    assert client.post("/api/predict", content=json.dumps(history),
                       headers={"content-type": "application/json"}).status_code == 422
    assert client.post("/api/predict", content=b"x" * (MAX_BYTES + 1)).status_code == 413


def test_errors_do_not_echo_the_input():
    reply = client.post("/api/predict", json={"cycles": [1], "sensors": {"a": [""] * 40_000}})
    assert reply.status_code == 422 and len(reply.content) < 2_000


def test_old_gaps_lower_trust_but_do_not_look_frozen(history):
    history["sensors"]["s2"][-3] = None
    reply = ask(history).json()
    assert (reply["state"], reply["reasons"][0]["problem"]) == ("CAUTION", "missing")
    history["sensors"]["s2"][-20:-1] = [None] * 19
    assert ask(history).json()["state"] == "DONT_TRUST"


def test_estimate_is_inside_its_range_and_contributions_add_up(history):
    trace = ask(history, trace=True).json()
    assert all(s["range"][0] <= s["predicted"] <= s["range"][1] for s in trace["trace"])
    parts = trace["contributions"]
    assert sum(parts["sensors"].values()) + parts["start"] == pytest.approx(
        parts["total_before_cap"], abs=0.1)


def test_health_and_model_info():
    assert client.get("/api/health").json()["status"] == "ok"
    assert client.get("/api/model-info").json()["version"] == "fd001-v1"

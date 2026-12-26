"""Write the data behind the sabotage demo: `python scripts/build_demo.py`."""
import json
import sys
from pathlib import Path

from fastapi.testclient import TestClient

ROOT = Path(__file__).parents[1]
sys.path.insert(0, str(ROOT))

from api.index import SENSORS, app
from rul import data

OUT = ROOT / "site" / "demo"
UNITS = [40, 77, 12]  # 12 is the healthy one: 217 flights recorded, 124 left
# Of 14 sensors and every start from flight 31 to 20 before the end, this freeze moves engine
# 40's unprotected answer most (31.07 to 41.27; flight 111 ties).
SCENARIO = {"engine": 40, "sensor": "s2", "from": 110}


def engines():
    test, truth = data.load_test()
    rows = []
    for unit in UNITS:
        e = test[test["unit"] == unit]
        rows.append({"unit": unit, "true_left": int(truth[unit]), "cycles": e["cycle"].tolist(),
                     "sensors": {s: e[s].tolist() for s in SENSORS}})
    return rows


def request(rows, scenario):
    """The body demo.js sends: the chosen sensor repeats its reading at `from` to the end."""
    e = next(r for r in rows if r["unit"] == scenario["engine"])
    name, start = scenario["sensor"], scenario["from"]
    held = e["sensors"][name][start - 1]
    frozen = [held if c >= start else v for c, v in zip(e["cycles"], e["sensors"][name])]
    return {"cycles": e["cycles"], "sensors": {**e["sensors"], name: frozen},
            "trace": True, "unprotected": True}


def reply(rows, scenario):
    response = TestClient(app).post("/api/predict", json=request(rows, scenario))
    response.raise_for_status()
    body = response.json()
    del body["latency_ms"]  # changes every run, and a recording has no live latency to show
    return body


def write(name, value):
    (OUT / name).write_text(json.dumps(value, separators=(",", ":")) + "\n")


if __name__ == "__main__":
    data.fetch()
    OUT.mkdir(parents=True, exist_ok=True)
    rows = engines()
    write("engines.json", rows)
    write("recording.json", {"scenario": SCENARIO, "reply": reply(rows, SCENARIO)})

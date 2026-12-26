"""How typical is the freeze the demo loads? `python scripts/demo_typical.py`.

For each FD001 demo engine: every sensor, and every third start flight from flight 2 on, frozen
and sent to the API as the page sends it. The model and the detector are used as they are.
Writes results/demo_typical.json.
"""
import contextlib
import io
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).parents[1]
sys.path.insert(0, str(ROOT))

from api.index import SENSORS, History, predict
from scripts import build_demo

OUT = ROOT / "results" / "demo_typical.json"
EVERY = 3  # start flights: 2, 5, 8, ... to the one before the last


def answer(body):
    with contextlib.redirect_stdout(io.StringIO()):  # the API logs one line per call
        return predict(History(**body | {"trace": False}))


def engine(files, e):
    starts = range(2, len(e["cycles"]), EVERY)
    scenarios = [{"sabotage": "freeze", "engine": e["unit"], "sensor": s, "from": start}
                 for s in SENSORS for start in starts]
    clean = answer({"cycles": e["cycles"], "sensors": e["sensors"], "unprotected": True})
    moves, count = [], dict.fromkeys(["closer", "further", "equal", "no_answer"], 0)
    for body in build_demo.requests(files, scenarios):
        reply = answer(body)
        moves.append(abs(reply["unprotected"] - clean["unprotected"]))
        if reply["predicted"] is None:  # Do not trust: there is no number to compare
            count["no_answer"] += 1
            continue
        gain = (abs(reply["unprotected"] - e["true_left"])
                - abs(reply["predicted"] - e["true_left"]))
        count["closer" if gain > 1e-9 else "further" if gain < -1e-9 else "equal"] += 1
    worst = scenarios[int(np.argmax(moves))]
    return {"runs": len(scenarios),
            "moves_unchecked_answer": {"median": round(float(np.median(moves)), 2),
                                       "p90": round(float(np.percentile(moves, 90)), 2),
                                       "max": round(max(moves), 2),
                                       "max_at": {k: worst[k] for k in ("sensor", "from")}},
            "failcast_against_unchecked": {k: round(n / len(scenarios), 4)
                                           for k, n in count.items()}}


def measure():
    files = json.loads((build_demo.OUT / "engines.json").read_text())
    return {str(e["unit"]): engine(files, e) for e in files if "set" not in e}


if __name__ == "__main__":
    OUT.write_text(json.dumps(measure(), indent=1) + "\n")

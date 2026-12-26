"""Live predictions for one engine at a time. Stateless: nothing sent here is stored."""
import json
import math
import sys
import time
from pathlib import Path

import pandas as pd
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, Field, model_validator

sys.path.insert(0, str(Path(__file__).parents[1]))

from rul.artifact import Artifact
from rul.checks import LIMITS, repeat_lengths

STARTED = time.perf_counter()
MODEL = Artifact()
SENSORS = MODEL.meta["sensors"]
LONGEST_REPEAT = json.loads(LIMITS.read_text())["longest_repeat"]
TESTED_HISTORY = 30  # validation never scored an engine with fewer cycles
MAX_CYCLES = 600
MAX_BYTES = 200_000

app = FastAPI(title="Failcast engine API", docs_url="/api/docs", openapi_url="/api/openapi.json",
              redoc_url=None)


class History(BaseModel):
    """Consecutive cycles of one engine, oldest first, in the units of the NASA files."""
    model_config = ConfigDict(extra="forbid")
    cycles: list[int] = Field(min_length=1, max_length=MAX_CYCLES)
    sensors: dict[str, list[float | None]]
    trace: bool = False  # return every cycle, not only the last
    unprotected: bool = False  # also return what the model says with no checks

    @model_validator(mode="after")
    def consistent(self):
        if self.cycles[0] < 1 or any(b - a != 1 for a, b in zip(self.cycles, self.cycles[1:])):
            raise ValueError("cycles must be consecutive whole numbers from 1 upwards")
        if set(self.sensors) != set(SENSORS):
            raise ValueError(f"sensors must be exactly {', '.join(SENSORS)}")
        for name, values in self.sensors.items():
            if len(values) != len(self.cycles):
                raise ValueError(f"{name} needs one reading per cycle, or null if missing")
            if any(v is not None and not (math.isfinite(v) and abs(v) < 1e6) for v in values):
                raise ValueError(f"{name} has an impossible reading")
        return self


@app.middleware("http")
async def limit_size(request: Request, call_next):
    if request.method == "POST":
        length = request.headers.get("content-length", "")
        if not length.isdigit():
            return JSONResponse({"detail": "Content-Length is required"}, 411)
        if int(length) > MAX_BYTES:
            return JSONResponse({"detail": f"send at most {MAX_BYTES} bytes"}, 413)
    return await call_next(request)


@app.get("/api/health")
def health():
    return {"status": "ok", "model": MODEL.meta["version"],
            "instance_age_s": round(time.perf_counter() - STARTED, 1)}


@app.get("/api/model-info")
def model_info():
    return MODEL.meta


def check(row_repeats, row_missing, seen):
    """Trust state and reasons for one cycle."""
    reasons = [{"sensor": s, "problem": "missing", "detail": "no reading this cycle"}
               for s in SENSORS if row_missing[s]]
    reasons += [{"sensor": s, "problem": "frozen",
                 "detail": f"same value for {row_repeats[s]} cycles; the longest in training "
                           f"was {LONGEST_REPEAT[s]}"}
                for s in SENSORS if not row_missing[s] and row_repeats[s] > LONGEST_REPEAT[s]]
    if reasons:
        return "DONT_TRUST", reasons
    if seen < TESTED_HISTORY:
        return "CAUTION", [{"sensor": None, "problem": "short history",
                            "detail": f"{seen} cycles seen; tested only from {TESTED_HISTORY}"}]
    return "TRUST", []


@app.post("/api/predict")
def predict(body: History):
    start = time.perf_counter()
    readings = pd.DataFrame({s: body.sensors[s] for s in SENSORS}, dtype=float)
    missing = readings.isna()
    if missing.iloc[0].any():
        return JSONResponse({"detail": "the first cycle needs a reading from every sensor"}, 422)
    history = readings.ffill().assign(unit=1, cycle=body.cycles)
    features = MODEL.features(history)
    kept = features if body.trace else features.tail(1)
    predictions = MODEL.predict(kept)
    repeats = repeat_lengths(history, SENSORS)
    alert_below = MODEL.meta["alert_below"]
    steps = []
    for i, p in predictions.iterrows():
        state, reasons = check(repeats.loc[i], missing.loc[i], i + 1)
        answer = {"predicted": round(p["predicted"], 2),
                  "range": [round(p["low"], 2), round(p["high"], 2)],
                  "alert": bool(p["predicted"] < alert_below),
                  "early_warning": bool(p["warning"] < alert_below)}
        step = {"cycle": body.cycles[i], "state": state, "reasons": reasons,
                **(dict.fromkeys(answer) if state == "DONT_TRUST" else answer)}
        if body.unprotected:
            step["unprotected"] = answer["predicted"]
        steps.append(step)
    reply = {"model": MODEL.meta["version"], **steps[-1]}
    if steps[-1]["state"] != "DONT_TRUST":
        by_sensor, base = MODEL.contributions(features.tail(1))
        reply["contributions"] = {"start": round(base, 2), **by_sensor.round(2).to_dict()}
    if body.trace:
        reply["trace"] = steps
    reply["latency_ms"] = round((time.perf_counter() - start) * 1000, 1)
    print(json.dumps({"model": reply["model"], "state": reply["state"],
                      "cycles": len(body.cycles), "latency_ms": reply["latency_ms"]}))
    return reply

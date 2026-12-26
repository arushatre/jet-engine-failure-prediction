"""Live predictions for one engine at a time. Stateless: nothing sent here is stored."""
import ctypes
import json
import math
import sys
import time
from pathlib import Path
from typing import Annotated

import pandas as pd
from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, Field, model_validator

sys.path.insert(0, str(Path(__file__).parents[1]))

if sys.platform == "linux":  # LightGBM needs this, and Vercel's production machines lack it
    ctypes.CDLL(str(Path(__file__).parent / "lib" / "libgomp.so.1"), mode=ctypes.RTLD_GLOBAL)

from rul.artifact import Artifact
from rul.checks import LIMITS, repeat_lengths

STARTED = time.perf_counter()
MODEL = Artifact()
SENSORS = MODEL.meta["sensors"]
LONGEST_REPEAT = json.loads(LIMITS.read_text())["longest_repeat"]
TESTED_HISTORY = 30  # validation never scored an engine with fewer cycles
MAX_CYCLES = 600
MAX_GAPS = 3  # missing readings allowed in one sensor's window; phase 2 will tune this
MAX_BYTES = 200_000

app = FastAPI(title="Failcast engine API", docs_url="/api/docs", openapi_url="/api/openapi.json",
              redoc_url=None)


class History(BaseModel):
    """Consecutive cycles of one engine, oldest first, in the units of the NASA files.

    Send the whole history when you have it. The last 30 cycles are enough, but rounding inside
    the rolling features can then move the answer by a fraction of a cycle.
    """
    model_config = ConfigDict(extra="forbid")
    cycles: list[Annotated[int, Field(ge=1, le=100_000)]] = Field(
        min_length=1, max_length=MAX_CYCLES)
    sensors: dict[str, list[float | None]]
    trace: bool = False  # return every cycle, not only the last
    unprotected: bool = False  # also return what the model says with no checks

    @model_validator(mode="after")
    def consistent(self):
        if any(b - a != 1 for a, b in zip(self.cycles, self.cycles[1:])):
            raise ValueError("cycles must be consecutive whole numbers")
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


@app.exception_handler(RequestValidationError)
async def explain(_, error):
    """Say what was wrong without echoing the input back."""
    problems = [{"where": ".".join(str(part)[:20] for part in e["loc"]), "problem": e["msg"][:200]}
                for e in error.errors()[:5]]
    return JSONResponse({"detail": problems}, 422)


@app.get("/api/health")
def health():
    return {"status": "ok", "model": MODEL.meta["version"],
            "instance_age_s": round(time.perf_counter() - STARTED, 1)}


@app.get("/api/model-info")
def model_info():
    return MODEL.meta


def check(repeats, gaps, missing, seen):
    """Trust state and reasons for one cycle."""
    broken, doubts = [], []
    for s in SENSORS:
        if missing[s]:
            broken.append((s, "missing", "no reading this cycle"))
        elif gaps[s] > MAX_GAPS:
            broken.append((s, "missing", f"{gaps[s]:.0f} of its last 30 readings are missing"))
        elif gaps[s]:
            doubts.append((s, "missing", f"{gaps[s]:.0f} of its last 30 readings are missing"))
        if repeats[s] > LONGEST_REPEAT[s]:
            limit = LONGEST_REPEAT[s]
            detail = f"same value for {repeats[s]} cycles; the longest in training was {limit}"
            broken.append((s, "frozen", detail))
    if seen < TESTED_HISTORY:
        doubts.append((None, "short history",
                       f"{seen} cycles seen; tested only from {TESTED_HISTORY}"))
    state = "DONT_TRUST" if broken else "CAUTION" if doubts else "TRUST"
    return state, [dict(zip(("sensor", "problem", "detail"), reason)) for reason in broken + doubts]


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
    repeats = repeat_lengths(readings.assign(unit=1), SENSORS)  # a gap ends a repeat
    gaps = missing.rolling(MODEL.config.window, min_periods=1).sum()
    alert_below = MODEL.meta["alert_below"]
    steps = []
    for i, p in predictions.iterrows():
        state, reasons = check(repeats.loc[i], gaps.loc[i], missing.loc[i], i + 1)
        answer = {"predicted": round(p["predicted"], 2),
                  # The three models are separate, so the estimate can fall just outside the range.
                  "range": [round(min(p["low"], p["predicted"]), 2),
                            round(max(p["high"], p["predicted"]), 2)],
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
        reply["contributions"] = {
            "start": round(base, 2), "sensors": by_sensor.round(2).to_dict(),
            "total_before_cap": round(base + by_sensor.sum(), 2)}
    if body.trace:
        reply["trace"] = steps
    reply["latency_ms"] = round((time.perf_counter() - start) * 1000, 1)
    print(json.dumps({"model": reply["model"], "state": reply["state"],
                      "cycles": len(body.cycles), "latency_ms": reply["latency_ms"]}))
    return reply

"""Live predictions for one engine at a time, and the lies players send from the game.

Readings sent to /api/predict are never stored. /api/lie stores the lie and nothing about its sender.
"""
import ctypes
import hashlib
import json
import math
import os
import sys
import time
from functools import cache
from pathlib import Path
from typing import Annotated

import numpy as np
import pandas as pd
from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, Field, model_validator

sys.path.insert(0, str(Path(__file__).parents[1]))

if sys.platform == "linux":  # LightGBM needs this, and Vercel's production machines lack it
    ctypes.CDLL(str(Path(__file__).parent / "lib" / "libgomp.so.1"), mode=ctypes.RTLD_GLOBAL)

from game import lie, tougher
from rul.artifact import Artifact
from rul.trust import DONT_TRUST, SERVING, Detector

STARTED = time.perf_counter()
MODEL = Artifact()
SENSORS = MODEL.meta["sensors"]
DETECTOR = Detector.from_json(SERVING.read_text())
MAX_CYCLES = 600
MAX_BYTES = 200_000
GAME = Path(__file__).parents[1] / "site" / "game"
# shortcut: a cap per running copy of the API, not a global one. The free plan allows 2,000 writes a
# month and then locks the store for 30 days, so move the count into a database if lies get popular.
MAX_LIES = 300
kept = 0
# Lowest and highest believable reading, and the unit NASA's C-MAPSS paper gives (s15 and s17 have
# none). Wide enough for all four NASA data sets, but too narrow for a temperature in Celsius,
# Fahrenheit or Kelvin, or a pressure in bar or kPa.
LIMITS = {
    "s2": (400, 800, "degrees Rankine"), "s3": (1200, 2000, "degrees Rankine"),
    "s4": (990, 1800, "degrees Rankine"), "s7": (100, 700, "psia"), "s11": (25, 75, "psia"),
    "s8": (1500, 3000, "rpm"), "s13": (1500, 3000, "rpm"),
    "s9": (6000, 12000, "rpm"), "s14": (6000, 12000, "rpm"),
    "s12": (100, 700, "pps/psi"), "s20": (5, 60, "lbm/s"), "s21": (3, 36, "lbm/s")}

app = FastAPI(title="Failcast engine API", docs_url="/api/docs", openapi_url="/api/openapi.json",
              redoc_url=None)


class History(BaseModel):
    """Consecutive cycles of one engine, oldest first, in the units of the NASA files.

    Send the whole history when you have it. The last 30 cycles are enough, but rounding inside
    the rolling features can then move the answer by a fraction of a cycle.

    A sensor is refused as sent in the wrong unit when every reading is outside its wide physical
    limits. One believable reading, a zero, or one value repeated through the last 8 readings (an
    error code such as 9999) make it a broken sensor, which the trust check judges instead. With
    `trace`, the first cycles of such a history still show numbers, from before it could be named.
    The check compares levels only from 20 cycles, so in a shorter history these can still get a
    number with only a "short history" CAUTION: a sensor that reads zero, a unit that changes
    partway, and a wrong unit whose values stay inside the limits (s20 or s21 in kg/s, or pressures
    in psi above ambient).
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
            low, high, unit = LIMITS.get(name, (-math.inf, math.inf, ""))
            seen = [v for v in values if v is not None]
            # From 8 repeats the trust check always names a stuck sensor. Before that, refusing is safer.
            run = values[:-1] if values[-1] is None else values
            stuck = len(run) >= 8 and None not in run[-8:] and len(set(seen)) == 1
            if seen and not stuck and all(v != 0 and not low <= v <= high for v in seen):
                raise ValueError(f"every {name} reading is outside {low} to {high}: "
                                 f"send {unit}, as in the NASA files")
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


@app.post("/api/predict")
def predict(body: History):
    start = time.perf_counter()
    readings = pd.DataFrame({s: body.sensors[s] for s in SENSORS}, dtype=float)
    if readings.iloc[0].isna().any():
        return JSONResponse({"detail": "the first cycle needs a reading from every sensor"}, 422)
    history = readings.assign(unit=1, cycle=body.cycles)
    verdict = DETECTOR.check(history)
    kept = history.index if body.trace else history.index[-1:]
    alone = MODEL.predict(MODEL.features(history.ffill()).loc[kept])
    features = DETECTOR.repaired_features(history, verdict, MODEL.config).loc[kept]
    repaired = MODEL.predict(features)
    alert_below = MODEL.meta["alert_below"]
    steps = []
    for i in kept:
        naive, fixed = alone.loc[i], repaired.loc[i]
        # The range covers both answers, and always holds the estimate.
        answer = {"predicted": round(fixed["predicted"], 2),
                  "range": [round(min(naive["low"], fixed["low"], fixed["predicted"]), 2),
                            round(max(naive["high"], fixed["high"], fixed["predicted"]), 2)],
                  "alert": bool(fixed["predicted"] < alert_below),
                  "early_warning": bool(fixed["warning"] < alert_below)}
        state = str(verdict.state[i])
        step = {"cycle": body.cycles[i], "state": state, "reasons": verdict.reasons(i),
                **(dict.fromkeys(answer) if state == DONT_TRUST else answer)}
        if body.unprotected:
            step["unprotected"] = round(naive["predicted"], 2)
        steps.append(step)
    reply = {"model": MODEL.meta["version"], **steps[-1]}
    if steps[-1]["state"] != DONT_TRUST:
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


class Lie(BaseModel):
    """One finished round of "Can you fool it?": the drawn lines as text, as in a dare link."""
    model_config = ConfigDict(extra="forbid")
    engine: Annotated[int, Field(ge=1, le=100)]
    lie: Annotated[str, Field(max_length=4 * lie.FLIGHTS + 3)]


@cache
def game_round(engine):
    """The engine as the browser got it and its judge, or None when it is not in the game."""
    rules = json.loads((GAME / "rules.json").read_text())
    if engine not in [*rules["ladder"], *rules["daily"], rules["boss"]]:
        return None
    data = json.loads((GAME / f"e{engine}.json").read_text())
    line = np.array(rules["new"]), np.array(rules["load"])
    version = 2 if engine == rules["boss"] else 1
    judge = lie.judge if version == 1 else tougher.judge_with(tougher.load(GAME / "v2.json"))
    return lie.Round(np.array(data["raw"]), data["last"], data["pens"], line), version, judge


def store(name, record):
    """Keep one lie in the project's private store. The same lie twice is one file."""
    import vercel.blob.sync as blob  # only this route needs it, so other calls start faster

    blob.put_blob(name, json.dumps(record).encode(), access="private", allow_overwrite=True,
                  content_type="application/json")


@app.post("/api/lie")
def keep_lie(body: Lie):
    """Judge a player's lie again here, so nobody can claim a win, and keep it for training."""
    global kept
    found = game_round(body.engine)
    if found is None:
        return JSONResponse({"detail": "that engine is not in the game"}, 422)
    game, version, judge = found
    try:
        drawn = lie.read(body.lie, game.pens)
    except ValueError as error:
        return JSONResponse({"detail": str(error)}, 422)
    if np.isnan(drawn).all():
        return JSONResponse({"detail": "nothing was drawn"}, 422)
    belief, suspicion = judge([game], [drawn])
    fooled = bool(lie.fooled(belief, suspicion)[0])
    reply = {"fooled": fooled, "said": round(float(belief[0]), 2), "saved": False}
    # The switch: with no store connected, the game works the same and says nothing was saved.
    if not (os.environ.get("BLOB_STORE_ID") or os.environ.get("BLOB_READ_WRITE_TOKEN")) or kept >= MAX_LIES:
        return reply
    record = {**body.model_dump(), "version": version, "fooled": fooled, "said": reply["said"]}
    digest = hashlib.sha256(json.dumps(record, sort_keys=True).encode()).hexdigest()[:20]
    try:
        store(f"lies/{'worked' if fooled else 'failed'}/{digest}.json", record)
    except Exception as error:  # noqa: BLE001  a full or sleeping store must never spoil a finished round
        print(json.dumps({"lie": "not saved", "error": type(error).__name__}))
        return reply
    kept += 1
    return reply | {"saved": True}

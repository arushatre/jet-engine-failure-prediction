"""Measure the deployed API: `python scripts/latency.py https://host > results/latency.json`.

Round trips are timed from this machine, so they include its network. Cold starts can only be
seen when the platform has let every instance sleep, so each run records at most one.
"""
import json
import statistics
import sys
import time
import urllib.request
from datetime import UTC, datetime

CALLS = 60


def call(url, body=None):
    request = urllib.request.Request(url, body, {"content-type": "application/json"})
    start = time.perf_counter()
    with urllib.request.urlopen(request, timeout=30) as response:
        reply = json.load(response)
    return (time.perf_counter() - start) * 1000, reply


def summary(values):
    cuts = statistics.quantiles(values, n=20, method="inclusive")
    return {"p50_ms": round(statistics.median(values)), "p95_ms": round(cuts[-1])}


def main(host):
    first_ms, health = call(f"{host}/api/health")
    sensors = call(f"{host}/api/model-info")[1]["sensors"]
    cycles = list(range(1, 31))
    body = json.dumps({"cycles": cycles, "sensors": {s: [500 + c for c in cycles]
                                                    for s in sensors}}).encode()
    timings = [call(f"{host}/api/predict", body) for _ in range(CALLS)]
    print(json.dumps({
        "measured_at": datetime.now(UTC).isoformat(timespec="seconds"), "calls": CALLS,
        "first_call_ms": round(first_ms), "first_call_was_cold": health["instance_age_s"] < 5,
        "round_trip": summary([ms for ms, _ in timings]),
        "model_only": summary([reply["latency_ms"] for _, reply in timings])}, indent=2))


if __name__ == "__main__":
    main(sys.argv[1].rstrip("/"))

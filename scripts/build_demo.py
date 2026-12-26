"""Write the data behind the sabotage demo: `python scripts/build_demo.py`.

The sabotage maths lives only in site/sabotage.js, so this asks node for every request body.
The default examples, also in that file, were picked like this:
  freeze   of 14 sensors and every start from flight 31, the freeze that moves engine 40's
           unprotected answer most (31.07 to 41.27; flight 111 ties)
  noise, shift, unplug   the same engine and sensor, so they compare with the freeze; the shift
           goes down, the direction that moves that answer
  swap     the first FD002 test engine no longer than engine 40's 133 flights, so its recording stays small
  drift    of the demo engines, 14 sensors, several starts and whole sizes, the drift the detector
           never notices that makes Failcast's answer most worse (engine 12, sensor 9)
"""
import io
import json
import shutil
import subprocess
import sys
import zipfile
from functools import cache
from pathlib import Path

import pandas as pd
from fastapi.testclient import TestClient

ROOT = Path(__file__).parents[1]
sys.path.insert(0, str(ROOT))

from api.index import SENSORS, app
from rul import data

OUT = ROOT / "site" / "demo"
MODULE = ROOT / "site" / "sabotage.js"
ARCHIVE = data.RAW / "CMAPSSData.zip"
UNITS = [40, 77, 12]  # 12 is the healthy one: 217 flights recorded, 124 left
SWAP, LONGEST = "FD002", 133  # six operating conditions; the model only ever saw one


def node(script, value=None):
    """Run `script` with site/sabotage.js as `m` and `value` as `input`; return what it prints."""
    code = ("const fs = await import('node:fs');"
            f"const m = await import('data:text/javascript,' + encodeURIComponent("
            f"fs.readFileSync({json.dumps(str(MODULE))}, 'utf8')));"
            "const input = JSON.parse(fs.readFileSync(0, 'utf8'));"
            f"process.stdout.write(JSON.stringify({script}));")
    done = subprocess.run([shutil.which("node") or "node", "--input-type=module", "-e", code],
                          input=json.dumps(value), capture_output=True, text=True, check=True)
    return json.loads(done.stdout)


@cache
def defaults():
    return node("m.DEFAULTS")


def spread():
    """What SPREAD in site/sabotage.js must hold: the within-engine SD of flights 1 to 30."""
    early = data.load_train().query("cycle <= 30")
    within = early[SENSORS] - early.groupby("unit")[SENSORS].transform("mean")
    return {s: float(f"{within[s].std():.4g}") for s in SENSORS}


def row(table, truth, unit, **extra):
    e = table[table["unit"] == unit]
    return {"unit": unit, **extra, "true_left": int(truth), "cycles": e["cycle"].tolist(),
            "sensors": {s: e[s].tolist() for s in SENSORS}}


def unfamiliar_engine():
    """Read from the NASA archive in memory; data.fetch() only unpacks FD001."""
    raw = ARCHIVE.read_bytes() if ARCHIVE.exists() else data._download()
    if data.hashlib.sha256(raw).hexdigest() != data.SHA256:
        raise ValueError("CMAPSSData.zip does not match the expected checksum")
    with zipfile.ZipFile(io.BytesIO(raw)) as zipped:
        def read(member, columns):
            return pd.read_csv(zipped.open(member), sep=r"\s+", header=None, names=columns)
        test = read(f"test_{SWAP}.txt", data.COLUMNS)
        truth = read(f"RUL_{SWAP}.txt", ["RUL"])["RUL"]
    lengths = test.groupby("unit").size()
    unit = int(lengths[lengths <= LONGEST].index[0])
    return row(test, truth[unit - 1], unit, set=SWAP)


def fd001_engines():
    test, truth = data.load_test()
    return [row(test, truth[unit], unit) for unit in UNITS]


def engines():
    """The three FD001 demo engines, then the unfamiliar one."""
    return [*fd001_engines(), unfamiliar_engine()]


def requests(files, scenarios):
    """The bodies demo.js sends, one per scenario; `files` is demo/engines.json."""
    return node("input.scenarios.map(s => m.body(input.files, s))",
                {"files": files, "scenarios": scenarios})


def reply(body):
    response = TestClient(app).post("/api/predict", json=body)
    response.raise_for_status()
    answer = response.json()
    del answer["latency_ms"]  # changes every run, and a recording has no live latency to show
    return answer


def recordings(files):
    scenarios = list(defaults().values())
    return {s["sabotage"]: {"scenario": s, "reply": reply(body)}
            for s, body in zip(scenarios, requests(files, scenarios))}


def write(name, value):
    (OUT / name).write_text(json.dumps(value, separators=(",", ":")) + "\n")


if __name__ == "__main__":
    data.fetch()
    OUT.mkdir(parents=True, exist_ok=True)
    files = engines()
    write("engines.json", files)
    write("recordings.json", recordings(files))

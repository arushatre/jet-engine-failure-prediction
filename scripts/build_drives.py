"""Write site/drives.json from forecasts/ and results/. `--check` fails if the file is out of date."""
import csv
import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).parents[1]
OUT = ROOT / "site" / "drives.json"
REPO = "https://github.com/arushatre/jet-engine-failure-prediction"
RULE_NAME, SIGNAL = "warning rule", "30-day change in SMART 187"
BINS = 10_000  # the action view's resolution: 0.01%
CODES = {"failed": "f", "survived": "s", "left without a failure": "l"}


def read(path):
    return json.loads((ROOT / path).read_text())


def total(csv_path, column):
    with csv_path.open() as f:
        return sum(float(r[column]) for r in csv.DictReader(f))


def bins(csv_path, column):
    """[bin, drives] pairs. Bin b holds chances in ((b-1)/BINS, b/BINS], so "above b/BINS" is exact."""
    with csv_path.open() as f:
        # Published chances have 8 decimals, so this is exact integer arithmetic.
        counts = Counter(-(-round(float(r[column]) * 1e8) // (10**8 // BINS))
                         for r in csv.DictReader(f))
    return sorted(counts.items())


def whole(x):
    if x != int(x):
        raise ValueError(f"expected a whole count, got {x}")
    return int(x)


def marks(entries, failed_on):
    """[serial, f|s|l, failure date or None] in rank order."""
    return [[e["serial_number"], CODES[e["outcome"]], failed_on(e)] for e in entries]


def live():
    ledger = read("results/ledger.json")
    # The newest one: the ledger is in folder order. An entry that failed has no windows.
    entry = [e for e in ledger if e.get("kind") == "LIVE" and "windows" in e][-1]
    folder = ROOT / "forecasts" / entry["folder"]
    forecast = read(f"forecasts/{entry['folder']}/forecast.json")
    sums = [line.split() for line in (folder / "SHA256SUMS").read_text().splitlines()]
    windows = {}
    for days, w in forecast["windows"].items():
        windows[days] = {
            "opens": w["opens"], "closes": w["closes"], "status": entry["windows"][days]["status"],
            # Rounded once, from the chances: the file's one decimal would round 58.46 up to 59.
            "expected_failures": round(total(folder / "all_drives.csv", f"p{days}")),
            "expected_in_top_k": round(sum(d["probability"] for d in w["top_k"])),
            "top": [[d["serial_number"], d["probability"],
                     [[s["signal"], s["value"]] for s in d["signals"]]] for d in w["top_k"]],
            "bins": bins(folder / "all_drives.csv", f"p{days}")}
    tag = f"forecast-{entry['folder']}"
    return {"statement": forecast["statement"], "published": forecast["published"],
            "data_cutoff": forecast["data_cutoff"], "drive_model": forecast["drive_model"],
            "drives": forecast["drives"], "sha256": {name: digest for digest, name in sums},
            "release": f"{REPO}/releases/tag/{tag}", "windows": windows}


def forecasts():
    """Every scored window of a forecast, live or backtest."""
    for entry in read("results/ledger.json"):
        if "windows" not in entry:
            continue
        forecast = read(f"forecasts/{entry['folder']}/forecast.json")
        for days, w in entry["windows"].items():
            if w["status"] != "SCORED":
                continue
            after = w["after_publishing"]["lists"]
            yield {"kind": entry["kind"], "days": int(days), "cutoff": entry["data_cutoff"],
                   "published": entry.get("published") or entry["simulated_publishing_date"], "closes": w["closes"],
                   "drives": w["drives"], "failures": w["failures"],
                   "expected_failures": forecast["windows"][days]["expected_failures"],
                   "lists": w["lists"], "after": after,
                   "marks": marks(w["outcomes"], lambda e: e["failed_on"])}


def locked():
    test = read("results/drives_test.json")
    for days in ("90", "182"):
        t = test[days]
        lists = {}
        for key, name in (("model", t["chosen"]), (RULE_NAME, RULE_NAME), (SIGNAL, SIGNAL)):
            m = t["models"][name]
            hits, left = whole(m["hits_at_k"]), whole(m["censored_at_k"])
            lists[key] = {"listed": t["k"], "hits": hits, "misses": t["k"] - hits - left,
                          "left_without_a_failure": left}
        yield {"kind": "LOCKED TEST", "days": int(days), "cutoff": t["forecast_date"],
               "published": None, "closes": t["window_closes"], "drives": t["drives"],
               "failures": t["failures"],
               "expected_failures": round(t["models"][t["chosen"]]["mean_probability"]
                                          * t["drives"], 1),
               "lists": lists, "after": None,
               "marks": marks(t["top_k"], lambda e: e.get("failed_on"))}


def build():
    scored = sorted([*forecasts(), *locked()], key=lambda s: (s["cutoff"], s["kind"], -s["days"]))
    data = {"live": live(), "scored": scored[::-1], "bins_per_one": BINS}
    return json.dumps(data, separators=(",", ":")) + "\n"


if __name__ == "__main__":
    if sys.argv[1:] == ["--check"]:
        if OUT.read_text() != build():
            raise SystemExit("site/drives.json is out of date: run scripts/build_drives.py")
    else:
        OUT.write_text(build())

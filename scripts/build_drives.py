"""Write site/drives.json, chances.json, forecasts.json, pairs.json and insights.json from
forecasts/ and results/.

`--check` fails if any of them is out of date. forecasts.json is the public feed.
"""
import csv
import hashlib
import json
import random
import sys
from datetime import date
from pathlib import Path

ROOT = Path(__file__).parents[1]
OUT = ROOT / "site" / "drives.json"
CHANCES = ROOT / "site" / "chances.json"
INSIGHTS = ROOT / "site" / "insights.json"
FEED = ROOT / "site" / "forecasts.json"
PAIRS = ROOT / "site" / "pairs.json"
SIDE_SEED = 0  # which side the failed drive is on in the guessing game
REPO = "https://github.com/arushatre/jet-engine-failure-prediction"
RAW = "https://raw.githubusercontent.com/arushatre/jet-engine-failure-prediction/refs/tags"
DISCLAIMER = ("Built from real drive data as a public experiment. Not for real maintenance, "
              "replacement, purchase or safety decisions.")
CREDIT = ("Drive data: Backblaze Drive Stats, "
          "https://www.backblaze.com/cloud-storage/resources/hard-drive-test-data. "
          "Backblaze has not reviewed or endorsed this project.")
RULE_NAME, SIGNAL = "warning rule", "30-day change in SMART 187"
CODES = {"failed": "f", "survived": "s", "left without a failure": "l"}


def read(path):
    return json.loads((ROOT / path).read_text())


def total(csv_path, column):
    with csv_path.open() as f:
        return sum(float(r[column]) for r in csv.DictReader(f))


def gaps(csv_path, column):
    """Every drive's chance in whole 1e-8 (as published, so exact), sorted, as steps."""
    with csv_path.open() as f:
        values = sorted(round(float(r[column]) * 1e8) for r in csv.DictReader(f))
    return [b - a for a, b in zip([0, *values], values)]


def whole(x):
    if x != int(x):
        raise ValueError(f"expected a whole count, got {x}")
    return int(x)


def marks(entries, failed_on):
    """[serial, f|s|l, failure date or None] in rank order."""
    return [[e["serial_number"], CODES[e["outcome"]], failed_on(e)] for e in entries]


def newest():
    """The newest live forecast: the ledger is in folder order. A failed entry has no windows."""
    ledger = read("results/ledger.json")
    return [e for e in ledger if e.get("kind") == "LIVE" and "windows" in e][-1]


def live():
    entry = newest()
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
                     [[s["signal"], s["value"]] for s in d["signals"]]] for d in w["top_k"]]}
    tag = f"forecast-{entry['folder']}"
    return {"statement": forecast["statement"], "published": forecast["published"],
            "data_cutoff": forecast["data_cutoff"], "drive_model": forecast["drive_model"],
            "drives": forecast["drives"], "sha256": {name: digest for digest, name in sums},
            "release": f"{REPO}/releases/tag/{tag}",
            "csv": f"{RAW}/{tag}/forecasts/{folder.name}/all_drives.csv", "windows": windows}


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
    data = {"live": live(), "scored": scored[::-1]}
    return json.dumps(data, separators=(",", ":")) + "\n"


def build_chances():
    folder = ROOT / "forecasts" / newest()["folder"]
    data = {days: gaps(folder / "all_drives.csv", f"p{days}") for days in newest()["windows"]}
    return json.dumps(data, separators=(",", ":")) + "\n"


def insight(rule, warn, miss):
    """One closed backtest window, cut down to what the page draws."""
    if len({(w["cutoff"], w["days"]) for w in (rule, warn, miss)}) != 1:
        raise ValueError("results/insights.json: the blocks list different windows")
    cutoff = date.fromisoformat(rule["cutoff"])
    day = lambda key: (date.fromisoformat(rule[key]) - cutoff).days
    counts = lambda c: [c["caught"], c["survived"], c["left"]]
    hits, never = warn["model"], miss["never_listed"]
    return {
        **{k: rule[k] for k in ("cutoff", "days", "published", "no_reading")},
        # [at_least, listed, rule [caught, survived, left], model [the same]]
        "rises": [[r["at_least"], r["listed"], counts(r["rule"]), counts(r["model"])]
                  for r in rule["rises"]],
        "warning": {"end": day("closes"), "publishing_day": day("published"),
                    "before": hits["failed_by_publishing"],
                    "median": hits["median_days_from_cutoff"],
                    "days": sorted(d for _, d, _ in hits["drives"])},
        "misses": {
            **{k: never[k] for k in ("failures", "median_rank", "warning_sign",
                                     "share_with_no_warning_sign",
                                     "share_of_all_drives_with_no_warning_sign",
                                     "sign_before_failing")},
            "ranks": [[r["from"], r["to"], r["failures"]] for r in never["ranks"]],
            "lowest": [[d["rank"], d["serial_number"], d["probability"]]
                       for d in never["ranked_lowest"][:5]],
            "survived": [[rank, serial, why]
                         for rank, serial, _, why in miss["listed_but_survived"]]}}


def build_insights():
    source = read("results/insights.json")
    blocks = [source[k]["windows"] for k in ("your_rule", "warning_time", "misses")]
    windows = [insight(*w) for w in zip(*blocks, strict=True)]
    # The rule against the model at the same list length: caught more, the same or fewer.
    pairs = [(r[2][0], r[3][0]) for w in windows for r in w["rises"]]
    counters = blocks[2][0]["never_listed"]["ranked_lowest"][0]["counters"]
    data = {"rise_days": int(SIGNAL.split("-")[0]),
            "tally": {"wins": sum(a > b for a, b in pairs), "ties": sum(a == b for a, b in pairs),
                      "losses": sum(a < b for a, b in pairs)},
            "counters": [c.split("_")[1] for c in counters if not c.endswith("_change_30")],
            "windows": windows}
    return json.dumps(data, separators=(",", ":")) + "\n"


def feed_entry(folder, scores):
    """One published forecast. Every value is copied from forecast.json or the ledger."""
    name = folder.relative_to(ROOT / "forecasts").as_posix()
    forecast = read(f"forecasts/{name}/forecast.json")
    scored = scores.get(name, {})
    windows = {}
    for days, w in forecast["windows"].items():
        result = scored.get("windows", {}).get(days, {})
        windows[days] = {"opens": w["opens"], "closes": w["closes"],
                         "status": result.get("status", scored.get("status", "PENDING"))}
        if windows[days]["status"] == "SCORED":
            after = result["after_publishing"]
            windows[days]["score"] = {
                "drives": result["drives"], "failures": result["failures"], "lists": result["lists"],
                "after_publishing": {k: after[k] for k in ("drives", "failures", "lists")}}
    keys = ("kind", "published", "simulated_publishing_date", "data_cutoff", "drive_model",
            "drives", "statement", "corrects")
    return {"folder": name} | {k: forecast[k] for k in keys if k in forecast} | {"windows": windows}


def links(folder):
    """Links to the files at the release tag, which only live forecasts have."""
    tag = f"forecast-{folder.name}"
    sums = dict(line.split()[::-1] for line in (folder / "SHA256SUMS").read_text().splitlines())
    sums["SHA256SUMS"] = hashlib.sha256((folder / "SHA256SUMS").read_bytes()).hexdigest()
    return {"release": f"{REPO}/releases/tag/{tag}", "files": {
        name: {"url": f"{RAW}/{tag}/forecasts/{folder.name}/{name}", "sha256": sums[name]}
        for name in ("forecast.json", "all_drives.csv", "SHA256SUMS")}}


def build_feed():
    scores = {e["folder"]: e for e in read("results/ledger.json")}
    live_list, backtests = [], []
    for path in sorted((ROOT / "forecasts").glob("**/forecast.json")):
        entry = feed_entry(path.parent, scores)
        if entry["kind"] == "LIVE":
            live_list.append(entry | links(path.parent))
        else:
            backtests.append(entry)
    data = {"schema": 1, "disclaimer": DISCLAIMER, "credit": CREDIT,
            "forecasts": live_list, "backtests": backtests}
    return json.dumps(data, indent=1) + "\n"


def build_pairs():
    """The guessing game: the newest 90-day window of the fixed random pairs, failed side shuffled."""
    block = read("results/insights.json")["pairs"]["windows"]
    window = max((w for w in block if w["days"] == 90), key=lambda w: w["cutoff"])
    [entry] = [e for e in read("results/ledger.json")
               if e.get("kind") == "BACKTEST" and e["data_cutoff"] == window["cutoff"]]
    scored = entry["windows"]["90"]
    at = {name: i for i, name in enumerate(window["shown"])}
    sides = [i % 2 for i in range(len(window["pairs"]))]  # half each, so one side is no clue
    random.Random(SIDE_SEED).shuffle(sides)

    def drive(row):
        serial, chance, values = row
        return {"serial": serial, "chance": chance, "hours": values[at["smart_9_raw"]],
                "counters": [[values[at[f"smart_{n}_raw"]], values[at[f"smart_{n}_raw_change_30"]]]
                             for n in (5, 187, 188, 197, 198)]}

    pairs = []
    for (failed, survivor), where in zip(window["pairs"], sides):
        drives = [drive(survivor)]
        drives.insert(where, drive(failed))
        pairs.append({"failed": where, "drives": drives})
    data = {"cutoff": window["cutoff"], "days": window["days"], "drives": scored["drives"],
            "failures": scored["failures"], "right": window["right"], "pairs": pairs}
    return json.dumps(data, separators=(",", ":")) + "\n"


if __name__ == "__main__":
    files = {OUT: build(), CHANCES: build_chances(), FEED: build_feed(), PAIRS: build_pairs(),
             INSIGHTS: build_insights()}
    for path, text in files.items():
        if sys.argv[1:] != ["--check"]:
            path.write_text(text)
        elif path.read_text() != text:
            raise SystemExit(f"site/{path.name} is out of date: run scripts/build_drives.py")

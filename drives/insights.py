"""Write results/insights.json from the saved backtest forecasts: `python -m drives.insights`.

Trains nothing. Every number describes the closed backtest windows, whose outcomes were known.
"""
import json
from datetime import date, timedelta

import pandas as pd
from sklearn.metrics import roc_auc_score

from drives.dataset import features, labels, outcomes, readings
from drives.extract import DATA
from drives.ledger import FORECASTS, ROOT, SCORES, list_result, verify
from drives.model import WARNINGS, K

OUT = ROOT / "results" / "insights.json"
LABEL = "Exploratory. Made after these outcomes were known. Nothing was tuned on it."
RISES = (1, 2, 5, 10, 20, 50, 100)
BASELINE = "30-day change in SMART 187"
CHANGES = [f"{c}_change_30" for c in WARNINGS]
RANKS = (100, 200, 500, 1000, 2000, 5000)  # a bin starts one rank after each of these
LOWEST = 10
PAIRS, SEED = 10, 0
SHOWN = ["smart_9_raw", *WARNINGS, *CHANGES]
NOTES = {
    "your_rule": "Rule: SMART 187 (reported uncorrectable errors) rose by at least at_least in the 30 days up to the "
                 "cutoff. A drive with no reading 30 days earlier is not listed and is counted in no_reading. "
                 "The model's list is its highest published chances, cut to the same length, with ties in file order. "
                 "left means the drive stopped reporting without a recorded failure.",
    "warning_time": "Only listed drives that failed inside the window. Days run from the data cutoff, and from the "
                    "simulated publishing date. Zero or less after publishing means it had already failed by then.",
    "misses": "No warning sign: SMART 5, 187, 188, 197 and 198 raw values are all zero at the cutoff and none "
              "changed in 30 days. Unknown: no sign seen, but a value is missing. sign_before_failing: of the missed "
              "failures with no warning sign at the cutoff, how many had a value above zero on a later day before the "
              "one they failed on.",
    "pairs": "One drive that failed in the window and one that did not, both drawn at random with a fixed seed and "
             "never picked by hand. right is how often each score puts the failed drive first over every such pair in "
             "the window, with ties counted as half. A missing SMART 187 rise ranks last. "
             "warning_count is how many of SMART 5, 187, 188, 197 and 198 are above zero.",
}


def result(serials, y):
    counts = list_result(serials, y)
    return {"caught": counts["hits"], "survived": counts["misses"],
            "left": counts["left_without_a_failure"]}


def your_rule(x, order, y, saved):
    rise = x["smart_187_raw_change_30"]
    rows = []
    for n in RISES:
        listed = rise.index[rise >= n]  # a missing rise is never listed
        rows.append({"at_least": n, "listed": len(listed), "rule": result(listed, y),
                     "model": result(order[:len(listed)], y)})
    return {"drives": len(y), "failures": int((y == 1).sum()), "left": int(y.isna().sum()),
            "no_reading": int(rise.isna().sum()), "rises": rows,
            "top_100": {"listed": K, "rule": result(saved[BASELINE], y),
                        "model": result(order[:K], y)}}


def warning_time(serials, y, failed, cutoff, published):
    """[serial, days after the cutoff, days after publishing] for each failure, in list order."""
    days = [[s, (failed[s] - cutoff).days, (failed[s] - published).days]
            for s in serials if y[s] == 1]
    already = sum(after <= 0 for *_, after in days)
    middle = pd.DataFrame(days).iloc[:, 1:].median()
    return {"failures": len(days), "median_days_from_cutoff": float(middle.iloc[0]),
            "median_days_from_publishing": float(middle.iloc[1]), "failed_by_publishing": already,
            "share_failed_by_publishing": round(already / len(days), 4), "drives": days}


def warning_sign(x):
    """seen, none or unknown for each drive. See NOTES["misses"]."""
    values = x[WARNINGS + CHANGES]
    sign = pd.Series("none", x.index).mask(values.isna().any(axis=1), "unknown")
    return sign.mask(((values != 0) & values.notna()).any(axis=1), "seen")


def sign_before_failing(serials, failed, cutoff):
    """How many of `serials` reported a warning counter above zero after the cutoff and before failing."""
    seen, days = set(), (failed[serials].max() - pd.Timestamp(cutoff)).days
    for n in range(1, days):
        day = cutoff + timedelta(n)
        waiting = [s for s in serials if s not in seen and failed[s] > pd.Timestamp(day)]
        if (DATA / f"{day}.parquet").exists():  # the ledger lists the days Backblaze left out
            now = readings(day)[WARNINGS].reindex(waiting)
            seen.update(now.index[(now > 0).any(axis=1)])
    return {"checked": len(serials), "later": len(seen)}


def misses(x, p, order, y, top, failed, cutoff):
    rank = pd.Series(range(1, len(order) + 1), order)
    missed = [s for s in order[K:] if y[s] == 1]
    sign = warning_sign(x)
    silent = [s for s in missed if sign[s] == "none"]
    ranks, signs = rank[missed], sign[missed].value_counts()
    ends = [*RANKS[1:], len(order)]
    return {
        # [rank, serial, chance, [[signal, value], ...]]
        "listed_but_survived": [[d["rank"], d["serial_number"], d["probability"],
                                 [[s["signal"], s["value"]] for s in d["signals"]]]
                                for d in top if y[d["serial_number"]] == 0],
        "never_listed": {
            "failures": len(missed), "median_rank": float(ranks.median()),
            "ranks": [{"from": a + 1, "to": b, "failures": int(ranks.between(a + 1, b).sum())}
                      for a, b in zip(RANKS, ends)],
            "warning_sign": {k: int(signs.get(k, 0)) for k in ("seen", "none", "unknown")},
            "share_with_no_warning_sign": round(int(signs.get("none", 0)) / len(missed), 4),
            "share_of_all_drives_with_no_warning_sign": round(float((sign == "none").mean()), 4),
            "share_of_all_failures_with_no_warning_sign": round(float((sign[y == 1] == "none").mean()), 4),
            "sign_before_failing": sign_before_failing(silent, failed, cutoff),
            "ranked_lowest": [{"rank": int(rank[s]), "serial_number": s, "probability": float(p[s]),
                               "counters": {c: None if pd.isna(v) else int(v)
                                            for c, v in x.loc[s, WARNINGS + CHANGES].items()}}
                              for s in missed[::-1][:LOWEST]]}}


def pairs(x, p, y):
    """Fixed random pairs for the guessing game: [failed drive, survivor], then the score over all pairs."""
    def show(s):
        return [s, float(p[s]), [None if pd.isna(v) else int(v) for v in x.loc[s, SHOWN]]]
    drawn = [y.index[y == label].to_series().sample(PAIRS, random_state=SEED) for label in (1, 0)]
    known = y.dropna().index
    rise = x.loc[known, "smart_187_raw_change_30"].fillna(-float("inf")).rank()
    return {"shown": SHOWN, "pairs": [[show(a), show(b)] for a, b in zip(*drawn)],
            "right": {"model": round(float(roc_auc_score(y[known], p[known])), 4),
                      "smart_187": round(float(roc_auc_score(y[known], rise)), 4),
                      "warning_count": round(float(roc_auc_score(
                          y[known], (x.loc[known, WARNINGS] > 0).sum(axis=1))), 4)}}


def build():
    blocks = {name: {"label": LABEL, "note": note, "windows": []} for name, note in NOTES.items()}
    for entry in json.loads(SCORES.read_text()):
        if entry["kind"] != "BACKTEST":
            continue
        folder = FORECASTS / entry["folder"]
        verify(folder)
        forecast = json.loads((folder / "forecast.json").read_text())
        table = pd.read_csv(folder / "all_drives.csv", index_col="serial_number")
        cutoff = date.fromisoformat(entry["data_cutoff"])
        published = entry["simulated_publishing_date"]
        x = features(cutoff)
        if not x.index.equals(table.index):
            raise ValueError(f"the daily data and {folder} hold different drives")
        for days, scored in entry["windows"].items():
            if scored["status"] != "SCORED":
                continue
            # Reads nothing after the closing day, as the ledger does.
            known = outcomes(date.fromisoformat(scored["closes"]),
                             missing=len(scored["missing_days"]))
            y, p = labels(x.index, cutoff, int(days), known), table[f"p{days}"]
            order = p.sort_values(ascending=False, kind="stable").index
            top = forecast["windows"][days]["top_k"]
            lists = {"model": [d["serial_number"] for d in top], **forecast["baselines"]}
            if list(order[:K]) != lists["model"] or any(
                    list_result(s, y) != scored["lists"][name] for name, s in lists.items()):
                raise ValueError(f"{folder}, {days} days: does not match the ledger")
            when = {"cutoff": str(cutoff), "published": published, "closes": scored["closes"],
                    "days": int(days)}
            times = {key: warning_time(lists[name], y, known[0]["failed"], pd.Timestamp(cutoff),
                                       pd.Timestamp(published))
                     for key, name in (("model", "model"), ("smart_187", BASELINE))}
            for name, part in (("your_rule", your_rule(x, order, y, lists)),
                               ("warning_time", times), ("misses", misses(x, p, order, y, top, known[0]["failed"], cutoff)),
                               ("pairs", pairs(x, p, y))):
                blocks[name]["windows"].append(when | part)
    return json.dumps(blocks, separators=(",", ":")) + "\n"


if __name__ == "__main__":
    OUT.write_text(build())

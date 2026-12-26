"""Make and score drive forecasts. Live forecasts and backtests use the same code.

`python -m drives.ledger make 2026-09-30 2026-12-26` writes forecasts/2026-09-30/ once.
`python -m drives.ledger backtest 2026-03-31` does the same under forecasts/backtest/.
`python -m drives.ledger score` scores every forecast against the data on disk.
"""
import hashlib
import json
import sys
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

from drives.dataset import (
    DATA,
    FEATURES,
    MODEL,
    features,
    labels,
    outcomes,
    rows,
    training_days,
)
from drives.model import FIRST_DATA, OUT, K, Rule, bootstrap, candidates, metrics

ROOT = Path(__file__).parents[1]
FORECASTS = ROOT / "forecasts"
SCORES = ROOT / "results" / "ledger.json"
WINDOWS = (90, 182)
RULE = ROOT / "docs" / "PREREGISTRATION.md"
MAX_MISSING = 3  # daily files a window may lack and still be scored
STATEMENTS = {"LIVE": "Published before the results were released.",
              "BACKTEST": "Made after the outcomes were known. The publishing date is simulated."}
PUBLISHED = {"LIVE": "published", "BACKTEST": "simulated_publishing_date"}
BACKTEST_DELAY = 87  # days from data cutoff to publishing, as for the first live forecast
NAMES = {1: "read error score (lower is worse)", 5: "reallocated sectors",
         7: "seek error score (lower is worse)", 9: "power-on hours", 10: "spin retries",
         12: "power cycles", 187: "reported uncorrectable errors", 188: "command timeouts",
         192: "power-off retracts", 193: "load cycles", 194: "temperature", 197: "pending sectors",
         198: "offline uncorrectable sectors", 199: "interface CRC errors",
         240: "head flying hours", 241: "total written", 242: "total read"}


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def kind_of(folder):
    return "BACKTEST" if folder.parent.name == "backtest" else "LIVE"


def describe(feature):
    number, _, change = feature.removeprefix("smart_").partition("_change_")
    name = NAMES[int(number.split("_")[0])]
    return f"{name}, change over {change} days" if change else name


def frozen_settings():
    """The model chosen for each window in section B, by name."""
    saved = json.loads(OUT.read_text())
    return {w: saved[str(w)]["validation"]["chosen"] for w in WINDOWS}


def train(cutoff, window, name, settings):
    """One model, fitted on every forecast date whose window has closed by `cutoff`."""
    days = training_days(cutoff - timedelta(window), FIRST_DATA)
    table = rows(days, window, outcomes(cutoff))
    table = table[table["label"].notna()]
    failed = table.index[table["label"] == 1]
    model = settings.fit(table[FEATURES], table["label"]).model
    return model, {"model": name, "training_dates": [str(days[0]), str(days[-1])],
                   "training_rows": len(table), "training_failure_rows": len(failed),
                   "training_failed_drives": failed.nunique()}


def signals(model, x, count=3):
    """The features that raised each drive's forecast most: model contributions, not causes."""
    parts = pd.DataFrame(model.booster_.predict(x, pred_contrib=True)[:, :-1], x.index, FEATURES)
    return {serial: [{"signal": describe(f), "value": None if pd.isna(x.at[serial, f])
                      else float(x.at[serial, f])}
                     for f, moved in row.nlargest(count).items() if moved > 0]
            for serial, row in parts.iterrows()}


def baseline_lists(x):
    """Two simple rankings, published beside the model. Both ignore the window."""
    change = x["smart_187_raw_change_30"].fillna(0).to_numpy()
    scores = {"warning rule": Rule().score(x), "30-day change in SMART 187": change}
    return {name: x.index[np.argsort(-s, kind="stable")[:K]].tolist() for name, s in scores.items()}


def make(cutoff, published, folder, chosen=None):
    """Write one forecast. Refuses to touch an existing one.

    `chosen` gives each window's (name, unfitted model). The default is the frozen choice.
    """
    chosen = chosen or {w: (name, candidates()[name]) for w, name in frozen_settings().items()}
    folder.mkdir(parents=True)
    x = features(cutoff)
    table, windows = pd.DataFrame(index=x.index), {}
    for window in WINDOWS:
        model, info = train(cutoff, window, *chosen[window])
        path = folder / f"model_{window}.txt"
        model.booster_.save_model(path)
        # Rounded before ranking, so the published numbers give the published order.
        p = pd.Series(model.predict_proba(x)[:, 1].round(8), x.index)
        table[f"p{window}"] = p.map("{:.8f}".format)
        top = p.sort_values(ascending=False, kind="stable").head(K)
        why = signals(model, x.loc[top.index])
        windows[str(window)] = info | {
            "opens": str(cutoff + timedelta(1)), "closes": str(cutoff + timedelta(window)),
            "model_sha256": sha256(path), "expected_failures": round(float(p.sum()), 1),
            "expected_in_top_k": round(float(top.sum()), 1),
            "top_k": [{"rank": rank, "serial_number": s, "probability": float(top[s]),
                       "signals": why[s]} for rank, s in enumerate(top.index, 1)]}
    table.to_csv(folder / "all_drives.csv")
    kind = kind_of(folder)
    forecast = {"kind": kind, "statement": STATEMENTS[kind], "drive_model": MODEL,
                "data_cutoff": str(cutoff), PUBLISHED[kind]: str(published),
                "scoring_rule": {"file": str(RULE.relative_to(ROOT)), "section": "C",
                                 "sha256": sha256(RULE)},
                "drives": len(x), "k": K, "all_drives_sha256": sha256(folder / "all_drives.csv"),
                "windows": windows, "baselines": baseline_lists(x)}
    path = folder / "forecast.json"
    path.write_text(json.dumps(forecast, indent=1) + "\n")
    write_sums(folder)


def write_sums(folder):
    lines = [f"{sha256(f)}  {f.name}\n" for f in sorted(folder.iterdir())]
    (folder / "SHA256SUMS").write_text("".join(lines))


def verify(folder):
    lines = (folder / "SHA256SUMS").read_text().splitlines()
    sums = {name: digest for digest, name in map(str.split, lines)}
    if not sums or {"SHA256SUMS", *sums} != {f.name for f in folder.iterdir()}:
        raise ValueError(f"SHA256SUMS does not list every file in {folder}")
    for name, digest in sums.items():
        if sha256(folder / name) != digest:
            raise ValueError(f"{folder / name} was changed after it was published")


def list_result(serials, label):
    y = label.reindex(serials)
    return {"listed": len(y), "hits": int((y == 1).sum()), "misses": int((y == 0).sum()),
            "left_without_a_failure": int(y.isna().sum())}


def score_window(forecast, table, window, known):
    """The rule in section C of docs/PREREGISTRATION.md."""
    cutoff = date.fromisoformat(forecast["data_cutoff"])
    published = pd.Timestamp(forecast[PUBLISHED[forecast["kind"]]])
    info = forecast["windows"][str(window)]
    lists = {"model": [d["serial_number"] for d in info["top_k"]], **forecast["baselines"]}
    y = labels(table.index, cutoff, window, known)
    p = table[f"p{window}"].to_numpy()
    seen = known[0].reindex(table.index)
    present = (seen["last_seen"] >= published) & ~(seen["failed"] <= published)
    later = y[present]
    outcome = y.map({1.0: "failed", 0.0: "survived"}).fillna("left without a failure")
    limits = bootstrap(y.to_numpy(), {"m": p}, {"m": p})["m"].quantile([0.025, 0.975])
    return {"status": "SCORED", **metrics(y.to_numpy(), p, p),
            "precision_at_k_95": limits["precision_at_k"].tolist(),
            "drives": len(y), "failures": int((y == 1).sum()), "censored": int(y.isna().sum()),
            "lists": {name: list_result(s, y) for name, s in lists.items()},
            "after_publishing": {
                "drives": len(later), "failures": int((later == 1).sum()),
                "lists": {name: list_result([d for d in s if present[d]], later)
                          for name, s in lists.items()}},
            "outcomes": [{"serial_number": s, "outcome": outcome[s],
                          "failed_on": str(seen.at[s, "failed"].date()) if y[s] == 1 else None}
                         for s in lists["model"]]}


def attempt(work, *args):
    """One forecast that cannot be scored must not hide the others."""
    try:
        return work(*args)
    except Exception as error:  # noqa: BLE001
        return {"status": "ERROR", "error": f"{type(error).__name__}: {error}"}


def score_closed(forecast, table, window, closes):
    """Reads nothing after the closing day, so the result never depends on when this is run."""
    cutoff = date.fromisoformat(forecast["data_cutoff"])
    days = [cutoff + timedelta(d) for d in range(1, window + 1)]
    missing = [str(d) for d in days if not (DATA / f"{d}.parquet").exists()]
    if len(missing) > MAX_MISSING:
        raise ValueError(f"{len(missing)} daily files are missing from the window")
    known = outcomes(closes, missing=len(missing))
    return score_window(forecast, table, window, known) | {"missing_days": missing}


def score(folder):
    verify(folder)
    forecast = json.loads((folder / "forecast.json").read_text())
    kind = forecast["kind"]
    if kind != kind_of(folder):
        raise ValueError(f"a {kind} forecast is in the wrong folder: {folder}")
    table = pd.read_csv(folder / "all_drives.csv", index_col="serial_number")
    # Data arrives in whole quarters, so a closing day absent from one we have is missing, not late.
    newest = pd.Period(max(p.stem for p in DATA.glob("*.parquet")), "Q")
    result = {}
    for window, info in forecast["windows"].items():
        closes = date.fromisoformat(info["closes"])
        result[window] = {"closes": str(closes)} | (
            {"status": "PENDING"} if pd.Period(closes, "Q") > newest
            else attempt(score_closed, forecast, table, int(window), closes))
    same = ("kind", "statement", "data_cutoff", PUBLISHED[kind])
    return {key: forecast[key] for key in same} | {"windows": result}


def score_all():
    folders = sorted(p.parent for p in FORECASTS.glob("**/forecast.json"))
    results = [{"folder": str(f.relative_to(FORECASTS))} | attempt(score, f) for f in folders]
    SCORES.write_text(json.dumps(results, indent=1) + "\n")
    errors = [f"{r['folder']}: {part['error']}" for r in results
              for part in (r, *r.get("windows", {}).values()) if part.get("status") == "ERROR"]
    if errors:
        raise SystemExit("\n".join(errors))


if __name__ == "__main__":
    command, *days = sys.argv[1:]
    days = [date.fromisoformat(d) for d in days]
    if command == "make":
        make(*days, FORECASTS / str(days[0]))
    elif command == "backtest":
        make(days[0], days[0] + timedelta(BACKTEST_DELAY), FORECASTS / "backtest" / str(days[0]))
    elif command == "score":
        score_all()
    else:
        raise SystemExit(__doc__)

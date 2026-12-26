"""Evaluate the trust layer as docs/PREREGISTRATION.md section A sets out.

`python trust_eval.py` learns on 50 engines, sets the limits on 20 and writes both to
results/trust.json. `--open` scores the 30 held-back engines, FD002 and FD003 with those limits.
"""
import argparse
import io
import itertools
import json
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

from rul.data import COLUMNS, add_rul, archive, fetch, load_train
from rul.features import build_features, informative_sensors
from rul.metrics import RANGE_COVERAGE, RUL_CAP, range_margin, rmse, widen
from rul.models import FINAL, SEED, engine_folds, make_model, out_of_fold, random_cuts
from rul.trust import (
    CAUTION,
    CHECKS,
    DONT_TRUST,
    SHORT_HISTORY,
    TRUST,
    Detector,
    SensorLimits,
)

REPORT = Path(__file__).parent / "results" / "trust.json"
WITHIN = 20  # cycles to notice a fault
BUDGET = 0.005  # clean cycles that may be anything but TRUST
KEEP_CHECK = 0.01  # detection a check must add to stay
CONTEXT = 30  # clean cycles before the fault; no check looks further back
SWEEP = ["frozen", "noisy", "jump", "drift"]  # limits that are searched
GAP = 0.5  # the missing check scores 0 or 1
MODELS = {"point": "lightgbm", "low": "lightgbm_low", "high": "lightgbm_high"}

TUNING = {
    "frozen": {"kind": "frozen"},
    "noise 3 SD": {"kind": "noise", "size": 3},
    "offset +4 SD": {"kind": "offset", "size": 4},
    "offset -4 SD": {"kind": "offset", "size": -4},
    "drift +6 SD over 40": {"kind": "drift", "size": 6, "over": 40},
    "drift -6 SD over 40": {"kind": "drift", "size": -6, "over": 40},
    "missing": {"kind": "missing"},
}
HEADLINE = {
    "noise 2 SD": {"kind": "noise", "size": 2},
    "noise 5 SD": {"kind": "noise", "size": 5},
    **{f"offset {d:+d} SD": {"kind": "offset", "size": d} for d in (3, -3, 6, -6)},
    **{f"drift {d:+d} SD over {n}": {"kind": "drift", "size": d, "over": n}
       for n in (25, 60) for d in (5, -5)},
    "one reading in three missing": {"kind": "one in three"},
    "wrong scale": {"kind": "scale"},
    "copies wear": {"kind": "wear"},
}
SEVERAL = {f"{n} sensors offset 4 SD": {"kind": "offset", "size": 4, "sensors": n} for n in (2, 4)}


def split(units):
    """50 engines to learn from, 20 to set limits, 30 to evaluate."""
    order = np.random.default_rng(SEED).permutation(np.sort(np.unique(units)))
    return order[:50], order[50:70], order[70:100]


def engines(df, units):
    return df[df["unit"].isin(units)].reset_index(drop=True)


def inject(clean, fault, sensors, scale, healthy):
    """One copy of each engine per sensor, cut to the last cycles, with that sensor going wrong.

    Each engine and sensor has its own seed, so its start cycle is the same for every fault.
    """
    copies, runs = [], []
    for unit, engine in clean.groupby("unit"):
        for i, sensor in enumerate(sensors):
            rng = np.random.default_rng([SEED, unit, i])
            before_failure = int(rng.integers(20, 41))
            run = engine[engine["RUL"] < before_failure + CONTEXT].reset_index(drop=True)
            others = rng.permutation([s for s in sensors if s != sensor])
            wrong = [sensor, *others[:fault.get("sensors", 1) - 1]]
            values = run[wrong].astype(float)
            since = np.arange(len(run)) - CONTEXT + 1  # 1 on the first bad cycle
            bad = since >= 1
            unit_scale = scale[wrong].to_numpy()
            size = fault.get("size", 0) * unit_scale
            if len(wrong) > 1:  # a shared direction could pass for wear
                size = size * rng.choice([-1, 1], len(wrong))
            match fault["kind"]:
                case "frozen":
                    faulty = values * 0 + values.iloc[CONTEXT - 1]
                case "noise":
                    faulty = values + rng.normal(size=values.shape) * size
                case "offset":
                    faulty = values + size
                case "drift":
                    faulty = values + np.outer(np.clip(since / fault["over"], 0, 1), size)
                case "missing":
                    faulty = values * np.nan
                case "one in three":
                    faulty = values.mask(np.tile((since % 3 == 1)[:, None], len(wrong)))
                case "scale":
                    faulty = values + (values - healthy[wrong])
                case "wear":
                    trend = values.rolling(CONTEXT, min_periods=1).mean()
                    faulty = values + trend - trend.iloc[CONTEXT - 1]
            run = run.astype(dict.fromkeys(wrong, float))
            run.loc[bad, wrong] = faulty[bad]
            copies.append(run.assign(unit=len(runs), since=since))
            runs.append({"engine": unit, "wrong": wrong})
    return pd.concat(copies, ignore_index=True), pd.DataFrame(runs)


def first_scores(detector, clean, scale, healthy):
    """Each check's worst score on every clean cycle and on every tuning fault's first cycles."""
    scores = pd.DataFrame(detector.first_scores(clean))
    settled = scores[(clean["cycle"] >= SHORT_HISTORY).to_numpy()]
    faulty = []
    for name, fault in TUNING.items():
        df, _ = inject(clean, fault, detector.sensors, scale, healthy)
        window = df["since"].between(1, WITHIN).to_numpy()
        worst = pd.DataFrame(detector.first_scores(df))[window].groupby(df["unit"][window]).max()
        faulty.append(worst.assign(fault=name))
    return settled, pd.concat(faulty, ignore_index=True)


def choose_limits(clean, faulty, checks):
    """The highest detection within the budget; ties go to fewer false alarms.

    No unfamiliar engine may be used for tuning, so that limit is the tightest one that raises no
    alarm on a clean tuning engine.
    """
    swept = [c for c in SWEEP if c in checks]
    fixed = {"missing": GAP, "unfamiliar": float(clean["unfamiliar"].max())}
    fixed = {c: limit for c, limit in fixed.items() if c in checks}
    allowed = int(BUDGET * len(clean))
    steps = sorted({0, *np.geomspace(1, allowed, 7).astype(int)}) if allowed else [0]
    grid = {c: np.sort(clean[c].to_numpy())[::-1][steps] for c in swept}
    base_clean = np.any([clean[c] > t for c, t in fixed.items()], axis=0)
    base_faulty = np.any([faulty[c] > t for c, t in fixed.items()], axis=0)
    alarms = {c: [clean[c].to_numpy() > t for t in grid[c]] for c in swept}
    hits = {c: [faulty[c].to_numpy() > t for t in grid[c]] for c in swept}
    best = None
    for picks in itertools.product(range(len(steps)), repeat=len(swept)):
        alarm = np.logical_or.reduce([base_clean, *(alarms[c][k] for c, k in zip(swept, picks))])
        if alarm.sum() > allowed:
            continue
        # Every fault has the same number of runs, so the plain mean weights them equally.
        hit = np.logical_or.reduce([base_faulty, *(hits[c][k] for c, k in zip(swept, picks))])
        key = hit.mean(), -alarm.mean()
        if best is None or key > best[0]:
            best = key, {c: float(grid[c][k]) for c, k in zip(swept, picks)}, hit
    if best is None:
        raise ValueError("no limits meet the false alarm budget")
    (detection, alarm_share), limits, hit = best
    return {"limits": fixed | limits, "detection": float(detection),
            "false_alarm_share": float(-alarm_share),
            "by_fault": pd.Series(hit).groupby(faulty["fault"], sort=False).mean().to_dict()}


def ablate(clean, faulty):
    """Drop the least useful check, set the limits again, and repeat until all of them matter."""
    checks, rounds = [*CHECKS, "unfamiliar"], []
    while True:
        chosen = choose_limits(clean, faulty, checks)
        without = {c: choose_limits(clean, faulty, [k for k in checks if k != c])["detection"]
                   for c in checks if c != "unfamiliar"}
        cost = {c: chosen["detection"] - d for c, d in without.items()}
        weakest = min(cost, key=cost.get)
        removed = weakest if cost[weakest] < KEEP_CHECK else None
        rounds.append({"detection": chosen["detection"], "cost_of_leaving_out": cost,
                       "removed": removed})
        if removed is None:
            return chosen, rounds
        checks.remove(removed)


def tune_baseline(baseline, clean):
    """The tightest margin within the same budget."""
    worst = baseline.excess(clean).max(axis=1)[(clean["cycle"] >= SHORT_HISTORY).to_numpy()]
    baseline.margin = float(np.sort(worst)[::-1][int(BUDGET * len(worst))])
    return baseline


def fit_models(train):
    """The published settings on these engines only, with the range margin learned inside them."""
    folds, cuts = engine_folds(train), random_cuts(train)
    low, high = (out_of_fold(MODELS[part], train, folds, FINAL)[cuts] for part in ("low", "high"))
    sensors, capped = informative_sensors(train), train["RUL"].clip(upper=RUL_CAP)
    features = build_features(train, sensors, FINAL)
    models = {part: make_model(name, FINAL).fit(features, capped) for part, name in MODELS.items()}
    return models, range_margin(train["RUL"][cuts], low, high)


def predict(models, features):
    parts, margin = models
    raw = {part: pd.Series(model.predict(features), index=features.index).clip(0, RUL_CAP)
           for part, model in parts.items()}
    low, high = widen(raw["low"], raw["high"], margin)
    return pd.DataFrame({"point": raw["point"], "low": np.minimum(low, raw["point"]),
                         "high": np.maximum(high, raw["point"])})


def answers(detector, models, df, rows):
    """State and predictions, with and without the trust layer, for the chosen rows."""
    verdict = detector.check(df)
    plain = df.assign(**df.groupby("unit")[detector.sensors].ffill())
    alone = predict(models, build_features(plain, detector.sensors, FINAL)[rows])
    repaired = predict(models, detector.repaired_features(df, verdict, FINAL)[rows])
    table = pd.DataFrame({
        "unit": df["unit"][rows], "state": verdict.state[rows],
        "true": df["RUL"][rows].clip(upper=RUL_CAP), "alone": alone["point"],
        "given": repaired["point"].where(verdict.state[rows] != DONT_TRUST),
        "low": np.minimum(alone["low"], repaired["low"]),
        "high": np.maximum(alone["high"], repaired["high"])})
    return verdict, table


def interval(per_engine, statistic):
    """95% bootstrap interval that resamples whole engines; one row per engine."""
    values = np.asarray(per_engine, float)
    draws = np.random.default_rng(SEED).integers(0, len(values), (4000, len(values)))
    samples = statistic(values[draws])
    if np.isnan(samples).all():
        return None
    return [float(q) for q in np.nanquantile(samples, [0.025, 0.975])]


def share(sums):
    """Pooled ratio of the first column to the second, for each resample."""
    top, bottom = sums[..., 0].sum(axis=-1), sums[..., 1].sum(axis=-1)
    return np.divide(top, bottom, out=np.full(top.shape, np.nan), where=bottom > 0)


def error_report(table, column, engine):
    """RMSE with an interval over engines."""
    if table.empty:
        return None
    squared = (table[column] - table["true"]) ** 2
    sums = squared.groupby(engine).agg(["sum", "count"])
    return {"rmse": rmse(table["true"], table[column]),
            "interval_95": interval(sums, lambda s: np.sqrt(share(s)))}


def by_state(table, engine):
    """What each state's answers were worth. A refused cycle has no answer, only the avoided one."""
    report = {}
    for state in (TRUST, CAUTION, DONT_TRUST):
        rows = table[table["state"] == state]
        report[state] = {
            "cycles": len(rows), "share": len(rows) / len(table) if len(table) else None,
            "without_trust_layer": error_report(rows, "alone", engine[rows.index]),
            "with_trust_layer": None if state == DONT_TRUST
            else error_report(rows, "given", engine[rows.index])}
    caution = table[table["state"] == CAUTION]
    if len(caution):
        covered = caution["true"].between(caution["low"], caution["high"])
        sums = covered.groupby(engine[caution.index]).agg(["sum", "count"])
        report["caution_range"] = {"nominal": RANGE_COVERAGE, "coverage": float(covered.mean()),
                                   "interval_95": interval(sums, share),
                                   "mean_width": float((caution["high"] - caution["low"]).mean())}
    return report


def noticed(flagged, named, df, runs):
    """Per run: whether and when it was noticed, and whether the first sensor named was wrong."""
    alarms = df.index[(df["since"] >= 1).to_numpy() & flagged]
    first = alarms[~df["unit"][alarms].duplicated()]
    run = df["unit"][first].to_numpy()
    delay = pd.Series(df["since"][first].to_numpy() - 1.0, run).reindex(runs.index, fill_value=np.inf)
    right = pd.Series([named[i] in runs["wrong"][r] for i, r in zip(first, run)], run, dtype=bool)
    return pd.DataFrame({"engine": runs["engine"], "hit": delay < WITHIN, "delay": delay,
                         "right": right.reindex(runs.index, fill_value=False)})


def detection_report(result):
    hits, median = result[result["hit"]], result["delay"].median()
    sums = result.groupby("engine")["hit"].agg(["sum", "count"])
    named = hits.groupby("engine")["right"].agg(["sum", "count"])
    return {"detected": float(result["hit"].mean()), "interval_95": interval(sums, share),
            "median_delay": float(median) if np.isfinite(median) else None,
            "named_first": float(hits["right"].mean()) if len(hits) else None,
            "named_first_interval_95": interval(named, share) if len(hits) else None}


def false_alarms(flagged, clean):
    """Share of settled clean cycles and engines with an alarm, and by third of life."""
    settled = clean["cycle"] >= SHORT_HISTORY
    alarm = pd.Series(flagged, index=clean.index)[settled]
    unit, third = clean["unit"][settled], life_third(clean)[settled]
    per_engine = alarm.groupby(unit).agg(["sum", "count"])
    return {"cycles": float(alarm.mean()), "interval_95": interval(per_engine, share),
            "engines": float((per_engine["sum"] > 0).mean()),
            "by_third_of_life": alarm.groupby(third).mean().to_dict(),
            "by_cycles_left": alarm.groupby(cycles_left(clean["RUL"][settled])).mean().to_dict()}


def cycles_left(rul):
    return pd.cut(rul, [0, 20, 40, 80, np.inf], right=False,
                  labels=["under 20", "20 to 39", "40 to 79", "80 or more"]).astype(str)


def clean_coverage(table, rul):
    """How often the range holds the truth on clean cycles that got an answer, by cycles left."""
    answered = table[table["state"] != DONT_TRUST]
    covered = answered["true"].between(answered["low"], answered["high"])
    return {"nominal": RANGE_COVERAGE, "coverage": float(covered.mean()),
            "by_cycles_left": covered.groupby(cycles_left(rul[answered.index])).mean().to_dict()}


def life_third(df):
    fraction = df["cycle"] / (df["cycle"] + df["RUL"])
    return pd.cut(fraction, [0, 1 / 3, 2 / 3, 1], labels=["first", "middle", "last"]).astype(str)


def evaluate(detector, baseline, models, clean, faults, scale, healthy):
    """Clean lives, then every fault, for the detector and the baseline."""
    settled = (clean["cycle"] >= SHORT_HISTORY).to_numpy()
    verdict, table = answers(detector, models, clean, settled)
    report = {"engines": int(clean["unit"].nunique()),
              "false_alarms": {"detector": false_alarms(verdict.state != TRUST, clean),
                               "baseline": false_alarms(baseline.check(clean)[0], clean)},
              "clean_answers": by_state(table, table["unit"]),
              "clean_range": clean_coverage(table, clean["RUL"]), "faults": {}}
    results, after_fault = {}, []
    for name, fault in faults.items():
        df, runs = inject(clean, fault, detector.sensors, scale, healthy)
        after = (df["since"] >= 1).to_numpy()
        verdict, table = answers(detector, models, df, after)
        first = np.where(verdict.rank == 1, 1, 0).argmax(axis=1)
        named = np.where((verdict.rank == 1).any(axis=1), np.array(detector.sensors)[first], "")
        flagged, blamed = baseline.check(df)
        results[name] = {
            "detector": noticed(verdict.state != TRUST, named, df, runs),
            "baseline": noticed(flagged, np.array(baseline.sensors)[blamed], df, runs)}
        table["engine"] = runs["engine"].loc[table["unit"]].to_numpy()
        after_fault.append(table.assign(fault=name))
        report["faults"][name] = {
            **{who: detection_report(result) for who, result in results[name].items()},
            "answers": by_state(table, table["engine"])}
    tables = pd.concat(after_fault, ignore_index=True)
    report["after_any_fault"] = by_state(tables, tables["engine"])
    return report, results


def headline(results, names):
    """Detection averaged equally over fault settings, and the paired gain over the baseline."""
    rates = {who: pd.DataFrame({name: results[name][who].groupby("engine")["hit"].mean()
                                for name in names}).mean(axis=1) for who in ("detector", "baseline")}
    gain = rates["detector"] - rates["baseline"]

    def over_engines(samples):
        return samples.mean(axis=-1)

    return {who: {"detected": float(rate.mean()), "interval_95": interval(rate, over_engines)}
            for who, rate in (rates | {"gain": gain}).items()}


def load_unfamiliar(name):
    with zipfile.ZipFile(io.BytesIO(archive())) as zipped:
        text = io.BytesIO(zipped.read(f"train_{name}.txt"))
    return add_rul(pd.read_csv(text, sep=r"\s+", header=None, names=COLUMNS))


def unfamiliar_report(detector, models, df, settings_seen):
    """Refusals by third of life, the error on what was accepted, and a settings-only rule."""
    settled = (df["cycle"] >= SHORT_HISTORY).to_numpy()
    _, table = answers(detector, models, df, settled)
    unit, third = table["unit"], life_third(df)[settled]
    settings = df[["set1", "set2", "set3"]][settled]
    low, high = settings_seen
    outside = ((settings < low) | (settings > high)).any(axis=1)

    def refusals(refused):
        thirds = {t: {"refused": float(refused[third == t].mean()),
                      "interval_95": interval(refused[third == t].groupby(unit[third == t])
                                              .agg(["sum", "count"]), share)}
                  for t in ("first", "middle", "last")}
        accepted = table[~refused]
        return {"refused": float(refused.mean()), "by_third_of_life": thirds,
                "accepted_without_trust_layer": error_report(accepted, "alone", unit)}

    detector_rule = refusals(table["state"] == DONT_TRUST)
    accepted = table[table["state"] != DONT_TRUST]
    detector_rule["accepted"] = error_report(accepted, "given", unit)
    return {"engines": int(unit.nunique()), "detector": detector_rule,
            "by_state": by_state(table, unit), "settings_only": refusals(outside)}


def prepare(train):
    """Everything learned from the fit engines."""
    sensors = informative_sensors(train)
    healthy = train.loc[train["cycle"] <= SHORT_HISTORY, sensors].mean()
    return Detector.fit(train, sensors), SensorLimits(train, sensors), healthy


def tune(train, fit_units, tune_units):
    fit, clean = engines(train, fit_units), engines(train, tune_units)
    detector, baseline, healthy = prepare(fit)
    chosen, rounds = ablate(*first_scores(detector, clean, baseline.scale, healthy))
    detector = detector.with_limits(chosen["limits"])
    tune_baseline(baseline, clean)
    report, results = evaluate(detector, baseline, fit_models(fit), clean, TUNING,
                               baseline.scale, healthy)
    return {"limits": chosen["limits"], "baseline_margin": baseline.margin,
            "ablation": rounds,
            "detection_on_tuning_faults": headline(results, TUNING), **report}


def open_evaluation(train, units, frozen):
    fit_units, tune_units, evaluation_units = units
    fit, clean = engines(train, fit_units), engines(train, evaluation_units)
    detector, baseline, healthy = prepare(fit)
    detector = detector.with_limits(frozen["limits"])
    baseline.margin = frozen["baseline_margin"]
    models = fit_models(engines(train, [*fit_units, *tune_units]))
    report, results = evaluate(detector, baseline, models, clean, TUNING | HEADLINE | SEVERAL,
                               baseline.scale, healthy)
    top = headline(results, HEADLINE)
    alarms = report["false_alarms"]["detector"]["cycles"]
    settings = fit[["set1", "set2", "set3"]]
    return {"headline": top,
            "use_detector": bool(top["gain"]["interval_95"][0] > 0 and alarms <= 0.02),
            **report,
            "unfamiliar": {name: unfamiliar_report(detector, models, load_unfamiliar(name),
                                                   (settings.min(), settings.max()))
                           for name in ("FD002", "FD003")}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--open", action="store_true", help="score the held-back engines, once")
    args = parser.parse_args()
    saved = json.loads(REPORT.read_text()) if REPORT.exists() else {}
    if "evaluation" in saved:
        raise SystemExit(f"already opened: move {REPORT} aside to reproduce it from the start")
    fetch()
    train = load_train()
    units = split(train["unit"])
    if args.open:
        if "tune" not in saved:
            raise SystemExit("run without --open first, and commit the limits")
        saved["evaluation"] = open_evaluation(train, units, saved["tune"])
    else:
        saved["tune"] = tune(train, *units[:2])
    REPORT.write_text(json.dumps(saved, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()

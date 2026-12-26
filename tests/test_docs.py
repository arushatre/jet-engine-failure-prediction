"""The model cards must say what the results files say."""
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).parents[1]
ENGINE = (ROOT / "MODEL_CARD.md").read_text()
DRIVES = (ROOT / "docs" / "MODEL_CARD_DRIVES.md").read_text()


def load(name):
    return json.loads((ROOT / "results" / f"{name}.json").read_text())


def check(card, expected):
    flat = " ".join(card.split())  # so a phrase may wrap across lines
    missing = [text for text in expected if text not in flat]
    assert not missing, f"the card disagrees with the results files: {missing}"


def pc(x, places=1):
    return f"{100 * x:.{places}f}%"


def span(pair, form=pc):
    return f"{form(pair[0])} to {form(pair[1])}"


def test_engine_model_numbers():
    test, val = load("test"), load("validation")
    names = {"mean": "Mean baseline", "linear": "Linear regression",
             "random_forest": "Random forest", "lightgbm": "LightGBM (published)"}
    rows = [f"| {names[k]} | {m['rmse_capped']:.2f} | {m['rmse_raw']:.2f} | {m['nasa_score']:,.0f} |"
            for k, m in test["models"].items()]
    alert, early, cv = test["alerts"][0], test["early_warning"], val["models"]["lightgbm"]
    low, high = test["intervals_95"]["rmse_capped"]
    recall = test["intervals_95"]["recall"]
    check(ENGINE, rows + [
        (f"Capped RMSE is {test['models']['lightgbm']['rmse_capped']:.2f}, with a 95% interval of "
        f"{low:.1f} to {high:.1f}"),
        (f"scored {cv['rmse_capped_fold_mean']:.2f} (standard deviation "
        f"{cv['rmse_capped_fold_sd']:.2f}"),
        (f"{test['at_risk_engines']} engines had fewer than {alert['cutoff']} cycles left. It caught "
        f"{alert['caught']}, missed {alert['missed']} and raised {alert['false_alarms']} false"),
        (f"Precision {pc(alert['precision'], 0)}, recall {pc(alert['recall'], 0)} (95% interval "
        f"{pc(recall[0], 0)} to {pc(recall[1], 0)})"),
        f"caught {early['caught']}, missed {early['missed']}, with {early['false_alarms']} false",
        (f"held it for {pc(test['range']['coverage'], 0)} of test engines and is "
        f"{test['range']['mean_width']:.0f} cycles wide"),
        (f"from {pc(min(val['range']['coverage_by_fold']))} to "
        f"{pc(max(val['range']['coverage_by_fold']))} across folds"),
        f"{pc(val['recall_by_rul']['25-29'], 0)} for engines with 25 to 29 cycles left",
    ])


def test_engine_validation_numbers():
    test, val = load("test"), load("validation")
    models, alert, warning = val["models"], val["alerts"][0], val["early_warning"]
    names = {"mean": "Mean baseline", "linear": "Linear regression",
             "random_forest": "Random forest", "lightgbm": "LightGBM"}
    expected = [f"| {label} | {models[k]['rmse_capped_fold_mean']:.2f} | "
                f"{models[k]['rmse_capped_fold_sd']:.2f} |" for k, label in names.items()]
    for label, saved in (("Alert", alert), ("Early warning", warning)):
        by_rul = saved.get("recall_by_rul", val["recall_by_rul"])
        assert by_rul["0-4"] == by_rul["5-9"] == by_rul["10-14"]  # one column in the card
        cells = [by_rul[k] for k in ("10-14", "15-19", "20-24", "25-29")]
        cells.append(saved["recall_every_at_risk_cycle"])
        expected.append(f"| {label} | " + " | ".join(
            "100%" if x == 1 else pc(x) for x in cells) + " |")
    low, high = alert["recall_95_interval"]
    nasa = {f"{models[k]['random_cuts']['nasa_score'] / 1e6:.1f}" for k in ("linear", "lightgbm")}
    rmse = {k: m["rmse_capped"] for k, m in test["models"].items()}
    lower = {k: pc(1 - rmse["lightgbm"] / rmse[k], 0) for k in ("mean", "linear")}
    rounds = (ROOT / "results" / "experiments.txt").read_text()
    assert (rounds.count("-> KEEP"), rounds.count("-> reject")) == (5, 1)  # "Five were kept"
    check(ENGINE, expected + [
        f"{lower['mean']} lower than the mean baseline and {lower['linear']} lower than linear",
        (f"{val['chosen_cutoff']} catches {pc(alert['recall_every_at_risk_cycle'])} of at-risk "
         f"cycles in validation (95% interval {100 * low:.1f} to {pc(high)})"),
        (f"precision drops from {pc(alert['random_cuts']['precision'], 0)} to "
         f"{pc(warning['random_cuts']['precision'], 0)}"),
        f"conformal margin of {val['range']['margin']:.1f} cycles",
        f"about {models['lightgbm']['rmse_capped_fold_mean']:.0f} on new engines, not",
        (f"{test['at_risk_engines']} at risk. One engine moves recall by "
         f"{100 / test['at_risk_engines']:.0f} points"),
        f"Test recall ({pc(test['alerts'][0]['recall'], 0)})",
        f"(both {nasa.pop()} million over",
    ])
    assert not nasa, "the card says both NASA scores round to the same number"


def test_trust_layer_numbers():
    e = load("trust")["evaluation"]  # the "tune" block is not a result
    head, alarms, after = e["headline"], e["false_alarms"], e["after_any_fault"]
    found, limits, gain = (head[k] for k in ("detector", "baseline", "gain"))
    faults = {"offset +3 SD": "Sudden offset, +3 SD", "noise 2 SD": "Added noise, 2 SD",
              "drift +5 SD over 60": "Slow drift, +5 SD over 60 cycles",
              "drift -5 SD over 60": "Slow drift, -5 SD over 60 cycles",
              "copies wear": "Drift that copies normal wear", "wrong scale": "Wrong scale",
              "one reading in three missing": "One reading in three missing"}
    rows = [f"| {label} | {pc(f['detector']['detected'])} | {pc(f['baseline']['detected'])} | "
            f"{f['detector']['median_delay']:g} | {pc(f['detector']['named_first'], 0)} |"
            for f, label in ((e["faults"][k], label) for k, label in faults.items())]
    for state, label in (("TRUST", "TRUST (fault not noticed)"), ("CAUTION", "CAUTION"),
                         ("DONT_TRUST", "DON'T TRUST")):
        a = after[state]
        repaired = a["with_trust_layer"]
        rows.append(f"| {label} | {pc(a['share'])} | {a['without_trust_layer']['rmse']:.2f} | "
                    + (f"{repaired['rmse']:.2f} |" if repaired else "no number |"))
    four = e["faults"]["4 sensors offset 4 SD"]["answers"]["CAUTION"]
    unfamiliar = e["unfamiliar"]
    fd002, fd003 = unfamiliar["FD002"], unfamiliar["FD003"]
    check(ENGINE, rows + [
        f"({e['engines']} held-back engines)",
        f"{pc(found['detected'])} of unseen single-sensor faults",
        (f"(95% interval {span(found['interval_95'])}), against {pc(limits['detected'])} for fixed "
        f"per-sensor limits ({span(limits['interval_95'])})"),
        (f"gain is {100 * gain['detected']:.1f} points ("
        f"{span(gain['interval_95'], lambda x: f'{100 * x:.1f}')})"),
        (f"{pc(alarms['detector']['cycles'], 2)} of cycles (95% interval "
        f"{span(alarms['detector']['interval_95'], lambda x: pc(x, 2))}), and at least one on "
        f"{pc(alarms['detector']['engines'], 0)} of engines"),
        f"{pc(alarms['detector']['by_cycles_left']['under 20'])} of cycles with under 20 left",
        (f"flagged {pc(alarms['baseline']['cycles'], 2)} of cycles and "
        f"{pc(alarms['baseline']['engines'], 0)} of engines"),
        f"{four['with_trust_layer']['rmse']:.2f} against {four['without_trust_layer']['rmse']:.2f}",
        f"{pc(after['caution_range']['coverage'])} of the time after faults",
        "Conformal coverage is not guaranteed once data has shifted",
        f"{fd002['engines']} engines): {pc(fd002['detector']['refused'])} of cycles refused",
        f"operating settings refused {pc(fd002['settings_only']['refused'])}",
        f"{fd003['engines']} engines): {pc(fd003['detector']['refused'])} of cycles refused",
        f"accepted cycles was {fd003['detector']['accepted']['rmse']:.2f}",
    ])


def test_repair_and_post_hoc_numbers():
    e, post = load("trust")["evaluation"], load("trust_posthoc")
    assert post["reproduced_headline"] == e["headline"] and post["engines"] == e["engines"]
    found, limits, wear = *post["no_fault"].values(), post["copies_wear"]
    published = e["faults"]["copies wear"]["detector"]
    assert wear["named_first"] == published["named_first"]
    assert wear["noticed"] / wear["windows"] == published["detected"]
    worse = {}
    for name, fault in e["faults"].items():
        caution = fault["answers"]["CAUTION"]
        without, repaired = (caution[k]["rmse"] for k in ("without_trust_layer", "with_trust_layer"))
        if repaired > without:
            worse[name] = f"{without:.2f} | {repaired:.2f} |"
    labels = {"copies wear": "Drift that copies normal wear", "wrong scale": "Wrong scale",
              "one reading in three missing": "One reading in three missing",
              "noise 2 SD": "Added noise, 2 SD"}
    assert set(worse) == set(labels)
    check(ENGINE, [f"| {labels[name]} | {cells}" for name, cells in worse.items()] + [
        f"for {len(worse)} of the {len(e['faults'])} fault settings",
        (f"left TRUST in {pc(found['share'])} of the same {post['within_cycles']}-cycle windows "
         f"({found['flagged']} of {found['windows']}, 95% interval {span(found['interval_95'])}), "
         f"and the fixed limits in {pc(limits['share'])}"),
        f"part of the {pc(e['headline']['detector']['detected'])}",
        f"{wear['noticed']} of {wear['windows']} faults were noticed",
        (f"right one in {wear['named_right']} of those {wear['noticed']} "
         f"({pc(wear['named_first'], 0)}, 95% interval "
         f"{span(wear['named_first_interval_95'], lambda x: pc(x, 0))})"),
    ])


def section(title):
    return next(s for s in DRIVES.replace("\n## ", "\n### ").split("### ") if s.startswith(title))


def model_rows(v):
    """The table and the intervals of one validation or test."""
    names = {"fleet rate": "Fleet failure rate", "age": "Age alone", "warning rule": "Warning rule",
             "logistic regression": "Logistic regression",
             "30-day change in SMART 187": "30-day change in SMART 187 (post hoc)",
             v["chosen"]: "Chosen LightGBM"}
    chosen = v["models"][v["chosen"]]
    expected = [(f"hits {span(chosen['precision_at_k_95'], lambda x: f'{100 * x:.0f}')}, recall "
                f"{span(chosen['recall_at_k_95'])}, PR-AUC "
                f"{span(chosen['pr_auc_95'], lambda x: f'{x:.3f}')}")]
    for key, label in names.items():
        m = v["models"][key]
        hits = f"{m['hits_at_k']:.1f} (expected)" if key == "fleet rate" else f"{m['hits_at_k']:.0f}"
        expected.append(f"| {label} | {hits} | {pc(m['recall_at_k'])} | {m['pr_auc']:.3f} | "
                        f"{m['brier']:.4f} |")
    return expected


def test_drive_locked_test_numbers():
    test = load("drives_test")
    silent = "failures_of_drives_silent_on_the_date"
    chosen = [test[w]["models"][test[w]["chosen"]] for w in ("90", "182")]
    for metric, digits in (("pr_auc", 3), ("brier", 4)):
        moved = [f"from {m[metric]:.{digits}f} to {m[f'{metric}_censored_as_0']:.{digits}f}"
                 for m in chosen]
        check(DRIVES, [f"{moved[0]} at 90 days and {moved[1]} at 182 days"])
    signal = "30-day change in SMART 187"
    hits = {w: [f"{test[w]['models'][m]['hits_at_k']:.0f}" for m in (test[w]["chosen"], signal)]
            for w in ("90", "182")}
    for window in hits:
        v = test[window]
        lead = v["chosen_minus_baseline_95"]
        in_hits = span(lead[signal]["precision_at_k"], lambda x: f"{100 * x:+.0f}")
        in_auc = span(lead[signal]["pr_auc"], lambda x: f"{x:+.3f}")
        check(section(f"Locked test, {window} days"), [
            f"(from {v['forecast_date']})", f"{v['drives']:,} drives, {v['failures']} failures.",
            f"Lead over the change in SMART 187 alone: {in_hits} hits, PR-AUC {in_auc}.",
        ] + model_rows(v))
        assert lead[signal]["precision_at_k"][0] < 0 < lead[signal]["precision_at_k"][1]
        assert lead[signal]["pr_auc"][0] > 0 and lead["warning rule"]["precision_at_k"][0] > 0
        assert (lead["logistic regression"]["pr_auc"][0] > 0) == (window == "90")
    recall = [pc(test[w]["models"][test[w]["chosen"]]["recall_at_k"]) for w in hits]
    check(section("What the tests show"), [
        "No clear lead in the top 100 over SMART 187 alone",
        (f"{' hits against '.join(hits['90'])} at 90 days, and {' against '.join(hits['182'])} at "
         "182 days"),
        f"{recall[0]} of them at 90 days and {recall[1]} at 182 days"])
    check(section("Limitations"), [(f"{test['90'][silent]} for the 90-day test and "
                                   f"{test['182'][silent]} for the 182-day test")])


def test_drive_reliability_numbers():
    test, text = load("drives_test"), section("Reliability in the locked tests")
    tables = dict(zip(("90", "182"), text.split("\n90 days:\n")[1].split("\n182 days:\n")))
    expected = {}
    for window, table in tables.items():
        v = test[window]
        expected[window] = f"{v['drives'] * v['models'][v['chosen']]['mean_probability']:.0f}"
        assert sum(b["drives"] for b in v["reliability"]) == v["drives"] - v["censored"]
        assert sum(b["failures"] for b in v["reliability"]) == v["failures"]
        check(table, [
            f"| {100 * b['from']:g}% to {100 * b['to']:g}% | {b['drives']:,} | {b['failures']} | "
            f"{pc(b['mean_probability'], 2)} | {pc(b['observed'], 2)} | "
            f"{span(b['observed_95'], lambda x: pc(x, 2))} |" for b in v["reliability"]])
    top = test["90"]["reliability"][-1]
    middle = next(b for b in test["182"]["reliability"] if b["from"] == 0.1)
    check(text, [
        f"expected {expected['90']} failures at 90 days and {test['90']['failures']} were seen",
        f"expected {expected['182']} and {test['182']['failures']} were seen",
        f"({test['90']['censored']} at 90 days, {test['182']['censored']} at 182 days)",
        f"averaged {pc(top['mean_probability'], 2)} and {pc(top['observed'], 2)} failed",
        f"averaged {pc(middle['mean_probability'], 2)}, but {pc(middle['observed'], 2)} failed",
        f"the {test['182']['reliability'][0]['drives']} drives with no failures",
    ])


def test_drive_backtest_numbers():
    order = "model", "30-day change in SMART 187", "warning rule"
    expected, after = [], {"90": [], "182": []}
    for forecast in load("ledger"):
        for window, r in forecast["windows"].items():
            if forecast["kind"] != "BACKTEST" or r["closes"] > "2026-09-30":
                continue  # the card covers what had closed at the first live forecast
            late = r["after_publishing"]["lists"]
            cells = [r["lists"][n]["hits"] for n in order]
            cells += [f"{late[n]['hits']} / {late[n]['listed']}" for n in order]
            expected.append(f"| {forecast['data_cutoff']} | {window} days | "
                            + " | ".join(map(str, cells)) + " |")
            after[window].append((late["model"]["hits"], cells[0]))
    assert len(expected) == 5 and {hits for hits, _ in after["90"]} == {1}
    check(section("Backtests"), [*expected, "At 90 days it was 1 in each backtest",
                                 "At 182 days it was " + " and ".join(
                                     f"{hits} of {total}" for hits, total in after["182"])])
    live = json.loads((ROOT / "forecasts" / "2026-09-30" / "forecast.json").read_text())["windows"]
    check(section("Training and splits"), [
        (f"{live['90']['training_failure_rows']:,} failure rows come from "
         f"{live['90']['training_failed_drives']} drives (90 days) and "
         f"{live['182']['training_failure_rows']:,} come from "
         f"{live['182']['training_failed_drives']} (182 days)")])


def test_drive_data_and_validation_numbers():
    d = load("drive_choice")["models"]["ST12000NM0008"]
    check(DRIVES, [
        f"{d['drives']:,} drives, {d['drive_days']:,} drive days and {d['failures']} recorded",
        f"{d['failed_drives_with_a_warning_7_days_before']} had a warning",
        f"So did {d['never_failed_drives_with_a_warning']:,} drives",
    ])
    for window, saved in load("drives").items():
        v = saved["validation"]
        chosen = v["models"][v["chosen"]]
        expected = [
            f"(from {v['validation_date']})",
            (f"{v['drives']:,} drives, {v['failures']} failures. Trained on {v['training_rows']:,} "
            f"rows with {v['training_failures']:,} failures"),
        ]
        check(section(f"Validation, {window} days"), expected + model_rows(v))
        leaves = v["chosen"].split()[1]
        check(DRIVES, [
            f"{leaves} leaves for {window} days",
            f"{pc(chosen['recall_at_k'])} at {window} days",
            f"{v['failures_of_drives_silent_on_the_date']} for the {window}-day validation",
        ])
    other = load("drives")["182"]["validation"]["models"]
    check(DRIVES, [(f"({other['lightgbm 15 leaves']['hits_at_k']:.0f} against "
                   f"{other['lightgbm 7 leaves']['hits_at_k']:.0f})")])
    # The margins over SMART 187 are recorded in the plan's amendment, not in a results file.
    margins = "-1 to +14", "-1 to +17"
    check((ROOT / "docs" / "PREREGISTRATION.md").read_text(), margins)
    check(DRIVES, margins)


def test_readme_numbers():
    readme = (ROOT / "README.md").read_text()
    test, val, drives = load("test"), load("validation"), load("drives_test")
    e, speed = load("trust")["evaluation"], load("latency")
    live = json.loads((ROOT / "forecasts" / "2026-09-30" / "forecast.json").read_text())
    names = {"mean": "Mean baseline", "linear": "Linear regression",
             "random_forest": "Random forest (added later)", "lightgbm": "**LightGBM**"}
    expected = []
    for key, label in names.items():
        m = test["models"][key]
        cells = [f"{m['rmse_capped']:.2f}", f"{m['rmse_raw']:.2f}", f"{m['nasa_score']:,.0f}"]
        if key == "lightgbm":
            cells = [f"**{c}**" for c in cells]
        expected.append(f"| {label} | " + " | ".join(cells) + " |")

    alert, early = test["alerts"][0], test["early_warning"]
    low, high = test["intervals_95"]["rmse_capped"]
    expected += [
        f"{test['models']['lightgbm']['rmse_capped']:.2f} is {low:.1f} to {high:.1f}",
        f"scored {val['models']['lightgbm']['rmse_capped_fold_mean']:.2f}",
        f"about {val['models']['lightgbm']['rmse_capped_fold_mean']:.0f} on new engines",
        (f"(below {alert['cutoff']} cycles) caught {alert['caught']} of {test['at_risk_engines']} "
         f"at-risk engines, with {alert['false_alarms']} false alarm"),
        (f"caught {early['caught']} of {test['at_risk_engines']}, with {early['false_alarms']} false"),
    ]

    found, limits = e["headline"]["detector"], e["headline"]["baseline"]
    faults = {"offset +3 SD": "Sudden offset, +3 SD", "noise 2 SD": "Added noise, 2 SD",
              "drift +5 SD over 60": "Slow drift, +5 SD over 60 cycles",
              "copies wear": "Drift that copies normal wear"}
    no_fault = load("trust_posthoc")["no_fault"]["detector"]["share"]
    expected.append(f"left TRUST in {pc(no_fault)} of the same windows")
    expected.append(f"| All unseen single-sensor faults | {pc(found['detected'])} | "
                    f"{pc(limits['detected'])} |")
    expected += [f"| {label} | {pc(e['faults'][k]['detector']['detected'])} | "
                 f"{pc(e['faults'][k]['baseline']['detected'])} |" for k, label in faults.items()]
    fd002, fd003 = (e["unfamiliar"][n]["detector"]["refused"] for n in ("FD002", "FD003"))
    alarms, caution = e["false_alarms"]["detector"], e["after_any_fault"]["caution_range"]
    expected += [
        f"({pc(e['faults']['drift +5 SD over 60']['detector']['detected'], 0)})",
        f"noticed {pc(e['faults']['copies wear']['detector']['detected'], 0)} of the time",
        f"only {pc(fd003)} of cycles were refused", f"operating conditions: {pc(fd002)}",
        f"{pc(caution['coverage'])} of the time against a nominal {pc(caution['nominal'], 0)}",
        (f"{pc(alarms['cycles'], 2)} of clean cycles, but at least one on "
         f"{pc(alarms['engines'], 0)} of engines"),
    ]

    signal = "30-day change in SMART 187"
    windows = [drives["90"], drives["182"]]

    def row(label, name, form):
        cells = [form(w["models"][w["chosen"] if name is None else name]) for w in windows]
        return f"| {label} | " + " | ".join(cells) + " |"

    def hits(m):
        return f"{m['hits_at_k']:.0f}"

    def auc(m):
        return f"{m['pr_auc']:.3f}"

    expected += [
        "| Failures among all drives | "
        + " | ".join(f"{w['failures']} of {w['drives']:,}" for w in windows) + " |",
        row("**LightGBM, hits in top 100**", None, lambda m: f"**{hits(m)}**"),
        row("30-day change in SMART 187 alone", signal, hits),
        row("Logistic regression", "logistic regression", hits),
        row("Warning rule (count of error counters)", "warning rule", hits),
        row("Recall of LightGBM's top 100", None, lambda m: pc(m["recall_at_k"])),
        row("PR-AUC, LightGBM", None, auc),
        row("PR-AUC, SMART 187 change", signal, auc),
    ]
    for w in windows:
        lead_low, lead_high = w["chosen_minus_baseline_95"][signal]["precision_at_k"]
        assert lead_low < 0 < lead_high  # "both intervals include zero"

    closed = {"90": [], "182": []}
    for forecast in load("ledger"):
        for window, r in forecast["windows"].items():
            if forecast["kind"] == "BACKTEST" and r["closes"] <= "2026-09-30":
                late = r["after_publishing"]["lists"]["model"]
                closed[window].append((r["lists"]["model"]["hits"], late["hits"], late["listed"]))
    (a, b, c), (d, f) = closed["90"], closed["182"]
    expected += [
        (f"had {a[0]}, {b[0]} and {c[0]} hits, but only {a[1]}, {b[1]} and {c[1]} came after "
         "publishing"),
        f"had {d[0]} and {f[0]} hits. After publishing: {d[1]} of {d[2]} and {f[1]} of {f[2]}",
        (f"{speed['calls']} warm calls from one machine: median round trip "
         f"{speed['round_trip']['p50_ms']} ms, 95th percentile {speed['round_trip']['p95_ms']} ms"),
        f"took {speed['first_call_ms']} ms",
        (f"data up to {live['data_cutoff']}]"), f"published {live['published']}",
        f"ranks {live['drives']:,} active drives", f"lists the top {live['k']}",
    ]
    ledger = load("ledger")
    [scores] = [f["windows"] for f in ledger if f["folder"] == "2026-09-30"]
    expected += [f"| {w} days | {info['closes']} | {scores[w]['status']}"
                 for w, info in live["windows"].items()]
    check(readme, expected)
    unscored = not any(r["status"] == "SCORED" for f in ledger if f.get("kind") == "LIVE"
                       for r in f.get("windows", {}).values())
    for sentence in ("Nothing has been scored yet", "No live forecast has been scored"):
        assert (sentence in " ".join(readme.split())) == unscored, sentence


def test_the_readme_must_change_when_a_live_window_is_scored(monkeypatch):
    ledger = load("ledger")
    [window] = [f["windows"]["90"] for f in ledger if f["folder"] == "2026-09-30"]
    window["status"] = "PENDING" if window["status"] == "SCORED" else "SCORED"
    real = load
    monkeypatch.setattr(sys.modules[__name__], "load",
                        lambda name: ledger if name == "ledger" else real(name))
    with pytest.raises(AssertionError):
        test_readme_numbers()


def test_the_lead_over_logistic_regression_is_clear_at_90_days_only():
    tests = load("drives_test")
    low = {w: tests[w]["chosen_minus_baseline_95"]["logistic regression"]["pr_auc"][0] for w in ("90", "182")}
    assert low["90"] > 0 > low["182"]
    check((ROOT / "README.md").read_text(), ["Against logistic regression, even that lead is clear at 90 days only."])


def search_rows(runs):
    """The result table of the challenger plan, one line per run."""
    for r in runs:
        name = f"| {r['window']} days | {r['change']} |"
        if r["status"] != "finished":
            yield f"{name} | | | | {r['decision']} | {r['seconds']:.0f} |"
            continue
        gain = (f"{r['difference']:+.4f} ({span(r['difference_95'], '{:+.4f}'.format)})"
                if "difference" in r else "")
        folds = ", ".join(f"{f['pr_auc']:.3f}" for f in r["folds"])
        yield (f"{name} {folds} | {r['pr_auc']:.4f} | "
               f"{r['brier']:.6f} | {gain} | {r['decision']} | {r['seconds']:.0f} |")


def test_challenger_search_result():
    log, plan = load("challenger_search"), (ROOT / "docs" / "CHALLENGER_PLAN.md").read_text()
    result = plan.partition("## Result")[2]
    table = [line for line in result.splitlines() if line.startswith("| ") and "days |" in line]
    assert table == list(search_rows(log["runs"]))
    assert "not evidence that any model is better" in " ".join(result.split())

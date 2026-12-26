"""The model cards must say what the results files say."""
import json
from pathlib import Path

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


def test_trust_layer_numbers():
    e = load("trust")["evaluation"]  # the "tune" block is not a result
    head, alarms, after = e["headline"], e["false_alarms"], e["after_any_fault"]
    found, limits, gain = (head[k] for k in ("detector", "baseline", "gain"))
    faults = {"offset +3 SD": "Sudden offset, +3 SD", "noise 2 SD": "Added noise, 2 SD",
              "drift +5 SD over 60": "Slow drift, +5 SD over 60 cycles",
              "drift -5 SD over 60": "Slow drift, -5 SD over 60 cycles",
              "copies wear": "Drift that copies normal wear"}
    rows = [f"| {label} | {pc(e['faults'][k]['detector']['detected'])} | "
            f"{pc(e['faults'][k]['baseline']['detected'])} |" for k, label in faults.items()]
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

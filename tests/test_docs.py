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


def test_drive_data_and_validation_numbers():
    d = load("drive_choice")["models"]["ST12000NM0008"]
    check(DRIVES, [
        f"{d['drives']:,} drives, {d['drive_days']:,} drive days and {d['failures']} recorded",
        f"{d['failed_drives_with_a_warning_7_days_before']} had a warning",
        f"So did {d['never_failed_drives_with_a_warning']:,} drives",
        "Locked test results: added after the test is opened.",
    ])
    assert "\nLocked test results: added after the test is opened.\n" in DRIVES
    names = {"fleet rate": "Fleet failure rate", "age": "Age alone", "warning rule": "Warning rule",
             "logistic regression": "Logistic regression",
             "30-day change in SMART 187": "30-day change in SMART 187 (post hoc)"}
    sections = DRIVES.split("### ")
    for window, saved in load("drives").items():
        v = saved["validation"]
        section = next(s for s in sections if s.startswith(f"Validation, {window} days"))
        chosen = v["models"][v["chosen"]]
        expected = [
            f"(from {v['validation_date']})",
            (f"{v['drives']:,} drives, {v['failures']} failures. Trained on {v['training_rows']:,} "
            f"rows with {v['training_failures']:,} failures"),
            (f"hits {span(chosen['precision_at_k_95'], lambda x: f'{100 * x:.0f}')}, recall "
            f"{span(chosen['recall_at_k_95'])}, PR-AUC "
            f"{span(chosen['pr_auc_95'], lambda x: f'{x:.3f}')}"),
        ]
        for key, label in (names | {v["chosen"]: "Chosen LightGBM"}).items():
            m = v["models"][key]
            hits = (f"{m['hits_at_k']:.1f} (expected)" if key == "fleet rate"
                    else f"{m['hits_at_k']:.0f}")
            expected.append(f"| {label} | {hits} | {pc(m['recall_at_k'])} | {m['pr_auc']:.3f} | "
                            f"{m['brier']:.4f} |")
        check(section, expected)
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

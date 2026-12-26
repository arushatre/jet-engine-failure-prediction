"""Post hoc, added after the trust evaluation was published. Nothing is tuned here.

How often the evaluated detector leaves TRUST with no fault injected, on the same 30 engines and
20-cycle windows as results/trust.json. It first has to reproduce the published detection numbers.
"""
import json
from pathlib import Path

import numpy as np

from rul.data import fetch, load_train
from rul.trust import TRUST
from trust_eval import (
    HEADLINE,
    REPORT,
    WITHIN,
    detection_report,
    engines,
    headline,
    inject,
    noticed,
    prepare,
    split,
)

OUT = Path(__file__).parent / "results" / "trust_posthoc.json"
NO_FAULT = {"kind": "offset", "size": 0}  # adds zero, so the readings stay as they were


def main():
    saved = json.loads(REPORT.read_text())
    published = saved["evaluation"]
    fetch()
    train = load_train()
    fit_units, _, evaluation_units = split(train["unit"])
    clean = engines(train, evaluation_units)
    detector, baseline, healthy = prepare(engines(train, fit_units))
    detector = detector.with_limits(saved["tune"]["limits"])
    baseline.margin = saved["tune"]["baseline_margin"]

    def score(fault):  # the detection half of trust_eval.evaluate
        df, runs = inject(clean, fault, detector.sensors, baseline.scale, healthy)
        verdict = detector.check(df)
        first = verdict.rank == 1
        named = np.where(first.any(axis=1), np.array(detector.sensors)[first.argmax(axis=1)], "")
        flagged, blamed = baseline.check(df)
        return {"detector": noticed(verdict.state != TRUST, named, df, runs),
                "baseline": noticed(flagged, np.array(baseline.sensors)[blamed], df, runs)}

    results = {name: score(fault) for name, fault in HEADLINE.items()}
    again = headline(results, HEADLINE)
    if again != published["headline"]:
        raise SystemExit(f"does not reproduce the published headline: {again}")
    for name, result in results.items():
        for who, runs in result.items():
            if detection_report(runs) != published["faults"][name][who]:
                raise SystemExit(f"does not reproduce {name}, {who}")

    no_fault = {}
    for who, runs in score(NO_FAULT).items():
        report = detection_report(runs)
        no_fault[who] = {"flagged": int(runs["hit"].sum()), "windows": len(runs),
                         "share": report["detected"], "interval_95": report["interval_95"]}
    wear = results["copies wear"]["detector"]
    report = detection_report(wear)
    OUT.write_text(json.dumps({
        "note": "Post hoc: added after the evaluation was published. Nothing was tuned on it.",
        "engines": int(clean["unit"].nunique()), "within_cycles": WITHIN,
        "reproduced_headline": again, "no_fault": no_fault,
        "copies_wear": {"noticed": int(wear["hit"].sum()), "windows": len(wear),
                        "named_right": int((wear["hit"] & wear["right"]).sum()),
                        "named_first": report["named_first"],
                        "named_first_interval_95": report["named_first_interval_95"]},
    }, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()

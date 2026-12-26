"""Numbers typed into the hero and the engine sections must match the files they come from."""
import html
import json
import re
from pathlib import Path

from scripts import build_demo

ROOT = Path(__file__).parents[1]
PAGE = (ROOT / "site" / "index.html").read_text()


def read(path):
    return json.loads((ROOT / path).read_text())


def text(element_id, tag):
    return re.search(rf'<{tag}[^>]*id="{element_id}".*?</{tag}>', PAGE, re.DOTALL)[0]


def test_the_hero_counts_the_drives_in_the_published_forecast():
    drives = read("forecasts/2026-09-30/forecast.json")["drives"]
    assert f"a forecast of {drives:,} drives before the results were released" in PAGE
    scored = any(s["kind"] == "LIVE" for s in read("site/drives.json")["scored"])
    assert scored or "None of it is scored yet." in PAGE


def test_the_check_numbers_are_the_evaluation():
    ev = read("results/trust.json")["evaluation"]
    block = PAGE[PAGE.index('id="checks"'):PAGE.index('aria-labelledby="public"')]
    assert re.findall(r"<b>(.*?)</b>", block) == [
        f"{ev['headline']['detector']['detected']:.1%}",
        f"{ev['faults']['copies wear']['detector']['detected']:.1%}",
        f"{ev['false_alarms']['detector']['engines']:.0%}"]
    assert f"against {ev['headline']['baseline']['detected']:.1%} for fixed limits" in block
    assert f"to {ev['engines']} simulated engines" in block
    assert f"chance alarms: {read('results/trust_posthoc.json')['no_fault']['detector']['share']:.1%} with no fault" in block


def test_the_engine_model_numbers_are_the_results():
    test, val = read("results/test.json"), read("results/validation.json")
    seen = " ".join(html.unescape(re.sub(r"<[^>]*>", " ", PAGE)).split())  # words, not markup
    best, mean = (test["models"][k]["rmse_capped"] for k in ("lightgbm", "mean"))
    low, high = test["intervals_95"]["rmse_capped"]
    cv = val["models"]["lightgbm"]["rmse_capped_fold_mean"]
    expected = [
        f"{best:.1f} flights",
        f"{1 - best / mean:.0%} lower than always guessing",
        f"interval on the error is {low:.1f} to {high:.1f} flights. Expect about {cv:.0f} on",
    ]
    for saved, label in ((test["alerts"][0], "engines close to failure caught by the standard"),
                         (test["early_warning"], "caught by the early warning")):
        expected.append(f"{saved['caught']} of {test['at_risk_engines']} {label}")
        expected.append(f"with {saved['false_alarms']} false alarm")
    names = {"mean": "Always guess the average", "linear": "Linear regression",
             "random_forest": "Random forest", "lightgbm": "LightGBM (used here)"}
    expected += [f"{label} {test['models'][k]['rmse_capped']:.1f} "
                 f"{val['models'][k]['rmse_capped_fold_mean']:.1f}" for k, label in names.items()]
    missing = [part for part in expected if part not in seen]
    assert not missing, f"the page disagrees with the results files: {missing}"


def test_the_freeze_sentence_is_what_was_measured():
    measured = read("results/demo_typical.json")
    move = measured["40"]["moves_unchecked_answer"]
    share = {unit: m["failcast_against_unchecked"] for unit, m in measured.items()}
    sentence = text("d-typical", "p")
    for part in (f"about {move['median']:.0f} flights, the worst one {move['max']:.0f}.",
                 f"closer to the truth in {share['40']['closer']:.0%} of freezes on engine 40",
                 (f"further from it in {share['77']['further']:.0%} on engine 77 "
                  f"and {share['12']['further']:.0%} on engine 12.")):
        assert part in sentence
    # "Picked because it hurts most" on engine 40.
    default = build_demo.defaults()["freeze"]
    assert move["max_at"] == {"sensor": default["sensor"], "from": default["from"]}

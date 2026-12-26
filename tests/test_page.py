"""Numbers typed into the hero and the engine sections must match the files they come from."""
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

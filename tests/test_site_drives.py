"""The drive sections of the page must say what forecasts/ and results/ say."""
import csv
import json
import re
from itertools import accumulate

from scripts import build_drives
from scripts.build_drives import (
    CHANCES,
    INSIGHTS,
    OUT,
    ROOT,
    build,
    build_chances,
    build_insights,
)

DATA = json.loads(OUT.read_text())


def read(path):
    return json.loads((ROOT / path).read_text())


def test_committed_data_equals_a_fresh_build_and_stays_small():
    assert OUT.read_text() == build()
    assert OUT.stat().st_size < 150_000


def test_the_calculator_gets_every_published_chance_exactly():
    assert CHANCES.read_text() == build_chances()
    assert CHANCES.stat().st_size < 150_000
    with (ROOT / "forecasts" / "2026-09-30" / "all_drives.csv").open() as f:
        rows = list(csv.DictReader(f))
    for days, gaps in json.loads(CHANCES.read_text()).items():
        chances = list(accumulate(gaps))
        assert len(chances) == DATA["live"]["drives"] == len(rows)
        assert chances == sorted(round(float(r[f"p{days}"]) * 1e8) for r in rows)
    # The default costs (600 and 200): chances above a sixth but not above a third.
    ch = list(accumulate(json.loads(CHANCES.read_text())["182"]))
    assert sum(v * 600 <= 200 * 1e8 < 2 * v * 600 for v in ch) == 115


def test_scores_match_the_ledger_the_locked_test_and_their_own_marks():
    ledger = read("results/ledger.json")
    closed = sum(w["status"] == "SCORED" for e in ledger for w in e.get("windows", {}).values())
    kinds = [s["kind"] for s in DATA["scored"]]
    assert kinds.count("BACKTEST") + kinds.count("LIVE") == closed
    assert kinds.count("LOCKED TEST") == 2
    for s in DATA["scored"]:
        model, codes = s["lists"]["model"], [code for _, code, _ in s["marks"]]
        assert len(codes) == model["listed"] == 100
        assert (model["hits"], model["misses"], model["left_without_a_failure"]) == tuple(
            map(codes.count, "fsl"))
        assert all((failed is not None) == (code == "f") for _, code, failed in s["marks"])
        if s["published"]:
            later = sum(code == "f" and failed > s["published"] for _, code, failed in s["marks"])
            assert s["after"]["model"]["hits"] == later


def test_the_no_clear_lead_sentence_is_still_true():
    test = read("results/drives_test.json")
    for days in ("90", "182"):
        low, high = test[days]["chosen_minus_baseline_95"]["30-day change in SMART 187"][
            "precision_at_k"]
        assert low <= 0 <= high


def test_no_number_is_typed_into_the_drive_sections():
    page = (ROOT / "site" / "index.html").read_text()
    block = page[page.index('<section aria-labelledby="public">'):
                 page.index('<section aria-labelledby="fleet">')]
    text = re.sub(r"<style>.*?</style>|<[^>]*>", " ", block, flags=re.DOTALL)
    # Names and the two labelled cost assumptions (input attributes) are not results.
    assert re.findall(r"\d+", re.sub(r"SHA-256|SHA256SUMS|shasum -a 256|SMART 187|h3", "", text)) == []


def test_a_scored_live_window_reaches_the_scoreboard(monkeypatch):
    ledger = read("results/ledger.json")
    ledger[0]["windows"]["90"] = ledger[1]["windows"]["90"]
    ledger.append({"folder": "broken", "status": "ERROR"})
    real = build_drives.read
    monkeypatch.setattr(build_drives, "read",
                        lambda path: ledger if path == "results/ledger.json" else real(path))
    [live] = [s for s in json.loads(build())["scored"] if s["kind"] == "LIVE"]
    assert (live["days"], live["published"]) == (90, ledger[0]["published"])


def test_the_noscript_style_only_hides_the_loading_line():
    page = (ROOT / "site" / "index.html").read_text()
    assert re.findall(r"<noscript>(?:(?!</noscript>).)*?<style>(.*?)</style>", page,
                      re.DOTALL) == ["#p-load{display:none}"]


def test_the_insights_equal_a_fresh_build_and_stay_small():
    assert INSIGHTS.read_text() == build_insights()
    assert INSIGHTS.stat().st_size < 60_000


def test_the_rule_tally_is_recounted_from_the_results():
    rows = [r for w in read("results/insights.json")["your_rule"]["windows"] for r in w["rises"]]
    diff = [r["rule"]["caught"] - r["model"]["caught"] for r in rows]
    tally = json.loads(INSIGHTS.read_text())["tally"]
    assert tally == {"wins": sum(d > 0 for d in diff), "ties": diff.count(0),
                     "losses": sum(d < 0 for d in diff)}
    assert sum(tally.values()) == len(diff)


def test_the_insight_parts_keep_their_labels():
    code = (ROOT / "site" / "insights.js").read_text()
    for label in ("Exploratory: made after these outcomes were known.", "The windows overlap",
                  "no clear lead", "wasted swap", "had no reading",
                  "Most hits came before publishing.", "had no publishing date",
                  "Among all active drives", "could not be seen in these counters"):
        assert label in code
    assert "innerHTML" not in code

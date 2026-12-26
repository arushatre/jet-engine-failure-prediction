"""The drive sections of the page must say what forecasts/ and results/ say."""
import csv
import hashlib
import json
import re
from itertools import accumulate

from scripts import build_drives
from scripts.build_drives import (
    CHANCES,
    FEED,
    INSIGHTS,
    OUT,
    PAIRS,
    ROOT,
    build,
    build_chances,
    build_feed,
    build_insights,
    build_pairs,
)

DATA = json.loads(OUT.read_text())


def read(path):
    return json.loads((ROOT / path).read_text())


def all_drives(folder):
    with (ROOT / "forecasts" / folder / "all_drives.csv").open() as f:
        return list(csv.DictReader(f))


def test_committed_data_equals_a_fresh_build_and_stays_small():
    assert OUT.read_text() == build()
    assert OUT.stat().st_size < 150_000


def test_the_calculator_gets_every_published_chance_exactly():
    assert CHANCES.read_text() == build_chances()
    assert CHANCES.stat().st_size < 150_000
    rows = all_drives(build_drives.newest()["folder"])
    for days, gaps in json.loads(CHANCES.read_text()).items():
        chances = list(accumulate(gaps))
        assert len(chances) == DATA["live"]["drives"] == len(rows)
        assert chances == sorted(round(float(r[f"p{days}"]) * 1e8) for r in rows)
    # The default costs (600 and 200): chances above a sixth but not above a third, in the first
    # live forecast, which never changes.
    first = [round(float(r["p182"]) * 1e8) for r in all_drives("2026-09-30")]
    assert sum(v * 600 <= 200 * 1e8 < 2 * v * 600 for v in first) == 115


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


def test_the_feed_is_fresh_and_matches_the_published_files():
    assert FEED.read_text() == build_feed()
    feed = json.loads(FEED.read_text())
    assert feed["schema"] == 1 and feed["disclaimer"] and "Backblaze" in feed["credit"]
    live = sorted(p.parent.name for p in (ROOT / "forecasts").glob("*/forecast.json"))
    assert live and [e["folder"] for e in feed["forecasts"]] == live
    for entry in feed["forecasts"]:
        folder = ROOT / "forecasts" / entry["folder"]
        sums = dict(line.split()[::-1] for line in (folder / "SHA256SUMS").read_text().splitlines())
        for name, file in entry["files"].items():
            assert file["sha256"] == hashlib.sha256((folder / name).read_bytes()).hexdigest()
            assert file["sha256"] == sums.get(name, file["sha256"])
            assert file["url"].endswith(f"/forecast-{entry['folder']}/forecasts/{entry['folder']}/{name}")


def test_the_feed_never_mixes_up_live_and_backtest():
    feed = json.loads(FEED.read_text())
    for key, kind, inside in (("forecasts", "LIVE", False), ("backtests", "BACKTEST", True)):
        assert feed[key]
        for entry in feed[key]:
            assert (entry["kind"], entry["folder"].startswith("backtest/")) == (kind, inside)
            assert ("published" in entry) != inside
            assert ("simulated_publishing_date" in entry) == inside


def test_the_feed_scores_are_the_ledgers():
    feed = json.loads(FEED.read_text())
    ledger = {e["folder"]: e for e in read("results/ledger.json")}
    for entry in feed["forecasts"] + feed["backtests"]:
        for days, window in entry["windows"].items():
            scored = ledger.get(entry["folder"], {})
            saved = scored.get("windows", {}).get(days, {"status": scored.get("status", "PENDING")})
            assert window["status"] == saved["status"]
            assert ("score" in window) == (saved["status"] == "SCORED")
            if "score" in window:
                assert window["score"]["lists"] == saved["lists"]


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
    target = [e for e in ledger if e.get("kind") == "LIVE" and "windows" in e][-1]
    backtest = next(e for e in ledger if e.get("kind") == "BACKTEST" and "windows" in e)
    target["windows"]["90"] = backtest["windows"]["90"]
    ledger.append({"folder": "broken", "status": "ERROR"})
    real = build_drives.read
    monkeypatch.setattr(build_drives, "read",
                        lambda path: ledger if path == "results/ledger.json" else real(path))
    [live] = [s for s in json.loads(build())["scored"] if s["kind"] == "LIVE"
              and (s["cutoff"], s["days"]) == (target["data_cutoff"], 90)]
    assert live["published"] == target["published"]


def test_the_noscript_style_only_hides_the_loading_line():
    page = (ROOT / "site" / "index.html").read_text()
    assert re.findall(r"<noscript>(?:(?!</noscript>).)*?<style>(.*?)</style>", page,
                      re.DOTALL) == ["#p-load{display:none}"]


def test_the_insights_equal_a_fresh_build_and_stay_small():
    assert INSIGHTS.read_text() == build_insights()
    assert INSIGHTS.stat().st_size < 60_000


def test_the_page_gets_the_later_warning_signs():
    saved = read("results/insights.json")["misses"]["windows"]
    for window, source in zip(json.loads(INSIGHTS.read_text())["windows"], saved, strict=True):
        misses = window["misses"]
        assert misses["sign_before_failing"] == source["never_listed"]["sign_before_failing"]
        assert misses["sign_before_failing"]["checked"] == misses["warning_sign"]["none"]


def test_the_rule_tally_is_recounted_from_the_results():
    rows = [r for w in read("results/insights.json")["your_rule"]["windows"] for r in w["rises"]]
    diff = [r["rule"]["caught"] - r["model"]["caught"] for r in rows]
    tally = json.loads(INSIGHTS.read_text())["tally"]
    assert tally == {"wins": sum(d > 0 for d in diff), "ties": diff.count(0),
                     "losses": sum(d < 0 for d in diff)}
    assert sum(tally.values()) == len(diff)
    # "Most gaps are small enough to be chance": within two standard deviations of a counting gap.
    small = [abs(d) <= 2 * (r["rule"]["caught"] + r["model"]["caught"]) ** 0.5
             for d, r in zip(diff, rows)]
    assert sum(small) > len(small) / 2


def test_nearly_all_short_window_hits_had_failed_before_publishing():
    """The reason the page gives for showing no savings figure."""
    windows = read("results/insights.json")["warning_time"]["windows"]
    short = min(w["days"] for w in windows)
    hits = [w["model"] for w in windows if w["days"] == short]
    assert sum(h["failed_by_publishing"] for h in hits) > 0.9 * sum(h["failures"] for h in hits)


def test_the_insight_parts_keep_their_labels():
    code = (ROOT / "site" / "insights.js").read_text()
    for label in ("Exploratory: made after these outcomes were known.", "The lists are nested", "the windows overlap each other",
                  "small enough to be chance",
                  "no clear lead", "wasted replacement", "had no reading",
                  "Most hits came before publishing.", "had no publishing date",
                  "Among all active drives", "on the cutoff day", "showed one later, before the day they failed"):
        assert label in code
    assert "innerHTML" not in code
    assert "could not be seen" not in code
    assert "No savings figure" in code and "avoided" not in code.lower()


def test_the_guessing_game_is_fresh_and_does_not_give_the_answer_away():
    assert PAIRS.read_text() == build_pairs()
    assert PAIRS.stat().st_size < 20_000
    game = json.loads(PAIRS.read_text())
    windows = read("results/insights.json")["pairs"]["windows"]
    source = max((w for w in windows if w["days"] == game["days"] == 90), key=lambda w: w["cutoff"])
    assert game["cutoff"] == source["cutoff"] and game["right"] == source["right"]
    for pair, (failed, survivor) in zip(game["pairs"], source["pairs"], strict=True):
        drives, at = pair["drives"], pair["failed"]
        assert (drives[at]["serial"], drives[1 - at]["serial"]) == (failed[0], survivor[0])
        assert drives[0]["chance"] != drives[1]["chance"]  # the page has no tie wording
    sides = [pair["failed"] for pair in game["pairs"]]
    assert sum(sides) == len(sides) / 2 and sides != [i % 2 for i in range(len(sides))]


def test_every_published_forecast_is_in_the_ledger():
    """Without its entry the front page keeps showing the forecast before it."""
    folders = {p.parent.relative_to(ROOT / "forecasts").as_posix()
               for p in (ROOT / "forecasts").glob("**/forecast.json")}
    assert folders == {e["folder"] for e in read("results/ledger.json")}

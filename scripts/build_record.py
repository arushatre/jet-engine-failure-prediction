"""Write the game's public record into site/index.html from the result files.

`python scripts/build_record.py`, after scripts/build_game.py or scripts/learn_game.py. A test fails if
the page and the files differ.
"""
import json
from pathlib import Path

ROOT = Path(__file__).parents[1]
PAGE = ROOT / "site" / "index.html"
START, END = "<!-- record -->\n", "<!-- /record -->"


def share(x):
    return f"{x:.0%}"


def render():
    versions = json.loads((ROOT / "results" / "game_versions.json").read_text())["attempts"]
    players = json.loads((ROOT / "results" / "game_players.json").read_text())
    rows = []
    for number, attempt in enumerate(versions, 1):
        test = attempt["test"]
        verdict = "Released. It is the boss." if attempt["released"] else "Rejected: more false alarms."
        rows.append(
            f'<tr><th scope="row">Attempt {number}<br><span class="note">{verdict}</span></th>'
            f'<td>{share(test["caught"]["v1"])} → <b>{share(test["caught"]["v2"])}</b></td>'
            f'<td>{test["false_alarms"]["v1"]} → <b>{test["false_alarms"]["v2"]}</b> of {test["honest_recordings"]}</td></tr>')
    trained = sorted({a["trained_on"] for a in versions if a["released"]})
    names = ([f"Engine {k}" for k in range(1, len(players["ladder"]) + 1)] + ["Boss"]
             + [f"Daily {k}" for k in range(1, len(players["daily"]) + 1)])
    rates = "\n".join(
        f'<tr><th scope="row">{name}</th><td>{row["pens"]}</td>'
        + "".join(f"<td>{share(row[who])}</td>" for who in ("first-time", "practised", "expert")) + "</tr>"
        for name, row in zip(names, players["ladder"] + players["boss"] + players["daily"], strict=True))
    last = next(a for a in reversed(versions) if a["released"])
    return f"""<p>The boss trained on {last["lies_that_worked"]:,} lies that beat the first AI, all from {" and ".join(trained)}. It was then tested on {last["test"]["lies"]:,} new lies about {last["test"]["engines"]} engines it had never seen.</p>
<div class="box tab"><table>
<thead><tr><th scope="col">First AI → new AI</th><th scope="col">Lies caught</th><th scope="col">False alarms</th></tr></thead>
<tbody>
{chr(10).join(rows)}
</tbody></table></div>
<p class="note">“Lies caught” counts lies the flight estimate fell for. False alarms are untouched recordings called fake. The rule was set before the first attempt: release only if it catches more and raises no more false alarms. Each attempt had its own test engines, so compare within a row.</p>
<details><summary>How often simulated players win, for every engine</summary>
<div class="tab"><table class="hits">
<thead><tr><th scope="col">Round</th><th scope="col">Gauges</th><th scope="col">First-time</th><th scope="col">Practised</th><th scope="col">Expert</th></tr></thead>
<tbody>
{rates}
</tbody></table></div>
<p class="note">{players["per_engine_and_kind"]} simulated players of each kind on each engine. They are my guess at how people draw, not a measurement of people.</p></details>
"""


def main():
    page = PAGE.read_text()
    before, rest = page.split(START)
    PAGE.write_text(before + START + render() + END + rest.split(END)[1])


if __name__ == "__main__":
    main()

"""Rehearse the loop players will feed: send lies, save them, fetch them, train, test. Simulated only.

`python scripts/rehearse_game.py` has simulated players send lies on the game's own engines to the real
/api/lie code, with a file in place of the online store, and trains on what was saved. It writes
results/game_rehearsal.json and nothing else: it can never release a version.
"""
import json
import os
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
from fastapi.testclient import TestClient

from api import index
from game import lie, tougher
from game.players import KINDS, play
from scripts.learn_game import LIVE, learn

EACH = 12  # players of each kind on each engine


def main():
    rows, sent = {}, 0
    index.store, index.MAX_LIES = rows.__setitem__, 10_000
    os.environ["BLOB_STORE_ID"] = "rehearsal"
    client = TestClient(index.app)
    rules = json.loads((index.GAME / "rules.json").read_text())
    for engine in [*rules["ladder"], *rules["daily"], rules["boss"]]:
        game, _, judge = index.game_round(engine)
        for k, who in enumerate(KINDS):
            for drawn in play(np.random.default_rng([30, engine, k]), game, who, EACH, judge)[0]:
                reply = client.post("/api/lie", json={"engine": engine, "lie": lie.write(drawn)}).json()
                sent += 1
                assert reply.get("saved") or "nothing was drawn" in reply["detail"], reply
    with tempfile.TemporaryDirectory() as folder:
        saved = Path(folder) / "lies.jsonl"
        saved.write_text("".join(json.dumps(row) + "\n" for row in rows.values()))
        report, _ = learn(str(saved), 2, tougher.load(LIVE))  # attempt 2's test, so not new evidence
    report |= {"trained_on": "simulated players, through the real save route", "sent": sent, "saved": len(rows),
               "saved_that_worked": sum(row["fooled"] for row in rows.values()),
               "would_be_released": report.pop("released")}
    (ROOT / "results" / "game_rehearsal.json").write_text(json.dumps(report, indent=1) + "\n")
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()

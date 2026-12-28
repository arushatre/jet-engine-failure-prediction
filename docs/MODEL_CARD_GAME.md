# Model card: "Can you fool it?"

A game on the front page. A simulated engine is 12 flights from failing. The player redraws the last 45
flights of its gauges and wins if the AI expects 30 flights or more and does not notice the fake.

## Who judges

Every answer comes from a real model. The browser runs the same code as Python, and
[a test](../tests/test_game.py) compares the two on every engine in the game.

| Part | What it is | Changed for the game? |
|---|---|---|
| Flights left | The published engine model, `fd001-v1` | No |
| First check (engines 1 to 5 and the daily one) | The published [trust layer](../MODEL_CARD.md), stopping at any warning on a redrawn flight | No |
| Second check (the boss) | A logistic regression over the first check's scores and how each group of gauges wore | Trained for the game |

- 30 flights is the engine model's own alarm line.
- A pen moves 3 to 7 sensors together, along the direction they wear in. Each keeps its own recorded
  jitter, so the player bends the trend and not the noise. Faking single sensors was tried first, and
  simulated players won almost no rounds (an early trial, with no result file kept).
- The engines are NASA **training** engines, so the model has seen their honest readings. The test
  engines are never used, because nothing may be tuned on them.

## Is it winnable?

Simulated players, 200 of each kind per engine. They are a guess at how people draw, not a measurement
of people. Engines were picked by a first scan and measured again with new players.

| Share of rounds won | First-time | Practised | Expert |
|---|---|---|---|
| Engines 1 to 5, average | 29% | 60% | 78% |
| 28 daily engines, average | 31% | 71% | 89% |
| Boss | 26% | 76% | 94% |

Every engine is in [game_players.json](../results/game_players.json) and on the site. The boss engine was
picked by hand because it can be beaten: on most engines the second check is close to unbeatable.

## The learning loop

The rule was fixed first: release only if the new check catches a larger share of the lies the engine
model believed, on simulated players it never saw and engines kept out of its training (95% interval above
zero), and flags no more honest recordings.

| Attempt | Trained on | Lies caught, first check | New check | False alarms, first check | New check | Released |
|---|---|---|---|---|---|---|
| 1 | 1,425 simulated lies | 37% | 83% | 4 of 179 | 7 of 179 | No |
| 2 | 2,054 simulated lies | 47% | 87% | 6 of 187 | 3 of 187 | Yes, as the boss |

After attempt 1 failed, the way its limit is set was changed and the test engines were drawn again. The
rule stayed the same. Two tries give two chances to pass, so read attempt 2 with that in mind.

The lies in that table were tuned against the **first** check. When simulated players tune their lies
against the boss itself, on the same 25 engines, it catches 81%, and simulated experts win 25% of rounds
([numbers](../results/game_adapted.json)).

A rehearsal then sent 1,224 simulated lies through the site's own save route and trained on the file that
came out. It caught 85% with 1 false alarm. It uses the test engines of attempt 2, so it shows that the
route works and is not new evidence ([numbers](../results/game_rehearsal.json)).

A review on 2026-12-27 found that the rule compared a new version only with the first check, so that
rehearsal could have replaced a better boss. The rule is now stricter: a new version must also beat the
live boss in the same way, and every attempt draws its own test engines and players. The rehearsal fails
it, 85% against 87%.

**No version has trained on players' lies.** When one does, the record on the site will say so.

## What is saved

The engine, the drawn lines, the version that judged them, the verdict and the flights it expected. No
name, address, cookie or device detail goes in the record. The server judges each lie again, so a browser
cannot claim a win. The store is private. If it is full or down, the game still works and says the lie
was not saved.

```
vercel env pull .env.local --environment production
(set -a; . ./.env.local; set +a; .venv/bin/python scripts/fetch_lies.py)
.venv/bin/python scripts/learn_game.py --lies data/lies.jsonl   # adds an attempt to the public record
.venv/bin/python scripts/learn_game.py --adapted                # after a release: players who tune on the new boss
.venv/bin/python scripts/build_record.py                        # writes it on the page
```

## Limits

- The directions gauges wear in, the first check and the engine model were all fitted on every training
  engine, including those kept out of the second check's training.
- A flat line that carries on from where each gauge was beats all 34 engines. The skill is seeing where that
  is, on every gauge, in time. After that the game is how big a lie you can get away with.
- The data is a simulation. Fooling this AI says nothing about real engines or their safety checks.
- The game changes only the trend of the readings. A real attacker could change the noise too.
- The second check was tested on lies made by the same simulator that made its training lies. People may
  draw lies it has never seen.
- Anyone can send lies, including junk drawn on purpose, so look at them before training.
- The free store takes 2,000 writes a month. The site allows 100 calls a minute per address, so one
  person could still fill it. Rounds would go on, unsaved.

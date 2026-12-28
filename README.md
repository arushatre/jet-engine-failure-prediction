# Failcast

It predicts which machines will die, publishes its guesses before the results are out, and tells
you when not to trust it. (The trust check covers the engines, not the drives.)

**Live demo: https://jet-engine-failure-prediction.vercel.app**

## Can you fool it?

![A losing round, then a winning one: gauges are redrawn by finger while a jet engine shaped like an eye grows suspicious](docs/game.gif)

A simulated jet engine is about to fail. Redraw its gauges with your finger and make the AI say it is
healthy, without getting caught. The AI is the real failure model and the real sensor check from this
repo, running in your browser. Beat five engines, then the boss: a tougher check trained on simulated lies that
beat the first one. A link lets a friend try to beat your lie.

- Simulated first-time players win 29% of rounds on the five engines, simulated experts 78%.
- The boss's check caught 87% of new lies, against 47% for the first one, with 3 false alarms against 6 on
  187 honest recordings. It caught 81% when the lies were tuned against it. An earlier attempt raised more false alarms and was not released.
- So far it has trained on **simulated** lies only. How it works, and what is saved: [game model
  card](docs/MODEL_CARD_GAME.md).

Below the game: break a simulated engine's sensor in six ways, or browse the drive forecast and its
scoreboard.

## In 10 seconds

| | Jet engines | Hard drives |
|---|---|---|
| Data | NASA C-MAPSS, **simulated** | Backblaze Drive Stats, **real** drives |
| Question | How many flight cycles are left? | Will this drive fail within 90 or 182 days? |
| Extra | Says TRUST, CAUTION or DON'T TRUST | Forecast published before the results were released |

The decision it serves: which machines to replace now, watch, or leave. On the site you set what a
failure and an early replacement cost, and the list changes. The starting costs are made up, and no
savings are claimed.

## The live forecast

[Forecast from data up to 2026-09-30](https://github.com/arushatre/jet-engine-failure-prediction/releases/tag/forecast-2026-09-30),
published 2026-12-26. It ranks 17,914 active drives of one model, ST12000NM0008, and lists the top
100 for each window.

| Window | Closes | Status |
|---|---|---|
| 90 days | 2026-12-29 | PENDING. Mostly over at publishing, but the results were not public |
| 182 days | 2027-03-31 | PENDING. The part after publishing is scored separately |

**Nothing has been scored yet.** The scoring rule and two simple comparison lists were fixed in
advance ([section C](docs/PREREGISTRATION.md)).

Check the files against their SHA-256 hashes:

```
gh release download forecast-2026-09-30 -R arushatre/jet-engine-failure-prediction -D check && (cd check && shasum -a 256 -c SHA256SUMS)
```

A matching hash shows your files match the list beside them. It does not show when they were made.
For that, look at the date on the public release and tag, and keep your own copy of `SHA256SUMS`.
A repository owner can still delete or replace a release.

To rebuild it from the data instead (needs the drive data, see [Run it](#run-it)):

```
.venv/bin/python -c "from datetime import date; from pathlib import Path; from drives import ledger; ledger.make(date(2026, 9, 30), date(2026, 12, 26), Path('rebuild/2026-09-30'))"
(cd rebuild/2026-09-30 && shasum -a 256 -c ../../forecasts/2026-09-30/SHA256SUMS)
```

It refuses to write over an existing folder, so delete `rebuild/` before a second run.

## Use the data

- Feed of every forecast, with its status and scores, plus file hashes for live ones:
  https://jet-engine-failure-prediction.vercel.app/forecasts.json
- Every drive's chance in the live forecast:
  [all_drives.csv](https://raw.githubusercontent.com/arushatre/jet-engine-failure-prediction/refs/tags/forecast-2026-09-30/forecasts/2026-09-30/all_drives.csv)

The feed keeps backtests in a separate list marked BACKTEST. This is real drive data, but it is not
for real maintenance, replacement, purchase or safety decisions. Credit Backblaze Drive Stats as
the source.

The 5 drives ranked riskiest over 182 days in the newest forecast:

```python
import csv, io, json, urllib.request

def get(url):
    return urllib.request.urlopen(url).read().decode()

feed = json.loads(get("https://jet-engine-failure-prediction.vercel.app/forecasts.json"))
newest = feed["forecasts"][-1]
rows = csv.DictReader(io.StringIO(get(newest["files"]["all_drives.csv"]["url"])))
for row in sorted(rows, key=lambda r: float(r["p182"]), reverse=True)[:5]:
    print(row["serial_number"], row["p182"])
```

Ask the engine model about one cycle of one simulated engine. With so little history it answers
CAUTION:

```
curl -s https://jet-engine-failure-prediction.vercel.app/api/predict -H 'Content-Type: application/json' -d '{"cycles":[1],"sensors":{"s2":[642.83],"s3":[1590.31],"s4":[1408.6],"s7":[553.94],"s8":[2388.11],"s9":[9051.5],"s11":[47.53],"s12":[521.75],"s13":[2388.12],"s14":[8136.06],"s15":[8.4849],"s17":[393],"s20":[38.7],"s21":[23.3795]}}'
```

## Results

### Engines: 100 test engines

Features, model and alert rule were frozen before the test set was scored. Public history cannot prove
it: the repo was [first pushed after the results](MODEL_CARD.md#what-the-public-history-shows).

RMSE is the typical miss in flight cycles.

| Model | RMSE, capped at 125 | RMSE, raw | NASA score (lower is better) |
|---|---|---|---|
| Mean baseline | 41.94 | 43.07 | 33,629 |
| Linear regression | 18.17 | 19.47 | 623 |
| Random forest (added later) | 12.05 | 13.39 | 244 |
| **LightGBM** | **11.28** | **12.63** | **217** |

- The 95% interval on 11.28 is 9.3 to 13.1. In cross-validation the model scored 13.06, so expect
  about 13 on new engines.
- The alert (below 30 cycles) caught 22 of 25 at-risk engines, with 1 false alarm.
- A second, more cautious early warning caught 25 of 25, with 2 false alarms. It was added after
  the test set had been opened.

### The trust layer: 30 held-back engines, faults injected on purpose

SD is the standard deviation of a sensor's reading around its own trailing mean, its normal noise.

| Fault, noticed within 20 cycles | Trust layer | Fixed limits |
|---|---|---|
| All unseen single-sensor faults | 84.3% | 49.2% |
| Sudden offset, +3 SD | 100.0% | 41.2% |
| Added noise, 2 SD | 72.9% | 42.9% |
| Slow drift, +5 SD over 60 cycles | 51.9% | 14.5% |
| Drift that copies normal wear | 21.7% | 11.0% |

"Noticed" includes chance alarms: with no fault, the trust layer still left TRUST in 7.6% of the same
windows (checked after the evaluation).

Where it falls short:

- **Slow drift** was noticed only about half the time (52%).
- **Drift that copies wear** was noticed 22% of the time. It mostly gets through.
- **FD003**, engines with an extra failure mode: only 44.8% of cycles were refused. (FD002, with
  different operating conditions: 100.0%.)
- **The CAUTION range** held the true value 96.9% of the time against a nominal 80%. It is too
  wide, and it has no guarantee.
- **False alarms:** 0.64% of clean cycles, but at least one on 20% of engines.

### Drives: two locked tests, each opened once

Locked means the settings were fixed before the test was scored. SMART 187 is the drive's own count of
read errors it could not fix. PR-AUC scores the ranking of the whole fleet, and higher is better.

Hits are real failures among the 100 highest ranked drives.

| | 90 days | 182 days |
|---|---|---|
| Failures among all drives | 144 of 18,362 | 272 of 18,420 |
| **LightGBM, hits in top 100** | **48** | **59** |
| 30-day change in SMART 187 alone | 45 | 59 |
| Logistic regression | 44 | 57 |
| Warning rule (count of error counters) | 33 | 42 |
| Recall of LightGBM's top 100 | 33.3% | 21.7% |
| PR-AUC, LightGBM | 0.365 | 0.320 |
| PR-AUC, SMART 187 change | 0.244 | 0.200 |

- **No clear lead in the top 100 over watching SMART 187 alone.** Both 95% intervals for the
  difference include zero. The model ranks the whole fleet better (PR-AUC), which is a different thing.
  Against logistic regression, even that lead is clear at 90 days only.
- **Most failures are missed.**
- The SMART 187 comparison was thought of after validation, before the tests.

### Backtests: few hits are in the future

The forecast code run on old cutoffs, with a simulated publishing date 87 days later. These dates
overlap ones used to choose or test settings, so they show the loop works and are not new evidence.

- At 90 days, the three backtests had 46, 47 and 45 hits, but only 1, 1 and 1 came after publishing.
- At 182 days, the two closed backtests had 65 and 63 hits. After publishing: 19 of 51 and 22 of 59
  drives still listed.

API speed, 60 warm calls from one machine: median round trip 253 ms, 95th percentile 277 ms. The
first call, on a cold server, took 4986 ms.

## Method

- **Engines:** 14 sensors, each with its current value and its mean, spread and slope over the last
  30 cycles. LightGBM, checked with 5 folds that keep whole engines together.
- **Trust layer:** estimates each sensor from the others. One or two suspects are replaced and the
  range widened. Three or more, or an unfamiliar engine, and no number is given.
- **Drives:** one row per drive per forecast date, features from that day and earlier, split by
  time. The simplest model within one standard error of the best wins.
- **Rules first:** the trust and drive test plans were [pushed publicly](docs/PREREGISTRATION.md)
  before their results.

```mermaid
flowchart LR
  N[NASA C-MAPSS] --> E[Engine model]
  N --> T[Trust layer]
  T -->|TRUST / CAUTION / DON'T TRUST| A[API on Vercel]
  E --> A --> W[Web demo]
  B[Backblaze daily files] --> D[Drive models] --> F[Forecast + SHA-256] --> R[GitHub release]
  B --> S[Scoring, weekly GitHub Action] --> L[results/ledger.json]
  R --> S
  F --> W
```

Details: [engine model card](MODEL_CARD.md), [drive model card](docs/MODEL_CARD_DRIVES.md),
[automation](docs/AUTOMATION.md). Every number on this page is in `results/` or the forecast files.

## What went wrong or did not work

Besides the weak spots above:

- The engine range was changed twice after its design: a margin after validation, and a bug fix after
  a first test run.
- One trust check ("jump") was removed because it added nothing on the tuning engines.
- A trial backtest read one day of later outcomes before the drive tests were opened. Models were
  already frozen. It is [disclosed](docs/PREREGISTRATION.md) in section C.
- The trust check's fault types were not fully unseen: a reviewer ran them on the tuning engines before
  the evaluation. No limit, check or rule changed after that.
- The 182-day drive test was not fully unseen: the 90-day validation had shown outcomes inside it.
- The API worked on Vercel previews and failed in production, which lacked a library LightGBM needs.
  The repo now ships it.

## Limitations

- The engine data is a simulation with one operating condition and one failure mode. It says nothing
  about real aircraft.
- The drive model covers one drive model in one company's data centres. It says nothing about
  whether any brand or model is good or bad.
- Not for real maintenance, replacement, purchase or safety decisions.
- No live forecast has been scored.

## Run it

Python 3.11 (on a Mac, also `brew install libomp`). The demo files, the live check and a few tests also
need Node. Set up once:

```
python3.11 -m venv .venv && .venv/bin/pip install -r requirements.txt
```

| To | Command |
|---|---|
| Rebuild engine validation and test results | `.venv/bin/python run.py --test` |
| Replay the six improvement rounds | `.venv/bin/python experiments.py` |
| Run the tests | `.venv/bin/python -m pytest -q tests` |
| Lint and test (needs uv, for `uvx`) | `scripts/verify.sh` |
| Rebuild the saved model, then the detector (`git checkout artifacts/` brings the frozen ones back) | `.venv/bin/python -m rul.artifact && .venv/bin/python -m rul.trust` |
| Rebuild the site's data files | `.venv/bin/python scripts/build_drives.py && .venv/bin/python scripts/build_demo.py` |
| Repeat the trust evaluation | `mv results/trust.json trust.old.json && .venv/bin/python trust_eval.py && .venv/bin/python trust_eval.py --open` |
| Rerun the post hoc trust checks (needs `results/trust.json`) | `.venv/bin/python trust_posthoc.py` |
| Check the published forecast files | `(cd forecasts/2026-09-30 && shasum -a 256 -c SHA256SUMS)` |
| Check the live site | `.venv/bin/python scripts/verify_live.py` |
| Measure the live API's speed | `.venv/bin/python scripts/latency.py https://jet-engine-failure-prediction.vercel.app` |
| Redraw the share image and this page's GIF (needs ffmpeg and Chrome) | `node scripts/share_image.mjs` |
| Rebuild the game's engines and simulated win rates | `.venv/bin/python scripts/build_game.py && .venv/bin/python scripts/build_record.py` |
| Rehearse the learning loop on simulated lies | `.venv/bin/python scripts/rehearse_game.py` |
| Download the drive data (about 25 minutes on the author's Mac) | `for q in Q1_2025 Q2_2025 Q3_2025 Q4_2025 Q1_2026 Q2_2026 Q3_2026; do .venv/bin/python -m drives.extract $q; done` |
| Repeat the drive model choice (needs the drive data; move `results/drives.json` away first) | `.venv/bin/python -m drives.model 182 && .venv/bin/python -m drives.model 90` |
| Score the forecasts (needs the drive data) | `.venv/bin/python -m drives.ledger score` |
| Rebuild a backtest (needs the drive data; delete its folder first) | `.venv/bin/python -m drives.ledger backtest 2026-06-30` |
| Repeat the challenger search (about 15 minutes; needs the drive data; move `results/challenger_search.json` away first) | `.venv/bin/python -m drives.search` |
| Rebuild the exploratory analysis (needs the drive data) | `.venv/bin/python -m drives.insights` |
| Handle a new quarter, if one is public | `.venv/bin/python -m drives.quarterly` |

A rebuild of the engine results can change the random forest's numbers in their last one to three
digits (about 1e-14, relative).

If NASA's server drops the download, see Rebuild in the [model card](MODEL_CARD.md).

## Repo map

`rul/` engines and trust layer · `drives/` drive model, forecasts, scoring · `api/`, `site/` live
demo · `forecasts/` published files · `results/` numbers · `tests/` · `docs/` plans and notes

## Data, credit and licence

- **Engines:** NASA C-MAPSS. Saxena, Goebel, Simon and Eklund, "Damage propagation modeling for
  aircraft engine run-to-failure simulation", PHM 2008.
  [Download](https://data.nasa.gov/docs/legacy/CMAPSSData.zip).
- **Drives:** [Backblaze Hard Drive Test Data](https://www.backblaze.com/cloud-storage/resources/hard-drive-test-data).
  Backblaze asks users to cite it as the source, accept responsibility for how they use the data,
  and not sell the data itself. Thank you for releasing it.

Neither NASA nor Backblaze has reviewed or endorsed this project.

The code is [MIT licensed](LICENSE). The licence does not cover NASA's or Backblaze's data.

Built by Arush Atre.

# Quarterly automation

`.github/workflows/quarterly.yml` runs `python -m drives.quarterly` every Monday, and by hand.

## What it does

The last quarter handled is the last row of `results/challengers.json` (Q3 2026 before the first
row). If the quarter after it is not public, nothing changes. If it is:

1. Download the missing daily files of every public quarter after the last one handled, and check
   each new file: the same columns, no drive twice on a day, no needed column empty. A bad file in any
   of these quarters stops the run before scoring.
2. Score the published forecasts (`results/ledger.json`): hits and misses for the model and for each
   baseline list. A window that has not closed stays PENDING. A missing day does not stop scoring
   (section C of `PREREGISTRATION.md` allows 3 in a window), but it stops the steps below, because
   training needs every day. The steps below handle one quarter, the oldest one waiting.
3. Compare every feature on the quarter's last day with the previous 90-day training data
   (`results/drift.json`). PSI above 0.2 is listed as drifted. It is a report, it triggers nothing.
   Power-on hours and other running totals always drift, because the drives get older.
4. Compare the challengers with the current settings (`results/challengers.json`).
5. Write the next forecast as a workflow artifact, `next-forecast`, kept for 90 days.

Results and the site's data files (`site/*.json`) are committed by `github-actions[bot]`, from the default branch only. A quarter is handled
once. If several are waiting, all are used for scoring at once, and each weekly run trains on one.

Then one issue, "Review the forecast, deploy the site", is opened unless one is already open. The
workflow does not deploy, so until someone does, the live site shows the old results. Pushes made
with the workflow's built-in token do not start CI: run `scripts/verify.sh` on that commit before
deploying.

## Promotion rule

For each window, every model is fitted on the forecast dates whose window had closed by the newest
closed date, and compared on that date. A challenger replaces the current settings only if the 95%
interval of its PR-AUC minus the current one (paired bootstrap over whole drives, 2000 draws) is
wholly above zero, on a window that was not public when the challenger list was fixed (it starts on
or after 2026-10-01). Otherwise the current settings stay. Every comparison is logged.

The list, one per window, is in `drives/quarterly.py`. The 90-day entry comes from the search in
[CHALLENGER_PLAN.md](CHALLENGER_PLAN.md). If it changes, `PUBLIC_WHEN_LISTED` must move to the newest
public day.

## Publishing a forecast

The workflow never publishes one. A published forecast is permanent, so a person or agent reviews the
artifact and applies the gate in section C of `PREREGISTRATION.md`. Work on an up-to-date `main`: the
workflow commits its results and promotions there, and the daily check reads the forecast from there. On an
older checkout the rebuild uses the old settings without saying so. To rebuild it, with the date it will be
published:

    python -m drives.extract Q4_2026          # and every earlier quarter that is not in data/drives
    python -m drives.quarterly forecast 2026-12-31 2027-02-15

This uses any promoted settings. `python -m drives.ledger make` does not. If it stops partway, delete its
folder in `review/` before trying again.

Once the gate has passed, publish in this order. The site links to the tag, so the deploy comes last:

1. Move the folder from `review/` to `forecasts/`.
2. Run `python -m drives.ledger score`, then `python scripts/build_drives.py`. Without them the front page keeps
   showing the forecast before it.
3. Run `scripts/verify.sh`, commit and push.
4. Tag that commit `forecast-<cutoff>`, push the tag, and make a GitHub release from it with all 5 files.
5. Deploy as below.

## Deploy and roll back

Note the address of the live deployment first. The newest one in `vercel ls` may not be live, so use
`vercel inspect https://jet-engine-failure-prediction.vercel.app`. Then:

    vercel deploy --prod --skip-domain --yes   # builds, prints a URL, the live site stays as it was
    vercel promote <url> --yes                 # makes it live
    python scripts/verify_live.py              # compares the live site with this checkout

If the check fails, go back with `vercel rollback <previous url>`.

## Daily check of the live site

`.github/workflows/live.yml` runs `python scripts/verify_live.py --light` from `main` every day, and
by hand. It checks the home page, the API, the demo predictions and the published forecast files. It does
not compare the site's files with `main`, because `main` may be ahead until the next deploy.

When GitHub's raw file host is down, the check reads the same tagged files through GitHub's API, and
they must still match their SHA-256. If the check fails twice in a row, a minute apart, one issue, "The
live site check failed", is opened unless one is already open.

## By hand

In GitHub: Actions, Quarterly, Run workflow. `dry_run` runs everything and keeps the artifacts but
writes nothing to the repo. Locally: `python -m drives.quarterly`.

## When it fails

One issue, "The quarterly run failed", is opened unless one is already open. Results written before
the failure are committed, but the quarter is not marked as handled, so the next run starts it again.
Downloaded days are kept. If Backblaze replaces a bad file, delete the `drives-` caches (Actions,
Caches), or the old copy is used again.

The exception is `python -m drives.insights`, which runs after the quarter is marked as handled: if only
that step fails, the new scores are still committed with the old `results/insights.json` and the quarter
is not redone, so run it and `python scripts/build_drives.py` by hand and commit.

It also fails if a quarter is still not public 120 days after it ended, in case its address changed.
Rerunning an old run cannot replace newer results: its commit conflicts and fails, or changes nothing
and only reopens the review issue.

## Limits

- GitHub runs schedules only from the default branch, and pauses them after 60 days without repo
  activity in a public repo.
- GitHub drops a cache after 7 days without use. The history is then downloaded again, which is slow
  but needs no action. The job has 3 hours.
- A day that Backblaze never releases blocks training until someone decides what to do. Later
  quarters are still downloaded and scored, and every run fails until then, so an issue stays open.
- Quarters come about 90 days apart, so in a quiet repo the schedule will often be paused when one
  arrives. Then no issue is opened either, and the daily check stops too. Check, and run it by
  hand.
- One challenger for 90 days and three for 182, every quarter: at 95%, a lucky promotion will happen now and
  then.
- After the first promotion for a window, its original settings leave the comparison. They can only
  come back by hand. The 90-day window has a single challenger, so after its promotion nothing is compared
  there until someone lists a new one.
- No forecast is written from a quarter if the quarter after it is already public.

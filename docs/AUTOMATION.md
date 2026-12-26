# Quarterly automation

`.github/workflows/quarterly.yml` runs `python -m drives.quarterly` every Monday, and by hand.

## What it does

The last quarter handled is the last row of `results/challengers.json` (Q3 2026 before the first
row). If the quarter after it is not public, nothing changes. If it is:

1. Download the daily files that are missing and check the new quarter: every day present, the same
   columns, no drive twice on a day, no needed column empty. A bad quarter stops the run.
2. Score the published forecasts. A window that has not closed stays PENDING (`results/ledger.json`).
3. Compare every feature on the quarter's last day with the previous 90-day training data
   (`results/drift.json`). PSI above 0.2 is listed as drifted. It is a report, it triggers nothing.
4. Compare the challengers with the current settings (`results/challengers.json`).
5. Write the next forecast as a workflow artifact, `next-forecast`, kept for 90 days.

Results are committed by `github-actions[bot]`, from the default branch only. A quarter is handled
once. If several are waiting, each weekly run takes one.

## Promotion rule

For each window, every model is fitted on the forecast dates whose window had closed by the newest
closed date, and compared on that date. A challenger replaces the current settings only if the 95%
interval of its PR-AUC minus the current one (paired bootstrap over whole drives, 2000 draws) is
wholly above zero, on a window that was not public when the challenger list was fixed (it starts on
or after 2026-10-01). Otherwise the current settings stay. Every comparison is logged.

The list is in `drives/quarterly.py`. If it changes, `PUBLIC_WHEN_LISTED` must move to the newest
public day.

## Publishing a forecast

The workflow never publishes one. A published forecast is permanent, so a person or agent reviews the
artifact and applies the gate in section C of `PREREGISTRATION.md`. To rebuild it, with the date it
will be published:

    python -m drives.quarterly forecast 2026-12-31 2027-02-15

This uses any promoted settings. `python -m drives.ledger make` does not.

## By hand

In GitHub: Actions, Quarterly, Run workflow. `dry_run` runs everything and keeps the artifacts but
writes nothing to the repo. Locally: `python -m drives.quarterly`.

## When it fails

One issue, "The quarterly run failed", is opened unless one is already open. Nothing is committed,
and the next run starts the quarter again. Downloaded days are kept.

## Limits

- GitHub runs schedules only from the default branch, and pauses them after 60 days without repo
  activity in a public repo.
- GitHub drops a cache after 7 days without use. The history is then downloaded again, which is slow
  but needs no action. The job has 3 hours.
- A day that Backblaze never releases blocks the quarter until someone decides what to do.
- Three challengers over two windows, every quarter: at 95%, a lucky promotion will happen now and
  then.
- No forecast is written from a quarter if the quarter after it is already public.

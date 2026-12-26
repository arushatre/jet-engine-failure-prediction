# Evaluation plans, written before the results

Each section is committed before its evaluation is run. Later changes are added as dated amendments;
nothing above an amendment is edited. Results are reported whatever they show.

## A. Trust layer for the engine model (2026-12-26)

**Question.** When an engine's readings go wrong, does the system notice, name the right sensor and
stop giving bad answers, without crying wolf as healthy engines wear out?

**Engines.** The 100 FD001 *training* engines, shuffled once with seed 42: 50 to learn normal
behaviour ("fit"), 20 to set thresholds ("tune"), 30 to evaluate. The FD001 test engines are not
used. The 30 are scored once, after the detector and its thresholds are committed.

**Predictions.** The published model has seen all 100 of these engines, so its errors on them would
look too good. Errors here come from a model with the same settings trained only on the 70 fit and
tune engines, with its conformal margin learned inside those 70. The live system then uses the same
detector settings refitted on all 100, and the page says which numbers belong to which.

**Faults.** One sensor of one engine goes wrong at a random cycle between 40 and 20 before failure
(seed 42), and stays wrong. Sizes are in SDs of that sensor's reading around its own trailing
30-cycle mean on fit engines. Every engine and sensor gets every fault.

| Fault | Used for tuning | Used only in the evaluation |
|---|---|---|
| Frozen at its last value | yes | yes (same fault, new engines) |
| Added noise | 3 SD | 2 and 5 SD |
| Sudden offset, up and down | 4 SD | 3 and 6 SD |
| Slow drift, up and down | 6 SD over 40 cycles | 5 SD over 25 and over 60 cycles |
| Missing | from then on | from then on; and one reading in three |
| Wrong scale (reading moves twice as far from its healthy mean) | no | yes |
| Two and four sensors offset by 4 SD at once | no | yes |
| Drift that copies normal wear, at twice the engine's own rate | no | yes; expected to be missed |

**Unfamiliar engines.** All training engines of FD002 (six operating conditions) and FD003 (an extra
failure mode). Neither is used for fitting or tuning. FD003 also contains FD001's failure mode, and
its engines may look normal early on, so acceptance there is not automatically a mistake.

**States.** TRUST: nothing suspicious. CAUTION: one or two suspect sensors, or a short history. Each
suspect sensor is replaced by its estimate from the other sensors, the engine is predicted again, and
the range covers both ranges. DON'T TRUST: three or more suspect sensors, or an engine unlike the
training data; no number is given.

**Thresholds.** Chosen on the tune engines for the highest detection rate that keeps non-TRUST cycles
at or below 0.5% of clean cycles from cycle 30 to failure.

**Headline.** The share of evaluation-only single-sensor faults noticed within 20 cycles, averaged
equally over fault settings, next to the false alarm rate on the 30 clean, complete lives.

**Also reported**
- False alarms: share of clean cycles, and share of engines with at least one; by life stage.
- Per fault: detection within 20 cycles, median delay, and how often the right sensor is named first.
- RMSE (RUL capped at 125) for accepted, cautioned and refused cycles after a fault, with and without
  the trust layer. For refused cycles, the error the number would have had.
- Coverage of the CAUTION range against its nominal 80%. It is a heuristic with no guarantee:
  conformal coverage does not hold once the data has shifted.
- FD002 and FD003: share refused in each third of life, and error on what was accepted. For FD002, next
  to a rule that only looks at the operating settings.
- 95% bootstrap intervals that resample whole engines.

**Baseline.** Fixed lower and upper limits per sensor, plus the missing check, with the margin set on the
same tune engines to the same 0.5% budget.

**Decision rules**
1. The detector is used only if its headline rate beats the baseline's, with the 95% interval of the
   difference above zero, and its false alarm share on evaluation engines is at most 2%. Otherwise the
   baseline is used, and the README says so.
2. Each check is removed if, on the tune engines, leaving it out costs less than 1 percentage point of
   detection averaged over the tuning faults and unfamiliar-engine checks are unaffected. Decided before
   the 30 engines are opened.

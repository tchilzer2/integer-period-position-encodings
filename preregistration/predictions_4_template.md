# Predictions for Experiment 4

Written BEFORE running. Save this file as predictions\_4.md, put the date and time below, and do not edit it afterward.

Date/time written: \_\_11/20/2026 6:50 PM\_\_\_\_\_\_\_\_\_\_\_\_

These are Claude's baseline guesses. Thomas, you may change any of them before you run, but write your changes here first, not after.

## What experiment 4 asks

In experiment 3 the clocks built from your plane periods did better than the standard encodings on periodic\_copy at length 256. The repeat lengths in that task (3, 5, 7, 11) divide evenly into your clock periods, so the result could come from that match instead of from anything specific to reptend primes. Experiment 4 separates those possibilities.

## Part A (80 runs): two tasks x 8 encodings x 5 seeds

* periodic\_copy: repeat lengths 3, 5, 7, 11 (same as before)
* periodic\_copy\_coprime: repeat lengths 11, 13, 17, 19 (none of them divide your periods 6, 18, 108, 16, 28, 60)

Encodings: prime\_clock (your periods), smooth\_random\_clock, random\_clock, sin\_lin, sinusoidal, task\_clock (periods 11, 13, 17, 19, 23, 29, built to match the coprime task, so an oracle), nonreptend\_clock (periods 10, 12, 30, 36, 40, 42 from ordinary primes), orbit\_clock (features from the reptend orbits themselves, including the Hit and class bits).

## Part B (30 runs): smooth\_random\_clock with 30 different random period sets (seeds 100 to 129)

Asks whether your specific set of periods stands out among sets with the same divisibility structure.

## Hypotheses (accuracy at length 256)

* H11: On periodic\_copy\_coprime, prime\_clock loses its advantage over sinusoidal (gap smaller than the larger std). Reason: the task periods no longer line up with the clock periods.
* H12: On periodic\_copy\_coprime, task\_clock is the best encoding by more than the larger std.
* H13: On periodic\_copy, nonreptend\_clock lands within the larger std of prime\_clock. If so, the effect comes from structured integer periods in general, not reptend primes specifically.
* H14: orbit\_clock does not beat prime\_clock on either task.
* H15: In Part B, your specific prime\_clock result sits inside the middle of the 30 random smooth sets (not in the top 3 of 31).

## Decision rule

A difference counts only if it is larger than the larger of the two standard deviations. Anything smaller is "not separated yet", not "no effect" and not "effect".

## Commands

Part A (about 55 min on CPU):
python pe\_experiment.py --task periodic\_copy,periodic\_copy\_coprime --pe prime\_clock,smooth\_random\_clock,random\_clock,sin\_lin,sinusoidal,task\_clock,nonreptend\_clock,orbit\_clock --seeds 5 --steps 2000 --offset-max 108 --out results\_exp4a.csv

Part B (about 20 min):
python pe\_experiment.py --task periodic\_copy --pe smooth\_random\_clock --seeds 30 --seed-start 100 --steps 2000 --offset-max 108 --out results\_exp4b.csv

Reports afterward:
python pe\_experiment.py --summarize results\_exp4a.csv
python pe\_experiment.py --per-seed results\_exp4b.csv


# Predictions for experiment 2: random start offsets

Written 2026-11-19 (10:42 AM), BEFORE running experiment 2. Not to be edited afterward.

Note on origin: these predictions are Claude's baseline guesses; Thomas adopted them
(or replace any line with your own gut call, and say so here).

Background: in experiment 1 no encoding extrapolated on the counting tasks, and prime\_clock
scored well below chance on pos\_mod7 beyond position 64. Hypothesis being tested: the clocks fail
because phases of the longest clock (period 108) were never seen in training (positions 0-63 only).
Experiment 2 trains on rows that start at a random offset in \[0,108], so every clock phase is seen.
Evaluation is unchanged (rows start at position 0).

H4 (the key test): with offsets, prime\_clock scores at least 0.90 beyond position 64 on pos\_mod7.
Reason: its period-28 clock contains the mod-7 pattern exactly, and every phase is now seen.
If this is FALSE, the "unseen phases" explanation is wrong or incomplete.
Expectation: true.

H5: sin\_lin and random\_clock do NOT solve pos\_mod7 beyond position 64 (their periods do not
line up with 7). Expectation: true.

H6: on periodic\_copy, rope is still the best encoding beyond position 64, and prime\_clock does not
beat it. Expectation: true.

H7: running\_mod7 and running\_parity stay at chance beyond position 64 for every encoding.
Expectation: true (offsets should not change a rule that depends on counting, not position).

Decision rule: a difference counts only if it is larger than the spread (std) across seeds.
Use --seeds 5 for this experiment.

Run (about 30 minutes on CPU; these two tasks are the informative ones):
python pe\_experiment.py --task pos\_mod7,periodic\_copy --pe all --seeds 5 --steps 2000 --offset-max 108 --out results\_offset.csv


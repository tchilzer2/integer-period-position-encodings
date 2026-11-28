# Predictions for Experiment 8: absolute-phase tasks

Save as predictions_8.md, put the date and time below, and do not edit it afterward.

Date/time written: ______________

Disclosure: Claude ran a quick check (1 seed, 500 steps) to make sure the code works, and saw it before writing these guesses. It showed prime_clock well above chance on abs28 and near chance on abs84. Treat my guesses as informed by that, and treat the full run (5 seeds, 2000 steps) as the real test. Thomas, change any guess before you run.

## What this tests
Tasks where the answer depends on absolute position counted from the start (a square wave of a given cycle length), with random tokens, so only position knowledge can solve them. Training sees positions 0 to 63. Testing goes to 256. Chance is about .50. Relative methods (ALiBi, and to a degree RoPE) cannot read absolute position directly.

- abs28: cycle of 28 (a period inside prime_clock)
- abs84: cycle of 84 (needs the 28 and 6 clocks combined)
- abs11: cycle of 11 (no matching clock; a control)

## What a result would mean
- Clocks win abs84: the clock set extrapolates absolute-phase tasks that relative methods cannot, and the set's combination does real work. That is a defined niche.
- Clocks win abs28 only: expected, since a matching clock hands the model the answer. Not a strong result by itself.
- Clocks do not beat chance past position 64 anywhere: the niche is not shown for this setup, and we close the AI side cleanly.

Decision rule: a difference counts only if it is larger than the larger std.

## Hypotheses (accuracy at length 256)
- H29: on abs28, prime_clock scores .90 or higher, and is above sinusoidal, learned, rope, alibi and nope by more than the larger std.
- H30: on abs84, prime_clock scores below .80 (combining clocks is harder than reading one).
- H31: on abs11, every encoding scores .70 or lower.
- H32: learned scores about .50 beyond position 63 on all three tasks (it never saw those positions).
- H33: alibi and nope score near chance (.55 or lower) on all three tasks.

## Commands (pe_phase.py, pe_alibi.py and pe_experiment.py in the same folder; about 21 min each)
python pe_phase.py --task abs84 --pe prime_clock,sin_lin,sinusoidal,learned,rope,alibi,nope --seeds 5 --steps 2000 --out results_exp8_abs84.csv

python pe_phase.py --task abs28 --pe prime_clock,sin_lin,sinusoidal,learned,rope,alibi,nope --seeds 5 --steps 2000 --out results_exp8_abs28.csv

python pe_phase.py --task abs11 --pe prime_clock,sin_lin,sinusoidal,learned,rope,alibi,nope --seeds 5 --steps 2000 --out results_exp8_abs11.csv

Do not add --offset-max to these. Paste what each prints.

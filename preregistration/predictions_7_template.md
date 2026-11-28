# Predictions for Experiment 7: ALiBi and a larger model

Save as predictions_7.md, put the date and time below, and do not edit it afterward.

Date/time written: ______________

These are Claude's baseline guesses. Thomas, change any of them first if you disagree.

## What this tests
Two gaps a reader of the clock results would point to:
1. ALiBi, a standard method built for sequences longer than training, was never in the comparison.
2. All results so far are from a tiny model (about 100,000 parameters, 2 layers). Does the effect survive a bigger one (about 800,000 parameters, 4 layers, wider)?

## Honest expectation to hold in mind
ALiBi may do very well on these copy tasks. The copy task only needs "look back k places," which is a relative-distance job, and ALiBi is built around relative distance. If ALiBi ties or beats prime_clock, that is a real and useful result: it would say the clocks are not better than the best standard method on this task, and the place to look for their value would be tasks where absolute position or phase matters (which relative methods cannot do). It would not mean the earlier results were wrong.

Decision rule: a difference counts only if it is larger than the larger std.

## Hypotheses (accuracy at length 256, periodic_copy_coprime)
- H25 (small model): ALiBi scores .90 or higher. About even odds that it ties or beats prime_clock (.945).
- H26 (large model): prime_clock stays above sinusoidal and sin_lin by more than the larger std.
- H27 (both sizes): rope is the lowest of the standard encodings at length 256.
- H28 (large model): ALiBi is within the larger std of prime_clock.

## Commands (pe_alibi.py and pe_experiment.py in the same folder)
Part A, small model, both copy tasks (about 8 min):
python pe_alibi.py --task periodic_copy,periodic_copy_coprime --pe alibi --seeds 5 --steps 2000 --offset-max 108 --out results_exp7a.csv

For comparison, the earlier small-model numbers at length 256 (same seeds) are:
  periodic_copy: sinusoidal .912, sin_lin .922, prime_clock .950
  periodic_copy_coprime: sinusoidal .803, sin_lin .849, prime_clock .945

Part B, larger model, coprime task (about 60 min):
python pe_alibi.py --task periodic_copy_coprime --pe alibi,sinusoidal,sin_lin,rope,prime_clock --seeds 5 --steps 2000 --d 128 --layers 4 --offset-max 108 --out results_exp7b.csv

Paste whatever the run prints. Each line stands alone, nothing after the command.

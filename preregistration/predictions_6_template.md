# Predictions for Experiment 6: which periods in prime\_clock do the work

Save as predictions\_6.md, put the date and time below, and do not edit it afterward.

Date/time written: \_\_\_11/21/2026 11:01 AM\_\_\_\_\_\_\_\_\_\_\_

These are Claude's baseline guesses. Thomas, change any of them first if you disagree.

## What this tests

The six-period set 6, 18, 108, 16, 28, 60 (from the primes 7, 19, 109, 17, 29, 61) scored .945 on periodic\_copy\_coprime at length 256, against .803 for sinusoidal and .756 for the seven-plane node's periods. Which of the six matter?

* Part A: the full set, the set with ONE period dropped (6 versions), and the full set plus one extra long period (96 or 378).
* Part B: each period ON ITS OWN (6 versions).

## How to read the outcomes

* One period carries it: dropping it ruins the score and it does well alone.
* The set works as a whole: dropping any one changes little, and each alone is weak. Then the combination of cycles is the thing, not any one number.
* Each piece matters a little: every drop costs something.

Decision rule: a difference counts only if it is larger than the larger std.

## Hypotheses (accuracy at length 256, periodic\_copy\_coprime)

* H21: no single drop moves the score by more than the larger std (the set works as a whole).
* H22: every period on its own scores below .85 (none carries it alone).
* H23: adding 378 lowers the score beyond the std; adding 96 does not.
* H24: dropping 108, the longest period, does not hurt.

## Commands (pe\_periods.py and pe\_experiment.py in the same folder)

Part A (about 30 min):
python pe\_periods.py --task periodic\_copy\_coprime --pe p\_full,p\_drop6,p\_drop18,p\_drop108,p\_drop16,p\_drop28,p\_drop60,p\_add96,p\_add378 --seeds 5 --steps 2000 --offset-max 108 --out results\_exp6a.csv

Part B (about 20 min):
python pe\_periods.py --task periodic\_copy\_coprime --pe p\_only6,p\_only18,p\_only108,p\_only16,p\_only28,p\_only60 --seeds 5 --steps 2000 --offset-max 108 --out results\_exp6b.csv

Reports afterward (run each as its own line, nothing after it):
python pe\_periods.py --summarize results\_exp6a.csv
python pe\_periods.py --summarize results\_exp6b.csv


# Predictions for Experiment 5: nodes as position features

Save as predictions\_5.md, put the date and time below, and do not edit it afterward.

Date/time written: \_\_\_\_11/20/2026 11:50 PM\_\_\_\_\_\_\_\_\_\_

These are Claude's baseline guesses. Thomas, change any of them first if you disagree.

## What this tests

Whether a node's per-plane signals (not a Hit / Hit class 0 / Hit class 1) help a tiny transformer, compared with:

* clocks built from the same planes (clockK)
* the same signals shuffled (randbitsK: same Hit density, structure destroyed)
* the same construction on ordinary primes (ordinaryK)
* standard sinusoidal
K = 7, 11, 14 (the 7-based ladder). Explorer-nine is deliberately not used.

"Useful" (Thomas's definition): predicts better than standards, or learns in fewer steps, or costs less. Measured as accuracy beyond the training length, accuracy after short training (500 steps), parameters and seconds per run.

Decision rule: a difference counts only if it is larger than the larger std.

## Hypotheses (accuracy at length 256 unless stated)

* H16 (plumbing): on hit17, node7\_bits is at least as good as clock7 and sinusoidal. A quick one-seed check already pointed this way, so a miss here would mean a problem to look into.
* H17: on periodic\_copy\_coprime, node7\_both is within the larger std of clock7 (the node bits add nothing beyond the clock).
* H18: randbits7 and ordinary7 score below node7\_bits on hit17, and below clock7 on periodic\_copy\_coprime.
* H19: 11-plane and 14-plane nodes are within the larger std of the 7-plane node (more planes give no extra benefit at these lengths).
* H20: after 500 steps, node7\_bits and node7\_both are not ahead of clock7 (no faster learning).

## Commands (files: pe\_experiment.py and pe\_nodes.py in the same folder)

Part A, copy task, 7-plane node and controls (about 25 min):
python pe\_nodes.py --task periodic\_copy\_coprime --pe clock7,node7\_bits,node7\_both,randbits7,ordinary7,sinusoidal,prime\_clock --seeds 5 --steps 2000 --offset-max 108 --out results\_exp5a.csv

Part B, size ladder (about 25 min):
python pe\_nodes.py --task periodic\_copy\_coprime --pe clock11,node11\_bits,node11\_both,clock14,node14\_bits,node14\_both --seeds 5 --steps 2000 --offset-max 108 --out results\_exp5b.csv

Part C, plumbing task (about 12 min):
python pe\_nodes.py --task hit17 --pe node7\_bits,node7\_both,clock7,randbits7,ordinary7,sinusoidal --seeds 3 --steps 2000 --offset-max 108 --out results\_exp5c.csv

Part D, learning speed (about 5 min):
python pe\_nodes.py --task periodic\_copy\_coprime --pe clock7,node7\_bits,node7\_both,sinusoidal --seeds 5 --steps 500 --offset-max 108 --out results\_exp5d.csv

Reports afterward:
python pe\_experiment.py --summarize results\_exp5a.csv
(same for 5b, 5c, 5d)


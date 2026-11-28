\# Predictions for the positional-encoding experiment

Written 2026-11-19, before running the full experiment. Not to be edited afterward.



Note on origin: these predictions are Claude's baseline guesses. Thomas had no

independent prediction and adopted them. Recording that honestly.



H1: On the periodic\_copy and running\_mod7 tasks, prime\_clock beats sinusoidal

&#x20;   and sin\_lin at lengths 128 and 256 by more than the spread across seeds.

&#x20;   Expectation: probably true on periodic\_copy; unsure on running\_mod7.



H2: prime\_clock does NOT beat random\_clock (the specific primes do not matter).

&#x20;   Expectation: true (they tie).



H3: On real text, no encoding shows a gain.

&#x20;   Expectation: true.



Decision rule: a difference counts only if it is larger than the spread

(standard deviation) across seeds. Three seeds is the minimum.


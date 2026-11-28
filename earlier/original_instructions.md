# Two small experiments

Files: `rounding_test.py` (an evening) and `pe_experiment.py` (a few weeks, part-time).

## 1. Rounding test (already run once)

    python rounding_test.py

Result on 200,000 random tails: snapping to a reptend grid k/p is *identical* in error to an ideal uniform
quantizer with p+1 levels (that is all k/p is: evenly spaced points). At equal information it matches ordinary
decimal rounding to within a few percent (from two digits up; at one digit the grid has 8 levels versus 11).
The proposal "use 1/7 for a tail of up to 6 digits" has 8 levels (about 3 bits) versus about 20 bits for six
digits, so its error is over 100,000 times larger. Only 8 of the
1,000,000 possible six-digit tails are exactly k/7 patterns.

To test your own rule, edit `custom_rule()`, set `USE_CUSTOM = True`, and set `CUSTOM_LEVELS`. If your rule's
error is not clearly below the "ideal uniform, same levels" line, it is not more accurate than ordinary rounding.

## 2. Positional-encoding experiment

Setup
- Install PyTorch. On AMD, follow AMD's current "Install PyTorch for Radeon" page for your OS and check
  `python -c "import torch; print(torch.cuda.is_available())"` prints True (ROCm still says "cuda").
  Use only the RX 9060 XT. If it does not work, the script falls back to CPU.
- `python pe_experiment.py --smoke` first (about 1 minute on CPU).

Full run

    python pe_experiment.py --task all --pe all --seeds 3 --steps 2000 --out results.csv
    python pe_experiment.py --summarize results.csv

Timing: on a 2-core CPU a 2,000-step run takes roughly 75 seconds (extrapolated from the 150-step smoke test),
so 84 runs is under two hours there. A GPU should be faster, but check.

### Write these down BEFORE you run (pre-registration)

Edit, date, and keep a copy of this section. Do not change it after seeing results.

- H1: `prime_clock` beats `sinusoidal` and `sin_lin` on `periodic_copy` and `running_mod7` at lengths 128 and 256
  by more than the seed-to-seed spread.
- H2: `prime_clock` is NOT better than `random_clock` (your specific periods do not matter). Run several random
  draws: change the seed offset in `get_periods` and repeat.
- H3: no encoding shows a gain on real text (run a small text set last).
- Decision rule: a difference counts only if it exceeds the std across seeds (3 seeds is the minimum; use 5 for
  anything you plan to publish).

### How to report
Report every cell of the table, including losses. Say which tasks were chosen to favour clocks (`pos_mod7`).
Keep the CSV and the code version with the write-up, like the evidence archive.

### Known limits (so nobody over-reads results)
- Tiny model (about 100k parameters), synthetic tasks, length-64 training. Results do not transfer to large
  language models without more work.
- Learned-table positions beyond 64 are untrained by design.
- Smoke-test numbers (150 steps) mean nothing; only full runs count.

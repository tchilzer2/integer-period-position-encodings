# Reproducing every published table

Everything here runs on an ordinary CPU, and no GPU is needed. The published numbers were produced with Python 3.14.3 and
PyTorch 2.15.0 (CPU build) on Windows 11, on an 8-core desktop CPU. Other recent versions should give the same
conclusions. Exact numbers can differ slightly between PyTorch versions and machines.

## Setup

```
git clone https://github.com/tchilzer2/integer-period-position-encodings
cd integer-period-position-encodings/code
python -m venv venv
venv/bin/pip install torch          # Windows: venv\Scripts\pip install torch
```

Run every command below from `code/`. `run_parallel.py` runs one process per (task, encoding, seed). It skips
jobs that already finished, so you can stop it and start it again, and it merges everything into the `--out`
CSV. Set `--workers` to about (physical cores − 1) and keep `--threads 2`. Arguments after `--` are passed to the
experiment script unchanged.

To print the tables in `RESULTS.md` (mean ± std over seeds) from any results file:

```
python summarize_v2.py results_exp11.csv
```

## Experiments 11–13 (the final round; tables in RESULTS.md)

| experiment | command | runs | time on 8 cores |
|---|---|---|---|
| 11 absolute phase with random offsets | `python run_parallel.py --script pe_exp11.py --tasks abs84_off,gated_copy_off --pes alibi,nope,rope,sinusoidal,learned,sin_lin,prime_clock,random_clock,sinlin_alibi,clock_alibi,clock_lap,clock_lap_rand --seeds 5 --out results_exp11.csv -- --steps 2000 --offset-max 108` | 120 | about 1.5 h |
| 11b gating-cycle controls | `python run_parallel.py --script pe_exp11b.py --tasks gated_c20,gated_c22 --pes alibi,sinlin_alibi,clock_alibi,randclock_alibi,smoothclock_alibi,clock_lap --seeds 5 --out results_exp11b.csv -- --steps 2000 --offset-max 108` | 60 | about 35 min |
| 11b cycle-28 controls | `python run_parallel.py --script pe_exp11b.py --tasks gated_copy_off --pes randclock_alibi,smoothclock_alibi --seeds 5 --out results_exp11b_c28.csv -- --steps 2000 --offset-max 108` | 10 | about 6 min |
| 12 rotary, copy tasks | `python run_parallel.py --script pe_exp12.py --tasks periodic_copy,periodic_copy_coprime --pes rope,rope_res,rope_geo6,rope_geo6_int,rope_prime,rope_smooth,rope_randint --seeds 5 --out results_exp12.csv -- --steps 2000` | 70 | about 35 min |
| 12 rotary, text | `python run_parallel.py --script pe_exp12_text.py --tasks text --pes rope,rope_res,rope_geo6,rope_geo6_int,rope_prime,rope_smooth,rope_randint,nope --seeds 3 --out results_exp12_text.csv -- --steps 3000` | 24 | about 20 min |
| 12b rotary, absolute phase | `python run_parallel.py --script pe_exp12.py --tasks abs84_off,gated_copy_off --pes rope,rope_res,rope_geo6_int,rope_prime,rope_smooth,rope_randint --seeds 5 --out results_exp12b.csv -- --steps 2000` | 60 | about 35 min |
| 13 modular arithmetic, 30% train | `python run_parallel.py --script pe_exp13.py --tasks mod_mul,mod_add --pes learned,value_clock,dlog10_clock,dlog6_clock,perm_clock --seeds 5 --out results_exp13_frac30.csv -- --steps 6000 --frac 0.3` | 50 | about 10 min |
| 13 modular arithmetic, 10% train | same with `--frac 0.1 --out results_exp13_frac10.csv` | 50 | about 10 min |

Seeds are 0–4 (0–2 for text), and random period and wavelength sets are drawn from fixed per-seed generators. A rerun should
therefore reproduce the same configurations, so differences come only from floating-point non-determinism.

Experiment 12b runs without `--offset-max`, which defaults to 0, by design. It tests whether rotary wavelengths
carry absolute phase with no help from offsets.

## Experiments 1–10 (earlier round)

Each `preregistration/predictions_N_template.md` has a "Commands" section with the exact commands used, and the
matching CSV is in `results/`. Experiments 1–4 used `pe_experiment.py`, and some early CSVs came from the earlier
script versions kept in `code/history/`.

## What counts as a replication

Use the decision rule fixed before the runs: a difference counts only if it exceeds the larger of the two
standard deviations across seeds. If your rerun gives a different conclusion on any row, please open an issue with
your CSV. Disagreements will be recorded in RESULTS.md with credit.

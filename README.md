# Integer-period position encodings: pre-registered small-scale benchmarks

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24639102.svg)](https://doi.org/10.5281/zenodo.24639102)

**Thomas Michael Chilzer Jr.**, independent researcher · tchilzer2@gmail.com · November 2026 · not peer reviewed

This repository tests one idea from a piece of elementary number theory
([full-reptend-node-constraints](https://github.com/tchilzer2/full-reptend-node-constraints)) in transformers.
The idea: periodic signals with **integer** periods, composed the way the Chinese remainder theorem composes
residues, and the orbit of a primitive root (the decimal expansion of 1/p), are useful coordinates for position
and for modular arithmetic. Every experiment's predictions were written down before it ran, and every
cell is reported, including the predictions that failed (9 of 23 in the final round).

Scale warning up front: tiny models (about 100k parameters, 2 layers, d = 64), synthetic tasks plus one small
character-level text, CPU only. Nothing here is shown to transfer to large language models.

## What held up

**1. The primitive-root orbit coordinate makes modular multiplication learnable from few examples.**
Encoding each residue mod 109 by its position t in the orbit 10^t mod 109, using the same sin/cos format as
every other encoding, an MLP trained on 30% of all pairs gets **.91 test accuracy** on unseen products. The
learned embedding gets .02. A control with the same format but a random bijection gets .00. For addition the
pattern reverses exactly: the value coordinate gets .86 and the orbit coordinate gets .00. Base 10 and base 6
(another primitive root) aren't separated, so base 10 isn't special to the network. This is an inductive-bias
demonstration, as framed before the run: the coordinate turns multiplication into addition. The learned
baseline didn't grok within 6,000 steps, so the claim is earlier generalization, not impossibility.
(Experiment 13.)

| test accuracy on unseen pairs, 30% train, 5 seeds | learned | value clock | orbit (base 10) | orbit (base 6) | random-bijection control |
|---|---|---|---|---|---|
| a·b mod 109 | .024±.011 | .003±.001 | **.905±.037** | **.934±.017** | .004±.000 |
| a+b mod 109 | .005±.002 | **.856±.042** | .004±.000 | .004±.000 | .004±.000 |

**2. A few integer rotary wavelengths plus unrotated pairs extrapolate further than standard RoPE.**
The variant uses wavelengths 6, 16, 18, 28, 60, 108 plus 2 unrotated pairs in a 16-dim head. At 16× the training
length it beats standard RoPE and Resonance RoPE on both synthetic copy tasks (.598 vs .526 / .474; .635 vs
.525 / .501), with the lowest seed variance of any 6-wavelength variant. On text, far beyond the training length,
it has lower loss than standard and Resonance RoPE. The limits: other 6-wavelength integer sets (random divisors
of 15,120, random integers) are **not separated** from it on copy tasks. Standard RoPE is as good or better near
the training length. And on text, **NoPE beats every rotary variant beyond 2× the training length**. This is a comparison within RoPE-style encodings, not against the best
available: ALiBi solves these copy tasks almost perfectly (.999 at 4× the training length, experiment 7).
(Experiment 12.)

**3. Integer clocks at the input, plus a "lap-count" distance in attention, solve a task neither part solves.**
The task: copy the token 7 back or 3 back depending on the absolute-position phase. Trained at length 64 with
random start offsets, the hybrid keeps **.91 accuracy at 8× the training length**. ALiBi alone can't fit the
task (.45), and clocks alone decay to .53. The lap distance (slope·P·⌊d/P⌋) beat plain ALiBi distance on all
three gating cycles tested, separated at 512. The limit, found by the pre-registered control (experiment 11b):
the strong result holds for gating cycles 28 and 22 (.91, .80 at 512) but **not** for cycle 20 (.58). My
pre-registered explanation for which cycles work predicted the wrong pattern, so I have no explanation yet.
(Experiments 11, 11b.)

## What didn't

- No encoding tested, additive or rotary, extrapolates a pure absolute-phase rule (a square wave of period 84) past the
  positions training covered (experiments 8, 9, 11, 12b).
- Node-constraint bits from the number theory, used as position features on a copy task, were useless (.49 at
  4× the training length; random bits .50). They helped only on a task defined by the node signal itself
  (experiment 5).
- Rotary wavelengths don't carry absolute phase (experiment 12b): every variant is at the base rate.
- On the relative copy tasks, nothing here beats ALiBi (experiment 7).
- With training positions confined to 0–63, the clock + distance hybrid scored only .29 on the gated task at 4× the
  training length, below ALiBi's .41 (experiment 9). Every gain above needed random start offsets
  (Ruoss et al. 2023).

## Help wanted: the test this needs next

The decisive next step is a GPU test in a real language model (25-125M parameters, long-document text), which
the author can't run. The full protocol, variants and the expectation written in advance are in
**[OPEN_EXPERIMENTS.md](OPEN_EXPERIMENTS.md)**, together with three smaller open problems that run on a laptop.
Results are welcome in either direction and will be credited here.

## Full record

- paper/integer-period-position-encodings.pdf: a 4-page write-up of the results (source: paper/paper.html).

- `RESULTS.md`: every table for experiments 11–13, each prediction marked hit or miss, and the deviations from plan.
- `preregistration/`: the prediction files, dated. Experiments 2–10 (`predictions_N_template.md`) were planned with
  Claude Sonnet. Experiments 11–13 (`predictions_11_12_13.md`) were planned with Claude Opus; its addenda A and B
  were written after partial results and say exactly what had been seen.
- `results/`: every raw CSV (experiments 11–13 are also on Hugging Face as
  [LightSoldier7/integer-period-pe-benchmarks](https://huggingface.co/datasets/LightSoldier7/integer-period-pe-benchmarks)) (one row per task × encoding × seed × test length) and the run logs.
- `code/`: everything needed to rerun. `code/history/`: earlier versions of the scripts, recovered and kept
  because some earlier CSVs were produced by them.
- `earlier/`: the first two result printouts and the original instructions, kept as they were.

## Reproduce

Every published table can be regenerated on an ordinary CPU. **[REPRODUCE.md](REPRODUCE.md)** has the
environment, the exact command for each experiment, run counts and run times. In short, from `code/`:

```
python run_parallel.py --script pe_exp13.py --tasks mod_mul,mod_add --pes learned,value_clock,dlog10_clock,dlog6_clock,perm_clock --seeds 5 --out results_exp13_frac30.csv -- --steps 6000 --frac 0.3
python summarize_v2.py results_exp13_frac30.csv
```

## Setup common to the sequence experiments

Decoder-only transformer, 2 layers, 4 heads, d = 64, trained on length-64 sequences (vocabulary 10, AdamW, 2,000
steps), evaluated at 64–1024. Accuracy is reported on positions beyond 64. Five seeds. Decision rule, fixed in
advance: a difference counts only if it exceeds the larger standard deviation across seeds.

## Prior work this builds on or overlaps with

- Rotary embeddings: Su et al., *RoFormer* (2021), arXiv:2104.09864.
- Integer-rounded rotary wavelengths: Wang et al., *Resonance RoPE* (ACL Findings 2024), arXiv:2403.00071. Our
  rope_res is a direct implementation, and integer wavelengths are their idea. Our result differs in using a few
  short integer periods plus unrotated pairs; in our setting rounding standard wavelengths did not help.
- Unrotated / low-frequency-removed pairs: Barbero et al., *Round and Round We Go! What makes Rotary Positional
  Encodings useful?* (2024), arXiv:2410.06205.
- Distance biases: Press et al., *ALiBi* (ICLR 2022), arXiv:2108.12409. No position encoding: Kazemnejad et al.
  (NeurIPS 2023), arXiv:2305.19466.
- Random start offsets for phase coverage: Ruoss et al., *Randomized Positional Encodings* (ACL 2023),
  arXiv:2305.16843.
- Modular arithmetic and learned Fourier / group representations: Power et al., *Grokking* (2022),
  arXiv:2201.02177; Nanda et al. (ICLR 2023), arXiv:2301.05217; Chughtai, Chan, Nanda (ICML 2023),
  arXiv:2302.03025. Networks are known to discover such representations. Experiment 13 shows the effect of
  supplying the orbit coordinate directly, with a matched control.

Corrections and pointers to closer prior work are welcome.

## Open questions

- Why the hybrid extrapolates for gating cycles 22 and 28 but not 20.
- Whether divisor-rich wavelength sets (the plane periods, divisors of 15,120) have a real advantage on text at
  larger scale. Here they were the best rotary variants far out, but with 3 seeds and NoPE ahead.
- Orbit coordinates for other operations whose structure is cyclic-group multiplication.

## AI assistance

Anthropic's Claude did most of the engineering: Claude Sonnet for experiments 1–10, and Claude Opus for experiments
11–13, their predictions, analysis and this write-up. Every prediction was written by Claude at the author's
request, before the corresponding run. The underlying mathematics (planes, nodes, the orbit coordinate, the
period set) and the direction of the work are the author's. Independent replication is invited. The
code runs on a laptop.

## Citation

```
Chilzer, T. M., Jr. (2026). Integer-period position encodings: pre-registered small-scale benchmarks.
https://github.com/tchilzer2/integer-period-position-encodings
```

License: text and results CC BY 4.0; code MIT (see `LICENSE`).

## Home

The home of this work is the **Chilzer Quantum Lab** at <https://quantum.chilzer.com>: every part of the lab, the Library of DOIs, the Chilzer QPU Doctor and the Board. Also: <https://chilzer.com> · Hugging Face <https://huggingface.co/LightSoldier7> · GitHub <https://github.com/tchilzer2>

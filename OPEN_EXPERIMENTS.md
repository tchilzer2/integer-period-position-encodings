# Open experiments: help wanted

These are the experiments that would settle what the small-scale results mean. The author has no GPU budget, so
the first one is the most useful thing an outside group could contribute. Results are welcome either way, and a
clean negative result is as useful as a positive one. Open an issue or email tchilzer2@gmail.com, and
results will be added to this repository with full credit (or link to your own write-up if you prefer).

Please keep the protocol that makes the existing results trustworthy:
- Write your predictions down before you run (a dated file or a GitHub issue is enough).
- Use at least 3 seeds.
- Apply the rule that a difference counts only if it exceeds the larger standard deviation across seeds.
- Report every cell.

---

## 1. GPU: do integer rotary wavelengths and the lap-count bias help a real language model? (most wanted)

**Why.** At 100k parameters, six short integer wavelengths plus unrotated pairs extrapolated further than standard
RoPE and Resonance RoPE on copy tasks, and lost less loss far out on text. But NoPE was better still on text, so
the question is open. Only a realistic model can answer it.

**Model and data (suggested).** A decoder-only LM of 25–125M parameters (for example 8–12 layers, d = 512–768,
head size 64) trained on a public long-document corpus (PG-19, or a FineWeb-Edu sample) at context 512. Evaluate
next-token loss in position buckets 0–511, 512–1023, 1024–2047 and 2048–4095, with no fine-tuning at the longer
lengths. About 1–2B training tokens per run should be enough to see differences. That is roughly a few GPU-hours
per run on one modern GPU.

**Variants (same model and data, position encoding only changes):**

| name | description |
|---|---|
| rope | standard RoPE, base 10000 |
| rope_res | Resonance RoPE (wavelengths rounded to integers), Wang et al. 2024 |
| rope_int | integer wavelengths from the divisors of 15,120 (the joint period of 6, 16, 18, 28, 60, 108), log-spaced, on 3/4 of the pairs; the remaining 1/4 of the pairs unrotated |
| rope_int_rand | same layout with random integers in the same range (redrawn per seed) |
| rope_geo_unrot | same layout with non-integer geometric wavelengths (separates "integer" from "unrotated pairs") |
| nope | no position encoding |
| alibi | ALiBi, Press et al. 2022 |
| alibi_lap | ALiBi with the lap-count staircase −s·P·⌊d/P⌋ in place of −s·d, one lap period P per head from {6, 18, 28, 108, …} |

`code/pe_exp12.py` (`wavelengths()` and `apply_rope_w()`) and `code/pe_hybrid.py` (`LapBlock`) show the
exact small-scale implementations. Porting them to a larger model is a few lines each.

**Key comparisons.** rope_int vs rope and rope_res far from the training length; rope_int vs rope_int_rand (does
the divisor structure matter?); rope_int vs rope_geo_unrot (does integer-ness matter, or only the unrotated
pairs?); alibi_lap vs alibi; and everything vs nope.

**Expectation, stated in advance (written by Claude, like the other predictions here).** Most likely, rope_int beats standard RoPE far out but does not
beat NoPE or ALiBi, and alibi_lap ties with ALiBi on text. Being wrong in either direction is informative.

---

## 2. CPU: why does the clock + lap hybrid work for gating cycles 22 and 28 but not 20?

**Why.** Experiment 11b's pre-registered explanation predicted the reverse of what happened. This runs on any
laptop.

**Suggested run.** Generalize `pe_exp11b.py`'s `CYCLES` to every cycle from 12 to 40. Run clock_alibi and
clock_lap with 5 seeds, `--steps 2000 --offset-max 108`, and test at 512. (If you vary `--offset-max`, also
raise the test length so that it stays well beyond the largest training position; otherwise the test is
in-range and shows nothing about extrapolation.) Plot accuracy at 512 against the cycle, and mark which cycles divide a clock period or the lcm of
pairs of clock periods.

---

## 3. CPU: does the learned embedding catch up on modular multiplication with a longer budget?

**Why.** In experiment 13 no run reached .99 within 6,000 steps, and the learned baseline did not grok, so the
current claim is earlier generalization only.

**Suggested run.** `pe_exp13.py` with `--steps 50000` for learned, dlog10_clock and perm_clock at `--frac 0.3`,
5 seeds. Record steps to .99 from `curve_every50`. Then try other full-reptend primes (for example 113 or 131;
`dlog_table` checks that the base is a primitive root). Also try a prime where 10 is not a primitive root, using
any primitive root, to confirm that base 10 is irrelevant.

---

## 4. Theory: what exactly does the lap-count staircase buy?

The staircase −s·P·⌊d/P⌋ is flat within each lap of P tokens, so attention cannot tell distances inside a lap
apart. Yet it beat plain ALiBi distance in every case tested here. A short analysis of why, or a task where it
provably loses, would be welcome.

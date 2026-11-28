# Pre-registered predictions: experiments 11, 12, 13

Written 2026-11-28 11:19 (-05:00), BEFORE any code for these experiments existed and before any run.
Author of the predictions: Claude (Opus 5.5), at Thomas's request. Thomas did not supply independent guesses.
Not to be edited after results are seen. Any later deviation from this plan is listed in the results file.

Decision rule (unchanged from experiments 1-10): a difference counts only if it exceeds the larger of the two
standard deviations across seeds (5 seeds unless stated). Smaller differences are "not separated".

## Experiment 11: absolute-phase tasks, now with phase-coverage training (the fix experiment 2 established)

Why: experiments 8-10 trained on positions 0-63 only, the condition experiment 2 showed breaks clocks. Here every
training row starts at a random offset in [0,108] and the label is defined on the true absolute position (offset
included). Evaluation starts at position 0, lengths 64, 128, 256, 512. Offsets are applied to every encoding.

Tasks: abs84_off (square wave of cycle 84 on absolute position; tokens are noise; chance ~ .50)
       gated_copy_off (copy the token 7 back if (pos mod 28) < 14, else 3 back; chance ~ .10)
Encodings: alibi, nope, rope, sinusoidal, learned, sin_lin, prime_clock, random_clock,
           sinlin_alibi (new control: non-integer clocks + ALiBi), clock_alibi, clock_lap, clock_lap_rand.

- H46: abs84_off, prime_clock: >= .90 at length 128, but BELOW .85 at 256 (positions past 172 create clock-phase
       combinations never seen in training; the shared linear layer mixes the clocks).
- H47: alibi and nope stay <= .60 on abs84_off beyond 64 (no absolute phase available to them).
- H48: gated_copy_off at 128: clock_alibi and clock_lap >= .90 and above alibi by more than the larger std.
- H49: gated_copy_off at 256: clock_alibi beats sinlin_alibi (integer periods matter, not just "any clock").
- H50: clock_lap and clock_alibi are not separated (lap-count shape adds nothing beyond plain distance).
- H51: clock_lap_rand is below clock_lap at 128 on gated_copy_off (the rule needs pos mod 28; random periods rarely
       contain it).

## Experiment 12: integer-period clocks INSIDE attention (rotary form), compared with Resonance RoPE

Why: in rotary form the attention score is a sum of independent per-period terms, so unseen combinations of clock
phases cannot arise. Head size 16 = 8 rotary pairs. Variants:
  rope            standard RoPE, base 10000, 8 pairs
  rope_res        Resonance RoPE (Wang et al. 2024): standard wavelengths rounded to integers, 8 pairs
  rope_geo6       6 geometric non-integer wavelengths 4..256 (same as sin_lin) + 2 unrotated pairs
  rope_geo6_int   the same 6 rounded to integers + 2 unrotated pairs
  rope_prime      wavelengths 6,16,18,28,60,108 (Thomas's plane periods) + 2 unrotated pairs
  rope_smooth     6 random divisors of 15,120 in 5..120 (per seed) + 2 unrotated pairs
  rope_randint    6 random integers in 5..120 (per seed) + 2 unrotated pairs
Tasks: periodic_copy, periodic_copy_coprime; no offsets (rotary is relative); lengths 64, 128, 256, 512, 1024.
Plus real text (opticks.txt, character level, 3 seeds, 3000 steps), loss on positions 0-63, 64-127, 128-255, 256-511.

- H52: coprime copy at 1024: rope_prime beats rope by more than the larger std.
- H53: coprime copy at 1024: rope_prime is at least not separated from rope_res (ties or wins).
- H54: rope_geo6_int beats rope_geo6 at 1024 on at least one copy task (Resonance's integer-wavelength claim replicates).
- H55 (key test of the factorization explanation): in rotary form rope_smooth and rope_randint are NOT separated
       at 512 and 1024 on either copy task. (In the additive form of experiments 3-4, smooth beat random by a lot.
       If that gap disappears here, the earlier advantage of divisibility structure came from phase-combination
       coverage, which the rotary form removes.)
- H56: text, positions 256-511: rope_prime has lower loss than rope. Low confidence.

## Experiment 13: modular multiplication, where the full-reptend property is mathematically required

p = 109 (full reptend: 10 has order 108 mod 109). Inputs a, b in 1..108; label a*b mod 109 (task mod_mul), or
a+b mod 109 on 0..108 (task mod_add, the reverse check). Model: embed a and b, concatenate, MLP (one hidden layer,
256 units), full-batch AdamW, weight decay 1.0, up to 6,000 steps, 5 seeds, train fraction 0.3 and 0.1 of all pairs.
Embeddings (all clocks use 8 harmonics + a learned linear map, so they have identical size):
  learned        ordinary learned token embedding (the grokking baseline)
  value_clock    sin/cos of 2*pi*k*a/p                  (additive structure)
  dlog10_clock   sin/cos of 2*pi*k*t/(p-1), 10^t = a mod p  (decimal orbit position: Thomas's plane coordinate)
  dlog6_clock    same with generator 6 (smallest primitive root mod 109)
  perm_clock     same format, t = a random bijection of the residues (no algebraic meaning; control)
Measures: steps until test accuracy >= .99 (checked every 50 steps), final test accuracy.

- H57: mod_mul, frac .3: dlog10_clock reaches .99 at least 5x faster than learned; perm_clock is slower than learned
       or never reaches .99.
- H58: dlog10_clock and dlog6_clock are not separated (base 10 is not special to the network; any generator works).
- H59: mod_add: value_clock is fastest; dlog10_clock is slower than learned.
- H60: mod_mul, frac .1: learned does not reach .99 within the budget in most seeds; dlog10_clock does in all seeds.

Honest framing written in advance: experiment 13 hands the network a coordinate in which multiplication becomes
addition. A win is a demonstration of a correct inductive bias, not a discovery that the network could not make.
The research value, if any, is in showing which coordinate does it and that the control with identical format fails.

## Addendum A (written 2026-11-28 12:02 -05:00): experiment 12b, added after seeing partial experiment 11 results

Disclosure: written after seeing the completed abs84_off rows of experiment 11 (additive clocks with offsets reach
1.00 up to position 171 and fall to about .71 at 256 and .61 at 512; every absolute encoding behaves similarly).
No gated_copy_off result and no experiment 12 or 13 result had been seen. Experiment 12b was designed from that
observation, so it is a follow-up, not part of the original plan.

Idea: in rotary form, attention from position t to the first token carries angles t mod wavelength, one
independent term per wavelength, so absolute phase might be read without the mixing of clock features.
Tasks: abs84_off and gated_copy_off from pe_exp11.py run WITHOUT offsets (identical to experiment 9's abs84 and
gated_copy, defined on row position). Encodings: rope, rope_res, rope_geo6_int, rope_prime, rope_smooth,
rope_randint. 5 seeds, 2000 steps, lengths 64-1024. Reference rows (alibi, additive clocks) are in experiment 9/10.

- H61: gated_copy at 256: rope_prime >= .90 and above rope and rope_res by more than the larger std. Low confidence.
- H62: abs84 at 256: every rotary variant <= .65 (84 is not a wavelength in any set; combining phases is needed).
- H63: gated_copy at 256: rope_randint is below rope_prime by more than the larger std (the rule needs period 28).

## Addendum B (written 2026-11-28 12:53 -05:00): experiment 11b, added after seeing ALL experiment 11 results

Disclosure: written after experiment 11 finished. Seen: on gated_copy_off, clock_lap .907 and clock_alibi .874 at
length 256 (.908 / .881 at 512), against alibi .44 and sinlin_alibi .70 / .55. Not yet seen: any experiment 12, 12b
or 13 result. The gated rule's cycle (28) was taken from the prime_clock period set when the task was designed, so
experiment 11 cannot say whether the hybrid needs THESE periods or just an integer period matching the rule.

Tasks (offsets 0-108, as in experiment 11): gated_copy_off (cycle 28), gated_c20 (cycle 20: divides the 60 clock),
gated_c22 (cycle 22: no clock in the set has a period divisible by 22; 11 divides none of 6,18,108,16,28,60).
Encodings: alibi, sinlin_alibi, clock_alibi (prime_clock periods), randclock_alibi (6 random integers in 5..120 per
seed), smoothclock_alibi (6 random divisors of 15,120 in 5..120 per seed), clock_lap. 5 seeds, 2000 steps.

- H65: gated_c20 at 512: clock_alibi >= .85.
- H66: gated_c22 at 512: clock_alibi <= .60 (the hybrid needs a clock whose period is a multiple of the rule's cycle).
- H67: gated_copy_off (28) at 512: randclock_alibi below clock_alibi by more than the larger std.
- H68: gated_copy_off (28) at 512: smoothclock_alibi between randclock_alibi and clock_alibi.
- H69: on all three tasks, clock_lap >= clock_alibi (the lap-distance gain of experiment 11 replicates).

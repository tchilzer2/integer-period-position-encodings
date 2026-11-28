# Results: experiments 11, 11b, 12, 12b, 13

Written 2026-11-28 after all runs finished. Predictions are in `predictions_11_12_13.md`
(main section written before any code; addenda A and B written later, with disclosures). Every cell below is a
mean ± population std over 5 seeds. Decision rule: a difference counts only if it exceeds the larger std.

Deviation from plan: the first queue was stopped by the OS-level memory guard partway through experiment 12
(21 of 70 runs finished). It was resumed with 5 workers instead of 7 (`run_queue_resume.ps1`); finished runs were
kept, not repeated. No setting of any run changed.

## Experiment 11: absolute-phase tasks with phase-coverage training

Training on lengths 64 with each row starting at a random absolute offset in [0, 108]; evaluation from position 0.
Accuracy is measured on positions beyond 64 (the len-64 column is all positions).

### gated_copy_off: copy 7 back if (pos mod 28) < 14, else 3 back (chance about .10)

| encoding | 64 | 128 | 256 | 512 |
|---|---|---|---|---|
| alibi | .450±.012 | .425±.009 | .439±.011 | .432±.010 |
| nope | .263±.002 | .237±.002 | .205±.001 | .176±.000 |
| rope | .530±.008 | .468±.185 | .414±.156 | .322±.109 |
| sinusoidal | 1.000 | .972±.026 | .588±.019 | .312±.009 |
| learned | 1.000 | .998±.002 | .607±.003 | .321±.002 |
| sin_lin | 1.000 | 1.000 | .618±.024 | .363±.016 |
| prime_clock | 1.000 | .929±.031 | .674±.012 | .529±.029 |
| random_clock | .998±.003 | .841±.071 | .442±.026 | .254±.010 |
| sinlin_alibi | 1.000 | 1.000 | .696±.030 | .551±.023 |
| **clock_alibi** | 1.000 | 1.000 | **.874±.019** | **.881±.021** |
| **clock_lap** | 1.000 | 1.000 | **.907±.016** | **.908±.021** |
| clock_lap_rand | 1.000 | .999±.002 | .859±.018 | .850±.041 |

Integer-period input clocks plus a distance bias in attention (ALiBi slope, or the lap-count staircase) keep
about .88–.91 accuracy at 8× the training length. Neither ingredient does it alone: ALiBi cannot fit the task
(.45 even in range), and the clocks alone decay to .53. Non-integer clocks with the same ALiBi decay to .55.
Without phase-coverage offsets (experiment 9) the same hybrid scored .29 at 256, so the offsets are essential.
Caveat: the rule's cycle (28) is one of the prime_clock periods. Experiment 11b tests cycles 20 and 22 and
random-integer clock sets.

### abs84_off: square wave of cycle 84 on absolute position (chance about .50)

Every absolute encoding is perfect through position 171 (the last position training reaches is 108 + 63), then
drops: at 512, prime_clock .609±.004, sinusoidal .713±.009, learned .623±.019, clock_alibi .601±.011.
Relative-only encodings (alibi, nope, rope) are at the label base rate beyond 64. This is a **negative result** for
additive clocks: they don't extrapolate absolute phase past the covered range, and no other encoding tested here does either.

### Predictions

| | prediction | outcome |
|---|---|---|
| H46 | abs84_off prime_clock ≥ .90 at 128, < .85 at 256 | ✓ (1.000, .712) |
| H47 | alibi, nope ≤ .60 beyond 64 on abs84_off | ✓ |
| H48 | gated_copy_off 128: clock_alibi, clock_lap ≥ .90 and above alibi | ✓ |
| H49 | gated_copy_off 256: clock_alibi beats sinlin_alibi | ✓ (.874 vs .696) |
| H50 | clock_lap and clock_alibi not separated | ✗: clock_lap higher at 256 (.907 vs .874; gap .033 > .019) |
| H51 | clock_lap_rand below clock_lap at 128 | ✗ at 128 (not separated); separated at 256 |

## Experiment 13: modular arithmetic mod 109

Inputs embedded by one of five 17-dimensional encodings + linear map, concatenated, one-hidden-layer MLP (256),
full-batch AdamW, weight decay 1.0, 6,000 steps. Test accuracy is on pairs never seen in training.

| task, train fraction | learned | value_clock | dlog10_clock | dlog6_clock | perm_clock |
|---|---|---|---|---|---|
| mod_mul, .3 | .024±.011 | .003±.001 | **.905±.037** | **.934±.017** | .004±.000 |
| mod_add, .3 | .005±.002 | **.856±.042** | .004±.000 | .004±.000 | .004±.000 |
| mod_mul, .1 | .000 | .004±.001 | .189±.005 | .188±.006 | .006±.001 |
| mod_add, .1 | .000 | .185±.002 | .005±.000 | .004±.000 | .005±.001 |

Every run fits its training set (train accuracy 1.000). Coding a residue by its position in the orbit of a
primitive root (for base 10, the decimal reciprocal orbit, i.e. the plane coordinate of the number-theory work)
turns multiplication into addition. That coordinate gives .91–.93 test accuracy on multiplication where the learned
embedding gives .02. The same format with a random bijection gives .00, so the effect is algebraic. Addition
mirrors it exactly: the value clock helps addition and the orbit clock doesn't. Base 10 and base 6 aren't
separated. No run reached .99 within 6,000 steps, and the learned baseline didn't grok in that budget, so
the supported claim is earlier generalization, not that the learned embedding can't get there.

### Predictions

| | prediction | outcome |
|---|---|---|
| H57 | mod_mul .3: dlog10 reaches .99 ≥ 5× faster than learned; perm slower or never | ✗ as stated (no run reached .99); direction strongly supported (.905 vs .024; perm .004) |
| H58 | dlog10 and dlog6 not separated | ✓ (.905±.037 vs .934±.017) |
| H59 | mod_add: value_clock fastest; dlog10 slower than learned | ✓ by final accuracy (no run reached .99); dlog10 .004 vs learned .005, essentially tied at the floor |
| H60 | mod_mul .1: learned fails in most seeds; dlog10 reaches .99 in all | ✗ (learned fails, but dlog10 reaches only .189) |

Framing (as pre-registered): this demonstrates a correct inductive bias, not a capability the network lacks.

## Experiment 11b: does the hybrid need these periods? (pre-registered in Addendum B, after experiment 11)

Same training as experiment 11 (offsets 0–108). Accuracy beyond length 64. The cycle-28 rows for alibi,
sinlin_alibi, clock_alibi and clock_lap are from experiment 11; the two new controls were run for cycle 28 in
`results_exp11b_c28.csv`.

| encoding | c20 @256 | c20 @512 | c22 @256 | c22 @512 | c28 @256 | c28 @512 |
|---|---|---|---|---|---|---|
| alibi | .432±.015 | .428±.015 | .424±.010 | .426±.011 | .439±.011 | .432±.010 |
| sinlin_alibi | .822±.024 | .590±.004 | .820±.017 | .500±.005 | .696±.030 | .551±.023 |
| clock_alibi (prime_clock periods) | .719±.020 | .533±.024 | .808±.029 | .727±.014 | .874±.019 | .881±.021 |
| randclock_alibi (6 random integers) | .681±.163 | .492±.221 | .608±.097 | .384±.058 | .573±.048 | .353±.027 |
| smoothclock_alibi (6 divisors of 15,120) | .754±.120 | .598±.177 | .650±.108 | .476±.127 | .710±.045 | .508±.067 |
| clock_lap | .719±.013 | .578±.001 | **.906±.012** | **.804±.020** | **.907±.016** | **.908±.021** |

Reading, without softening:
- The ~.9 extrapolation of experiment 11 is **not general**. It holds for cycle 28 and, with the lap distance,
  largely for cycle 22 (.80 at 512). It fails for cycle 20 (.53–.58 at 512), even though 20 divides the 60 clock.
  My pre-registered explanation (the hybrid needs a clock whose period is a multiple of the rule's cycle)
  predicted the opposite pattern on c20 vs c22 and is **wrong**. We have no tested explanation for the difference.
- At 256, non-integer clocks with ALiBi (sinlin_alibi) are best on c20 and c22. By 512 they have decayed
  more than clock_lap.
- The prime_clock period set beats random integer sets on c28 and c22 (separated). On c20 it isn't separated.
- The lap-count distance (clock_lap) is ≥ plain ALiBi distance (clock_alibi) on all three cycles, separated at 512
  on all three. This is the most consistent hybrid finding.

| | prediction | outcome |
|---|---|---|
| H65 | c20 @512: clock_alibi ≥ .85 | ✗ (.533) |
| H66 | c22 @512: clock_alibi ≤ .60 | ✗ (.727; wrong direction) |
| H67 | c28 @512: randclock_alibi below clock_alibi | ✓ (.353 vs .881) |
| H68 | c28 @512: smoothclock_alibi between them | ✓ (.508) |
| H69 | clock_lap ≥ clock_alibi on all three | ✓ (separated at 512 on all three) |

## Experiment 12: integer wavelengths inside attention (rotary form)

Head size 16 = 8 rotary pairs. Variants with 6 wavelengths also have 2 unrotated pairs. No offsets. Accuracy beyond
length 64, 5 seeds, 2,000 steps.

### periodic_copy

| variant | 128 | 256 | 512 | 1024 |
|---|---|---|---|---|
| rope (base 10000) | .957±.017 | .843±.029 | .700±.035 | .526±.028 |
| rope_res (Resonance RoPE) | .813±.070 | .606±.069 | .545±.056 | .474±.057 |
| rope_geo6 | .943±.031 | .777±.074 | .621±.079 | .547±.076 |
| rope_geo6_int | .929±.031 | .721±.081 | .565±.064 | .477±.066 |
| **rope_prime** (6,16,18,28,60,108) | .876±.035 | .749±.039 | .668±.024 | **.598±.016** |
| rope_smooth | .910±.047 | .799±.118 | .714±.145 | .637±.145 |
| rope_randint | .889±.141 | .843±.164 | .764±.156 | .673±.145 |

### periodic_copy_coprime

| variant | 128 | 256 | 512 | 1024 |
|---|---|---|---|---|
| rope | .967±.015 | .848±.056 | .673±.060 | .525±.045 |
| rope_res | .982±.020 | .861±.055 | .671±.058 | .501±.045 |
| rope_geo6 | .955±.032 | .836±.062 | .671±.079 | .538±.095 |
| rope_geo6_int | .965±.018 | .845±.047 | .704±.057 | .614±.053 |
| **rope_prime** | .929±.036 | .843±.066 | .751±.074 | **.635±.077** |
| rope_smooth | .925±.066 | .850±.094 | .742±.117 | .595±.145 |
| rope_randint | .811±.233 | .705±.246 | .580±.226 | .470±.190 |

At 1024, rope_prime beats standard RoPE on both tasks (.598 vs .526, .635 vs .525) and Resonance RoPE on both
(.598 vs .474, .635 vs .501), all separated. Near the training length (128–256) standard RoPE is as good or better.
Against the other 6-wavelength sets the advantage is **not separated**: rope_smooth, rope_randint and, on the
coprime task, rope_geo6_int are within the noise. The robust part is the design "a few integer wavelengths
plus unrotated pairs" against standard RoPE. Your particular periods aren't shown to be special here.
Random-integer sets have very large seed variance (up to ±.25), while rope_prime has the lowest variance of any
6-wavelength variant.

### Real text (opticks.txt, character level, 3 seeds, 3,000 steps); loss in nats, lower is better

| variant | 0–63 | 64–127 | 128–255 | 256–511 |
|---|---|---|---|---|
| rope | 1.522±.009 | **1.942±.075** | 4.328±.213 | 4.541±.190 |
| rope_res | 1.519±.004 | 1.948±.088 | 4.407±.305 | 4.620±.210 |
| rope_geo6 | 1.519±.005 | 3.219±.062 | 4.291±.145 | 4.566±.170 |
| rope_geo6_int | 1.516±.002 | 3.148±.102 | 4.285±.129 | 4.592±.151 |
| rope_prime | 1.530±.002 | 2.624±.168 | 3.724±.155 | 4.137±.042 |
| rope_smooth | 1.528±.005 | 2.647±.395 | 3.522±.468 | 3.982±.375 |
| rope_randint | 1.524±.013 | 3.485±.578 | 4.277±.309 | 4.596±.179 |
| nope | 1.911±.007 | 2.515±.030 | **2.907±.042** | **2.910±.053** |

Far beyond the training length (256–511), rope_prime's loss is lower than standard RoPE, Resonance RoPE,
geo6_int and randint, all separated. It is tied with rope_smooth. The two "divisor-rich" sets (prime and smooth)
are the best rotary variants at 128–511. But **NoPE beats every rotary variant beyond 128**, and standard RoPE is
best at 64–127. On text at this scale, no rotary variant extrapolates usefully. The ordering among them is
suggestive at best, with 3 seeds.

| | prediction | outcome |
|---|---|---|
| H52 | coprime @1024: rope_prime beats rope | ✓ (.635 vs .525) |
| H53 | coprime @1024: rope_prime ties or beats rope_res | ✓ (beats: .635 vs .501) |
| H54 | rope_geo6_int beats rope_geo6 @1024 on some task | ✗ (not separated on coprime; lower on periodic) |
| H55 | rope_smooth and rope_randint not separated @512/1024 | ✓ (but variances are large, so this is a weak test) |
| H56 | text 256–511: rope_prime below rope | ✓ (4.137 vs 4.541), with the NoPE caveat above |

## Experiment 12b: rotary variants on the absolute-phase tasks (no offsets; Addendum A)

| variant | abs84 @256 | abs84 @1024 | gated_copy @256 | gated_copy @1024 |
|---|---|---|---|---|
| rope | .514±.029 | .499±.003 | .187±.050 | .117±.010 |
| rope_res | .528±.014 | .500±.004 | .249±.016 | .135±.005 |
| rope_geo6_int | .483±.051 | .504±.011 | .394±.118 | .192±.040 |
| rope_prime | .505±.043 | .500±.004 | .383±.080 | .226±.062 |
| rope_smooth | .576±.067 | .520±.036 | .342±.162 | .276±.152 |
| rope_randint | .538±.008 | .496±.012 | .360±.168 | .249±.128 |

The rotary form doesn't recover absolute phase: abs84 is at the base rate beyond 64 for every variant. The idea
behind Addendum A failed.

| | prediction | outcome |
|---|---|---|
| H61 | gated_copy @256: rope_prime ≥ .90, above rope and rope_res | ✗ (.383) |
| H62 | abs84 @256: every rotary variant ≤ .65 | ✓ |
| H63 | gated_copy @256: rope_randint below rope_prime | ✗ (not separated) |

## Scorecard for experiments 11–13

14 of 23 pre-registered predictions held (11: 4/6, 11b: 3/5, 12: 4/5, 12b: 1/3, 13: 2/4). Misses are listed
above and are not reinterpreted. H57 and H60 failed as written because no run reached the .99 threshold
within 6,000 steps.

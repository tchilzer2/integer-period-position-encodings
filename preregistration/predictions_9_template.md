# Experiment 9 predictions — your clock + distance vs ALiBi (replaces the earlier version)
Write your own guesses BEFORE running. Dated: ____________
Rule: a difference counts only if it is larger than the larger std (5 seeds).

Rows: alibi | prime_clock | clock_alibi (clock + plain distance) | clock_lap (clock + your lap-count distance) | clock_lap_rand (control: random periods)
Test lengths 64 (training), 128, 256, 512.  Chance is about .11 on gated_copy and .50 on abs84.

Commands (small model, 2000 steps, 5 seeds, about 20 min each; run one at a time):
  python pe_exp9.py --task abs84 --pe alibi,prime_clock,clock_alibi,clock_lap,clock_lap_rand --seeds 5 --steps 2000 --out results_exp9_abs84.csv
  python pe_exp9.py --task gated_copy --pe alibi,prime_clock,clock_alibi,clock_lap,clock_lap_rand --seeds 5 --steps 2000 --out results_exp9_gated.csv
Then, for each:   python pe_exp9.py --summarize results_exp9_abs84.csv     and     python pe_exp9.py --steps90 results_exp9_abs84.csv
(per-seed fallback:  python pe_exp9.py --per-seed results_exp9_abs84.csv)

Tasks: abs84 = needs absolute phase only (neutral for the hybrid question).
       gated_copy = needs absolute phase AND look-back distance. I designed it to need both, so it favors a hybrid
       by design; a win there alone is weaker evidence than a win on a task I did not design around the idea.

H39: on gated_copy at length 256, clock_lap beats alibi.                     yes / no / unsure
H40: on gated_copy at length 256, clock_lap beats clock_alibi.               yes / no / unsure
H41: on gated_copy at length 256, clock_lap beats clock_lap_rand (your periods matter).   yes / no / unsure
H42: on gated_copy, alibi alone stays well below .99 (it lacks absolute phase).   yes / no / unsure
H43: on abs84 at length 256, clock_alibi and clock_lap are at least as good as prime_clock.   yes / no / unsure
H44: at length 512, the ranking at 256 holds (no row falls apart).           yes / no / unsure
H45: steps to reach .90 at length 64: the clock+distance rows need fewer steps than alibi.   yes / no / unsure

Claude's expectation, written before any run (not a verdict): clock_alibi and clock_lap probably tie each other.
Whether the lap-count shape adds anything beyond plain distance is the open question, mechanism not known yet.
Disclosure: no accuracy numbers were looked at while building. Only a 3-step crash test, a check that the task
labels are computed correctly, and a check that no row can look ahead. With 4 heads, lap counting uses
periods 6, 18, 28 and 108 only.

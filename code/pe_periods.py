"""
Experiment 6: which periods in prime_clock do the work?

Base set (prime_clock): 6, 18, 108, 16, 28, 60.   Needs pe_experiment.py in the same folder.

Encodings added (all are sin/cos clocks, same model and training as before):
  p_full          the full six-period set (reference; same as prime_clock)
  p_drop6 ... p_drop60      the set with ONE period removed (five clocks)
  p_only6 ... p_only60      ONE period on its own (one clock)
  p_add96, p_add378         the full set plus one extra long period

Run like the others, e.g.
  python pe_periods.py --task periodic_copy_coprime --pe p_full,p_drop6,p_drop18,p_drop108,p_drop16,p_drop28,p_drop60,p_add96,p_add378 --seeds 5 --steps 2000 --offset-max 108 --out results_exp6a.csv
"""
import csv
import pe_experiment as P

BASE = [6, 18, 108, 16, 28, 60]
PSETS = {"p_full": list(BASE), "p_add96": BASE + [96], "p_add378": BASE + [378]}
for _p in BASE:
    PSETS[f"p_drop{_p}"] = [x for x in BASE if x != _p]
    PSETS[f"p_only{_p}"] = [_p]

# the node-ladder period sets with the SAME plain linear projection that prime_clock uses
PSETS["p_node7"] = [6, 18, 108, 16, 28, 96, 378]               # = full set minus 60, plus 96 and 378
PSETS["p_node11"] = PSETS["p_node7"][:5] + [60, 96, 378, 3136, 7056, 1152]
PSETS["p_node14"] = PSETS["p_node11"] + [256, 2112, 2483712]
# pairs built around 28 (the one period whose removal hurt)
for _q in (6, 18, 108, 16, 60):
    PSETS[f"p_pair28_{_q}"] = [28, _q]

_orig_get_periods = P.get_periods
def get_periods(pe, seed):
    return list(PSETS[pe]) if pe in PSETS else _orig_get_periods(pe, seed)
P.get_periods = get_periods
for _n in PSETS:
    if _n not in P.ALL_PE:
        P.ALL_PE.append(_n)

if __name__ == "__main__":
    P.main()

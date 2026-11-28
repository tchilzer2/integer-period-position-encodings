"""
Experiment 8: absolute-phase tasks.

Each task is a square wave over the absolute position, counted from the start of the sequence:
  abs28 : label 1 for the first 14 places of every 28, then 0 for 14, and so on
  abs84 : the same with a cycle of 84 (needs the 28 and 6 clocks working together)
  abs11 : cycle of 11 (no clock in prime_clock has this period; a control)
The tokens are random noise, so the ONLY way to get the label is to know the absolute position.
Training uses positions 0 to 63. Testing goes out to 256. Chance is about .50.

Do NOT use --offset-max here (the task is defined from the start of the sequence).
Needs pe_experiment.py and pe_alibi.py in the same folder.

  python pe_phase.py --task abs84 --pe prime_clock,sin_lin,sinusoidal,learned,rope,alibi,nope --seeds 5 --steps 2000 --out results_exp8_abs84.csv
"""
import torch
import pe_alibi            # adds the "alibi" encoding
import pe_experiment as P

PERIODS = {"abs28": 28, "abs84": 84, "abs11": 11}
_orig_make_batch = P.make_batch


def make_batch(task, B, L, device, off=None):
    if task in PERIODS:
        per = PERIODS[task]
        x = torch.randint(0, P.VOCAB, (B, L), device=device)
        t = torch.arange(L, device=device)
        y = ((t % per) < (per // 2)).long()[None, :].expand(B, L).clone()
        return x, y
    return _orig_make_batch(task, B, L, device, off)


P.make_batch = make_batch
for _t in PERIODS:
    if _t not in P.ALL_TASKS:
        P.ALL_TASKS.append(_t)

if __name__ == "__main__":
    P.main()

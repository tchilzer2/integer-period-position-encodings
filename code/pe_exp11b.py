"""
Experiment 11b: does the clock + distance hybrid need THESE periods, or any integer period matching the rule?

Tasks (absolute position includes the training offset, as in experiment 11):
  gated_copy_off  copy 7 back if (pos mod 28) < 14 else 3 back   (28 is in the prime_clock set)
  gated_c20       same with cycle 20                              (20 divides the 60 clock)
  gated_c22       same with cycle 22                              (no prime_clock period is divisible by 22)
Encodings added here (input clocks + plain ALiBi distance in attention):
  randclock_alibi    6 random integer periods in 5..120 (drawn per seed)
  smoothclock_alibi  6 random divisors of 15,120 in 5..120 (drawn per seed)
Everything else (alibi, sinlin_alibi, clock_alibi, clock_lap) comes from pe_exp11 / pe_hybrid.

  python pe_exp11b.py --task gated_c22 --pe clock_alibi --seeds 5 --steps 2000 --offset-max 108 --out r.csv
"""
import random
import torch
import pe_exp11 as E11
import pe_hybrid
import pe_experiment as P

NEW = {"randclock_alibi": "random_clock", "smoothclock_alibi": "smooth_random_clock"}
_gp = P.get_periods
P.get_periods = lambda pe, seed: _gp(NEW[pe], seed) if pe in NEW else _gp(pe, seed)

_Base = P.TinyGPT
class GPT11b(_Base):
    def __init__(self, pe, d=64, layers=2, heads=4, seed=0):
        super().__init__(pe, d=d, layers=layers, heads=heads, seed=seed)
        if pe in NEW:
            self.blocks = torch.nn.ModuleList([pe_hybrid.LapBlock(d, heads, False, None) for _ in range(layers)])
P.TinyGPT = GPT11b
for n in NEW:
    if n not in P.ALL_PE:
        P.ALL_PE.append(n)

CYCLES = {"gated_c20": 20, "gated_c22": 22}
_mb = P.make_batch
def make_batch(task, B, L, device, off=None):
    if task in CYCLES:
        c = CYCLES[task]
        o = off if off is not None else torch.zeros(B, dtype=torch.long, device=device)
        pos = torch.arange(L, device=device)[None, :] + o[:, None]
        x = torch.randint(0, P.VOCAB, (B, L), device=device)
        gap = torch.where((pos % c) < c // 2, 7, 3)
        t = torch.arange(L, device=device)[None, :].expand(B, L)
        y = torch.gather(x, 1, (t - gap).clamp(min=0))
        y[t < 7] = -100
        return x, y
    return _mb(task, B, L, device, off)
P.make_batch = make_batch
for t in CYCLES:
    if t not in P.ALL_TASKS:
        P.ALL_TASKS.append(t)

if __name__ == "__main__":
    torch.set_num_threads(int(__import__("os").environ.get("PE_THREADS", "2")))
    P.main()

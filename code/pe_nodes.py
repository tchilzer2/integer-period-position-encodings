"""
Nodes as position features (Experiment 5).

Plugs into pe_experiment.py (keep both files in the same folder) and adds these encodings:

  nodeK_bits     for every plane in a K-plane node: 3 signals (not a Hit / Hit class 0 / Hit class 1)
  nodeK_both     those signals + sin/cos clocks built from the same planes' periods (p-1)
  clockK         sin/cos clocks from the same periods only      (baseline for node K)
  randbitsK      control: same bits, but each plane's pattern is randomly shuffled (same Hit density,
                 structure destroyed)
  ordinaryK      control: the same construction on K ordinary (not full-reptend) primes

K = 7, 11 or 14 (the 7-based node ladder from the dossier). Plus one plumbing task:
  hit17          the label is plane 17's three-state signal at that position (any working encoding
                 that sees the planes should do this easily)

Run exactly like pe_experiment.py, e.g.
  python pe_nodes.py --task periodic_copy_coprime --pe clock7,node7_bits,node7_both,randbits7,ordinary7,sinusoidal --seeds 5 --steps 2000 --offset-max 108 --out results_exp5a.csv
"""
import math, random
import torch, torch.nn as nn
import pe_experiment as P

NODES = {
    7:  [7, 19, 109, 17, 29, 97, 379],
    11: [7, 19, 109, 17, 29, 61, 97, 379, 3137, 7057, 1153],
    14: [7, 19, 109, 17, 29, 61, 97, 379, 3137, 7057, 1153, 257, 2113, 2483713],
}
NPOS = 512                                          # we never look at positions >= 512


def _is_prime(n):
    return n > 1 and all(n % q for q in range(2, int(n ** 0.5) + 1))


def _order10(p):
    k, v = 1, 10 % p
    while v != 1:
        v, k = v * 10 % p, k + 1
    return k


def ordinary_primes(k):
    out, p = [], 7
    while len(out) < k:
        p += 1
        if _is_prime(p) and p > 5 and _order10(p) < p - 1 and _order10(p) >= 15:
            out.append(p)
    return out


def tri_row(p):
    """state at ticks 0..NPOS-1: 0 = not a Hit, 1 = Hit with class 0, 2 = Hit with class 1"""
    out, r = [], 1
    for t in range(NPOS):
        s = p + (r if r else p)
        out.append(0 if s % 3 else (2 if s % 6 == 0 else 1))
        r = r * 10 % p
    return torch.tensor(out, dtype=torch.long)


class NodePosEnc(P.PosEnc):
    KINDS = ("node", "clock", "randbits", "ordinary")

    def __init__(self, pe, d, seed):
        import re
        m = (re.fullmatch(r"(node)(\d+)_(bits|both)", pe) or re.fullmatch(r"(clock)(\d+)()", pe)
             or re.fullmatch(r"(randbits)(\d+)()", pe) or re.fullmatch(r"(ordinary)(\d+)()", pe))
        if not m or int(m.group(2)) not in NODES:
            super().__init__(pe, d, seed); self.custom = False; return
        nn.Module.__init__(self)
        self.pe, self.d, self.custom = pe, d, True
        head, K, mode = m.group(1), int(m.group(2)), m.group(3)
        self.K = K
        primes = ordinary_primes(K) if head == "ordinary" else NODES[K]
        self.use_bits = head != "clock"
        self.use_clock = head == "clock" or mode == "both"
        self.periods = [p - 1 for p in primes] if self.use_clock else None
        rows = []
        g = random.Random(5000 + seed)
        for p in primes:
            row = tri_row(p)
            if head == "randbits":
                period = p - 1
                base = row[:period].tolist() if period <= NPOS else None
                if base is not None:
                    g.shuffle(base)
                    row = torch.tensor([base[t % period] for t in range(NPOS)], dtype=torch.long)
                else:                               # very long period: shuffle the visible stretch
                    lst = row.tolist(); g.shuffle(lst); row = torch.tensor(lst, dtype=torch.long)
            rows.append(row)
        self.register_buffer("tri", torch.stack(rows), persistent=False)       # (K, NPOS)
        nfeat = (3 * K if self.use_bits else 0) + (2 * len(self.periods) if self.use_clock else 0)
        self.mlp = nn.Sequential(nn.Linear(nfeat, d), nn.GELU(), nn.Linear(d, d))

    def forward(self, pos):
        if not self.custom:
            return super().forward(pos)
        assert int(pos.max()) < NPOS
        feats = []
        if self.use_bits:
            st = self.tri[:, pos]                                         # (K, B, L)
            feats.append(torch.nn.functional.one_hot(st, 3).permute(1, 2, 0, 3).reshape(*pos.shape, -1).float())
        if self.use_clock:
            feats.append(P.clock_features(pos, self.periods))
        return self.mlp(torch.cat(feats, dim=-1))


_orig_make_batch = P.make_batch


def make_batch(task, B, L, device, off=None):
    if task == "hit17":
        x = torch.randint(0, P.VOCAB, (B, L), device=device)
        o = off if off is not None else torch.zeros(B, dtype=torch.long, device=device)
        row = tri_row(17).to(device)
        y = row[torch.arange(L, device=device)[None, :] + o[:, None]]
        return x, y
    return _orig_make_batch(task, B, L, device, off)


P.PosEnc = NodePosEnc
P.make_batch = make_batch

if __name__ == "__main__":
    P.main()

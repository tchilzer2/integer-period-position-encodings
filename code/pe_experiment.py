"""
Positional-encoding experiment: do exact prime-period "clocks" help a tiny transformer?

Everything is in this one file. A tiny causal transformer is trained on short sequences
(length 64) and tested on longer ones (128, 256) with several position encodings.

Encodings
  sinusoidal   the original Transformer encoding (added to embeddings)
  learned      a learned table (positions never seen in training stay untrained)
  rope         rotary embedding (rotates queries/keys), used by Llama/Qwen/Mistral
  nope         no position information at all (control)
  sin_lin      sin/cos clocks at geometric non-integer periods -> learned Linear (fair baseline)
  prime_clock  sin/cos clocks at YOUR exact periods (p-1 of the six-plane relay) -> learned Linear
  random_clock same recipe as prime_clock but with random integer periods (the key control)
  smooth_random_clock  as random_clock, but periods are random divisors of 15,120 (same size range and
               divisibility structure as prime_clock); tests whether structure or the specific periods matter

Tasks (all predict a label at every position)
  pos_mod7        label = position mod 7            (exact clocks with a period divisible by 7, such as 28, can in
                                                    principle solve it: a favourable sanity check, not a fair fight)
  running_parity  label = parity of the bits so far
  running_mod7    label = (number of 1s so far) mod 7
  periodic_copy   sequence repeats a random pattern of period k in {3,5,7,11}; predict the next token

Usage
  python pe_experiment.py --smoke                      # ~1 minute check that everything runs
  python pe_experiment.py --task all --pe all --seeds 3 --steps 2000 --out results.csv
  python pe_experiment.py --summarize results.csv      # table of mean +/- std over seeds

Follow-up experiment (random start offsets)
  --offset-max 108   each training row starts at a random position offset in [0,108], so every phase of
                     every clock (longest period is 108) is seen during training. Evaluation is unchanged
                     (rows start at position 0), so results stay comparable to the first experiment.
                     Use a separate output file, e.g. --out results_offset.csv

Notes
  * On AMD GPUs the ROCm build of PyTorch still reports the device as "cuda".
  * Falls back to CPU automatically. The models are tiny, so CPU works, just slower.
"""
import argparse
import csv
import math
import os
import random
import time
from collections import defaultdict

import torch
import torch.nn as nn
import torch.nn.functional as F

TRAIN_LEN = 64
TEST_LENS = [64, 128, 256]
MAX_LEN = max(TEST_LENS)
VOCAB = 10
PRIME_PERIODS = [6, 18, 108, 16, 28, 60]   # p-1 for planes 7,19,109,17,29,61 (joint period 15,120)
ALL_PE = ["sinusoidal", "learned", "rope", "nope", "sin_lin", "prime_clock", "random_clock", "smooth_random_clock",
          "task_clock", "nonreptend_clock", "orbit_clock"]
ORBIT_PRIMES = [7, 19, 109, 17, 29, 61]        # their p-1 are the prime_clock periods
SMOOTH_BASE = 15120                          # joint period of the prime_clock periods
ALL_TASKS = ["pos_mod7", "running_parity", "running_mod7", "periodic_copy", "periodic_copy_coprime"]


# --------------------------------------------------------------------------- tasks
def make_batch(task, B, L, device, off=None):
    if task == "pos_mod7":
        x = torch.randint(0, VOCAB, (B, L), device=device)
        o = off if off is not None else torch.zeros(B, dtype=torch.long, device=device)
        y = ((torch.arange(L, device=device)[None, :] + o[:, None]) % 7).clone()
    elif task in ("running_parity", "running_mod7"):
        x = torch.randint(0, 2, (B, L), device=device)
        m = 2 if task == "running_parity" else 7
        y = torch.cumsum(x, dim=1) % m
    elif task in ("periodic_copy", "periodic_copy_coprime"):
        klist, width = ([3, 5, 7, 11], 11) if task == "periodic_copy" else ([11, 13, 17, 19], 19)
        seq = torch.zeros(B, L + 1, dtype=torch.long, device=device)
        ks = torch.tensor(klist, device=device)[torch.randint(0, 4, (B,), device=device)]
        pats = torch.randint(0, VOCAB, (B, width), device=device)
        t = torch.arange(L + 1, device=device).expand(B, L + 1)
        idx = t % ks[:, None]
        seq = torch.gather(pats, 1, idx)
        x, y = seq[:, :-1], seq[:, 1:].clone()
        t1 = torch.arange(1, L + 1, device=device).expand(B, L)
        y[t1 < ks[:, None]] = -100          # pattern not yet revealed: no loss
    else:
        raise ValueError(task)
    return x, y


# --------------------------------------------------------------------------- encodings
def clock_features(pos, periods):                                        # pos: (B, L) long
    t = pos[..., None].float()
    p = torch.tensor(periods, device=pos.device, dtype=torch.float32)
    ang = 2 * math.pi * t / p
    return torch.cat([torch.sin(ang), torch.cos(ang)], dim=-1)          # (B, L, 2n)


def get_periods(pe, seed):
    if pe == "prime_clock":
        return PRIME_PERIODS
    if pe == "task_clock":                      # oracle: periods match periodic_copy_coprime's repeat lengths
        return [11, 13, 17, 19, 23, 29]
    if pe == "nonreptend_clock":                # p-1 for ordinary (non-full-reptend) primes 11,13,31,37,41,43
        return [10, 12, 30, 36, 40, 42]
    if pe == "random_clock":
        r = random.Random(1000 + seed)
        return [r.randint(5, 120) for _ in PRIME_PERIODS]
    if pe == "smooth_random_clock":
        # control: random periods that are divisors of 15,120 within the same size range as prime_clock
        divs = [n for n in range(5, 121) if SMOOTH_BASE % n == 0]
        r = random.Random(2000 + seed)
        return sorted(r.sample(divs, len(PRIME_PERIODS)))
    if pe == "sin_lin":
        n = len(PRIME_PERIODS)
        return [4 * (256 / 4) ** (i / (n - 1)) for i in range(n)]       # geometric, non-integer
    return None


class PosEnc(nn.Module):
    def __init__(self, pe, d, seed):
        super().__init__()
        self.pe, self.d = pe, d
        self.periods = get_periods(pe, seed)
        if pe == "learned":
            self.table = nn.Embedding(MAX_LEN, d)
        if pe == "orbit_clock":
            for p in ORBIT_PRIMES:
                r = [pow(10, t, p) for t in range(p - 1)]
                self.register_buffer(f"orb{p}", torch.tensor(r, dtype=torch.long), persistent=False)
            self.proj = nn.Linear(3 * len(ORBIT_PRIMES), d)
        if self.periods is not None:
            self.proj = nn.Linear(2 * len(self.periods), d)

    def forward(self, pos):                                              # pos: (B, L) long
        if self.pe == "sinusoidal":
            i = torch.arange(0, self.d, 2, device=pos.device, dtype=torch.float32)
            ang = pos[..., None].float() / (10000 ** (i / self.d))
            out = torch.zeros(*pos.shape, self.d, device=pos.device)
            out[..., 0::2], out[..., 1::2] = torch.sin(ang), torch.cos(ang)
            return out
        if self.pe == "learned":
            return self.table(pos)
        if self.pe == "orbit_clock":
            feats = []
            for p in ORBIT_PRIMES:
                r = getattr(self, f"orb{p}")[pos % (p - 1)]
                sm = p + r
                feats += [r.float() / p, (sm % 3 == 0).float(), (sm % 6 == 0).float()]
            return self.proj(torch.stack(feats, dim=-1))
        if self.periods is not None:
            return self.proj(clock_features(pos, self.periods))
        return None                                                      # rope, nope


def apply_rope(x, pos):                                                  # x: (B, H, L, hd), pos: (B, L)
    hd = x.shape[-1]
    half = hd // 2
    freqs = 1.0 / (10000 ** (torch.arange(0, half, device=x.device, dtype=torch.float32) / half))
    ang = pos[:, None, :, None].float() * freqs                          # (B, 1, L, half)
    cos, sin = torch.cos(ang), torch.sin(ang)
    x1, x2 = x[..., :half], x[..., half:]
    return torch.cat([x1 * cos - x2 * sin, x1 * sin + x2 * cos], dim=-1)


# --------------------------------------------------------------------------- model
class Block(nn.Module):
    def __init__(self, d, heads, rope):
        super().__init__()
        self.h, self.rope = heads, rope
        self.ln1, self.ln2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.qkv, self.proj = nn.Linear(d, 3 * d), nn.Linear(d, d)
        self.mlp = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Linear(4 * d, d))

    def forward(self, x, pos):
        B, L, D = x.shape
        q, k, v = self.qkv(self.ln1(x)).view(B, L, 3, self.h, D // self.h).permute(2, 0, 3, 1, 4)
        if self.rope:
            q, k = apply_rope(q, pos), apply_rope(k, pos)
        a = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        x = x + self.proj(a.transpose(1, 2).reshape(B, L, D))
        return x + self.mlp(self.ln2(x))


class TinyGPT(nn.Module):
    def __init__(self, pe, d=64, layers=2, heads=4, seed=0):
        super().__init__()
        self.emb = nn.Embedding(VOCAB, d)
        self.pos = PosEnc(pe, d, seed)
        self.blocks = nn.ModuleList([Block(d, heads, pe == "rope") for _ in range(layers)])
        self.ln, self.head = nn.LayerNorm(d), nn.Linear(d, VOCAB)

    def forward(self, x, off=None):
        B, L = x.shape
        pos = torch.arange(L, device=x.device)[None, :].expand(B, L)
        if off is not None:
            pos = pos + off[:, None]
        h = self.emb(x)
        p = self.pos(pos)
        if p is not None:
            h = h + p
        for b in self.blocks:
            h = b(h, pos)
        return self.head(self.ln(h))


# --------------------------------------------------------------------------- train / eval
@torch.no_grad()
def evaluate(model, task, L, device, n=512):
    model.eval()
    hit_all = tot_all = hit_new = tot_new = 0
    for _ in range(n // 128):
        x, y = make_batch(task, 128, L, device)
        pred = model(x).argmax(-1)
        mask = y != -100
        ok = (pred == y) & mask
        hit_all += ok.sum().item(); tot_all += mask.sum().item()
        if L > TRAIN_LEN:
            hit_new += ok[:, TRAIN_LEN:].sum().item(); tot_new += mask[:, TRAIN_LEN:].sum().item()
    acc_all = hit_all / max(tot_all, 1)
    acc_new = hit_new / tot_new if tot_new else float("nan")
    return acc_all, acc_new


def run_one(task, pe, seed, steps, device, d, layers, batch, offset_max=0):
    assert TRAIN_LEN + offset_max <= MAX_LEN, 'offset_max too large for the learned table'
    torch.manual_seed(seed); random.seed(seed)
    model = TinyGPT(pe, d=d, layers=layers, seed=seed).to(device)
    nparams = sum(p.numel() for p in model.parameters())
    opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=0.01)
    t0 = time.time()
    loss_val = float("nan")
    for step in range(steps):
        lr = 2e-3 * 0.5 * (1 + math.cos(math.pi * step / steps))
        for g in opt.param_groups:
            g["lr"] = lr
        model.train()
        off = torch.randint(0, offset_max + 1, (batch,), device=device) if offset_max > 0 else None
        x, y = make_batch(task, batch, TRAIN_LEN, device, off)
        loss = F.cross_entropy(model(x, off).reshape(-1, VOCAB), y.reshape(-1), ignore_index=-100)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        loss_val = loss.item() if step % 50 == 0 or step == steps - 1 else loss_val
    secs = time.time() - t0
    rows = []
    for L in TEST_LENS:
        a_all, a_new = evaluate(model, task, L, device)
        rows.append(dict(task=task, pe=pe, seed=seed, steps=steps, offset_max=offset_max,
                         periods=' '.join(str(round(x, 1) if isinstance(x, float) else x) for x in (model.pos.periods or [])), train_len=TRAIN_LEN, test_len=L,
                         acc_all=round(a_all, 4), acc_beyond=round(a_new, 4) if a_new == a_new else "",
                         train_loss=round(loss_val, 4), params=nparams, seconds=round(secs, 1),
                         device=str(device)))
    return rows


def summarize(path):
    agg = defaultdict(list)
    with open(path) as f:
        for r in csv.DictReader(f):
            val = r["acc_beyond"] if r["acc_beyond"] != "" else r["acc_all"]
            agg[(r["task"], r["pe"], int(r["test_len"]))].append(float(val))
    print("accuracy on positions beyond the training length (len 64 = all positions); mean +/- std over seeds")
    for task in sorted({k[0] for k in agg}):
        print(f"\n{task}")
        print(f"  {'encoding':<20s}" + "".join(f"len{L:<10d}" for L in TEST_LENS))
        for pe in ALL_PE:
            cells = []
            for L in TEST_LENS:
                v = agg.get((task, pe, L))
                if v:
                    m = sum(v) / len(v)
                    s = (sum((a - m) ** 2 for a in v) / len(v)) ** 0.5
                    cells.append(f"{m:.3f}+/-{s:.3f} ")
                else:
                    cells.append(" " * 13)
            if any(c.strip() for c in cells):
                print(f"  {pe:<20s}" + "".join(f"{c:<13s}" for c in cells))


def per_seed(path, test_len=256):
    rows = []
    with open(path) as f:
        for r in csv.DictReader(f):
            if int(r["test_len"]) == test_len:
                rows.append((r["task"], r["pe"], int(r["seed"]), float(r["acc_beyond"] or r["acc_all"]), r.get("periods", "")))
    for task in sorted({r[0] for r in rows}):
        print(f"\n{task}  (length {test_len}, sorted high to low)")
        for _, pe, seed, acc, per in sorted([r for r in rows if r[0] == task], key=lambda r: -r[3]):
            print(f"  {acc:.3f}  {pe:<20s} seed{seed:<4d} periods: {per}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", default="all")
    ap.add_argument("--pe", default="all")
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--steps", type=int, default=2000)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--d", type=int, default=64)
    ap.add_argument("--layers", type=int, default=2)
    ap.add_argument("--offset-max", type=int, default=0)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--out", default="results.csv")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--summarize", default=None)
    ap.add_argument("--per-seed", default=None)
    ap.add_argument("--seed-start", type=int, default=0)
    a = ap.parse_args()

    if a.summarize:
        summarize(a.summarize)
        return
    if a.per_seed:
        per_seed(a.per_seed)
        return
    device = torch.device("cuda" if (a.device == "auto" and torch.cuda.is_available()) else
                          ("cpu" if a.device == "auto" else a.device))
    print("device:", device, "| torch", torch.__version__)
    tasks = ALL_TASKS if a.task == "all" else a.task.split(",")
    pes = ALL_PE if a.pe == "all" else a.pe.split(",")
    seeds, steps = a.seeds, a.steps
    if a.smoke:
        tasks, pes, seeds, steps = ["pos_mod7", "periodic_copy"], ["sinusoidal", "prime_clock", "random_clock"], 1, 150
    new_file = not os.path.exists(a.out)
    total = len(tasks) * len(pes) * seeds
    done = 0
    with open(a.out, "a", newline="") as f:
        w = None
        for task in tasks:
            for pe in pes:
                for seed in range(a.seed_start, a.seed_start + seeds):
                    rows = run_one(task, pe, seed, steps, device, a.d, a.layers, a.batch, a.offset_max)
                    if w is None:
                        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
                        if new_file:
                            w.writeheader()
                    w.writerows(rows); f.flush()
                    done += 1
                    r = rows[-1]
                    print(f"[{done}/{total}] {task:<15s} {pe:<13s} seed{seed} "
                          f"acc@64={rows[0]['acc_all']:.3f} acc@256(beyond)={r['acc_beyond']} "
                          f"({r['seconds']}s, {r['params']:,} params)")
    summarize(a.out)


if __name__ == "__main__":
    main()

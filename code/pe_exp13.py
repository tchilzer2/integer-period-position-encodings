"""
Experiment 13: modular arithmetic, where the full-reptend property is mathematically required.

For a full-reptend prime p, 10 is a primitive root: t -> 10^t mod p is a bijection from Z_(p-1) onto the
nonzero residues. In the decimal-orbit coordinate t (the "plane tick" of the NOS dossier), multiplication mod p
becomes addition mod p-1:  10^s * 10^t = 10^(s+t).  Clock features of t therefore turn modular multiplication
into a phase-addition problem. For a prime where 10 is NOT a primitive root (e.g. 103, where 10 has order 34)
the base-10 orbit misses most residues and the coordinate does not exist.

Task  mod_mul : inputs a, b in 1..p-1, label a*b mod p
      mod_add : inputs a, b in 0..p-1, label a+b mod p   (reverse check: here the value coordinate is the right one)
Model: embed a and b, concatenate, one hidden ReLU layer (256), linear to p classes. Full-batch AdamW,
       lr 1e-3, betas (0.9, 0.98), weight decay 1.0 (the usual grokking setup).
Embeddings (all clocks: 8 harmonics sin/cos + a zero-indicator = 17 features -> learned Linear to 128):
  learned       ordinary learned embedding table
  value_clock   phase 2*pi*k*a/p
  dlog10_clock  phase 2*pi*k*t/(p-1), where 10^t = a (mod p)
  dlog6_clock   the same with generator 6 (smallest primitive root mod 109)
  perm_clock    phase 2*pi*k*s(a)/(p-1), s = a random bijection (same format, no algebraic meaning; control)

  python pe_exp13.py --task mod_mul --pe learned,dlog10_clock --seeds 5 --frac 0.3 --out r.csv
"""
import argparse, csv, math, os, random, time
import torch, torch.nn as nn, torch.nn.functional as F

P_MOD = 109
H = 8                                         # harmonics
D, HID = 128, 256
ALL_PE = ["learned", "value_clock", "dlog10_clock", "dlog6_clock", "perm_clock"]


def dlog_table(g, p):
    t = [None] * p
    x = 1
    for k in range(p - 1):
        assert t[x] is None, f"{g} is not a primitive root mod {p}"
        t[x] = k; x = x * g % p
    return t


def coord(pe, p, seed):
    """Return (coordinate per residue, period N) for clock embeddings."""
    if pe == "value_clock":
        return list(range(p)), p
    if pe in ("dlog10_clock", "dlog6_clock"):
        t = dlog_table(10 if pe == "dlog10_clock" else 6, p)
        return [0 if v is None else v for v in t], p - 1
    if pe == "perm_clock":
        s = list(range(p - 1)); random.Random(7000 + seed).shuffle(s)
        return [0] + s, p - 1
    raise ValueError(pe)


class Embed(nn.Module):
    def __init__(self, pe, p, seed):
        super().__init__()
        self.pe = pe
        if pe == "learned":
            self.tab = nn.Embedding(p, D)
        else:
            c, N = coord(pe, p, seed)
            c = torch.tensor(c, dtype=torch.float32)[:, None]
            k = torch.arange(1, H + 1, dtype=torch.float32)[None, :]
            ang = 2 * math.pi * k * c / N
            zero = (torch.arange(p) == 0).float()[:, None]
            self.register_buffer("feat", torch.cat([torch.sin(ang), torch.cos(ang), zero], 1), persistent=False)
            self.proj = nn.Linear(2 * H + 1, D)

    def forward(self, a):
        return self.tab(a) if self.pe == "learned" else self.proj(self.feat[a])


class Net(nn.Module):
    def __init__(self, pe, p, seed):
        super().__init__()
        self.emb = Embed(pe, p, seed)
        self.fc1, self.fc2 = nn.Linear(2 * D, HID), nn.Linear(HID, p)

    def forward(self, a, b):
        return self.fc2(F.relu(self.fc1(torch.cat([self.emb(a), self.emb(b)], -1))))


def data(task, p):
    lo = 1 if task == "mod_mul" else 0
    a, b = torch.meshgrid(torch.arange(lo, p), torch.arange(lo, p), indexing="ij")
    a, b = a.reshape(-1), b.reshape(-1)
    y = (a * b) % p if task == "mod_mul" else (a + b) % p
    return a, b, y


def run_one(task, pe, seed, steps, frac, p):
    torch.manual_seed(seed); random.seed(seed)
    a, b, y = data(task, p)
    perm = torch.randperm(len(y), generator=torch.Generator().manual_seed(9000 + seed))
    ntr = int(frac * len(y)); tr, te = perm[:ntr], perm[ntr:]
    model = Net(pe, p, seed)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, betas=(0.9, 0.98), weight_decay=1.0)
    s99, t0 = "", time.time()
    curve = []
    for step in range(1, steps + 1):
        model.train()
        loss = F.cross_entropy(model(a[tr], b[tr]), y[tr])
        opt.zero_grad(); loss.backward(); opt.step()
        if step % 50 == 0:
            model.eval()
            with torch.no_grad():
                acc = (model(a[te], b[te]).argmax(-1) == y[te]).float().mean().item()
            curve.append(round(acc, 3))
            if s99 == "" and acc >= 0.99:
                s99 = step
    model.eval()
    with torch.no_grad():
        te_acc = (model(a[te], b[te]).argmax(-1) == y[te]).float().mean().item()
        tr_acc = (model(a[tr], b[tr]).argmax(-1) == y[tr]).float().mean().item()
    return dict(task=task, pe=pe, seed=seed, p=p, frac=frac, steps=steps, n_train=ntr, steps_to99=s99,
                test_acc=round(te_acc, 4), train_acc=round(tr_acc, 4), seconds=round(time.time() - t0, 1),
                curve_every50=" ".join(map(str, curve)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", default="mod_mul")
    ap.add_argument("--pe", default=",".join(ALL_PE))
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--seed-start", type=int, default=0)
    ap.add_argument("--steps", type=int, default=6000)
    ap.add_argument("--frac", type=float, default=0.3)
    ap.add_argument("--p", type=int, default=P_MOD)
    ap.add_argument("--out", required=True)
    x = ap.parse_args()
    torch.set_num_threads(int(os.environ.get("PE_THREADS", "2")))
    new = not os.path.exists(x.out)
    with open(x.out, "a", newline="") as f:
        w = None
        for task in x.task.split(","):
            for pe in x.pe.split(","):
                for s in range(x.seed_start, x.seed_start + x.seeds):
                    r = run_one(task, pe, s, x.steps, x.frac, x.p)
                    if w is None:
                        w = csv.DictWriter(f, fieldnames=list(r)); new and w.writeheader()
                    w.writerow(r); f.flush()
                    print(task, pe, s, "frac", x.frac, "to99", r["steps_to99"], "test", r["test_acc"], f"{r['seconds']}s", flush=True)


if __name__ == "__main__":
    main()

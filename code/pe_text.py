"""
Real-text check: does a clock-based position encoding still fit when the model reads real English?

A tiny causal transformer (same one as pe_experiment.py) learns to predict the next character
of a book. It trains on 64-character pieces, then is tested on pieces of 256 characters it never
saw. We report the average error (cross-entropy loss, lower = better) separately for the first 64
positions (the "home" range) and for positions 64-127 and 128-255 (beyond the training length).

Needs pe_experiment.py in the same folder.   Default text: opticks.txt (public domain).
"""
import argparse, csv, math, os, random, statistics as st, time
import torch, torch.nn.functional as F
import pe_experiment as P

TRAIN_LEN, TEST_LEN = 64, 256
BUCKETS = [("0-63", 0, 64), ("64-127", 64, 128), ("128-255", 128, 256)]
ALL_PE = ["sinusoidal", "learned", "rope", "nope", "sin_lin", "prime_clock",
          "smooth_random_clock", "nonreptend_clock"]


def load(path):
    text = open(path, encoding="utf-8", errors="ignore").read()
    chars = sorted(set(text))
    idx = {c: i for i, c in enumerate(chars)}
    data = torch.tensor([idx[c] for c in text], dtype=torch.long)
    cut = int(len(data) * 0.9)
    return data[:cut], data[cut:], len(chars)


def windows(data, n, L, device, gen=None, offset_max=0):
    starts = torch.randint(0, len(data) - L - 1, (n,), generator=gen)
    ix = starts[:, None] + torch.arange(L + 1)[None, :]
    chunk = data[ix].to(device)
    return chunk[:, :-1], chunk[:, 1:]


@torch.no_grad()
def evaluate(model, val, device, n=512):
    model.eval()
    gen = torch.Generator().manual_seed(12345)          # same validation pieces for every encoding
    sums = {b[0]: 0.0 for b in BUCKETS}; cnt = {b[0]: 0 for b in BUCKETS}
    for _ in range(n // 128):
        x, y = windows(val, 128, TEST_LEN, device, gen)
        loss = F.cross_entropy(model(x).reshape(-1, P.VOCAB), y.reshape(-1), reduction="none").view(128, TEST_LEN)
        for name, a, b in BUCKETS:
            sums[name] += loss[:, a:b].sum().item(); cnt[name] += loss[:, a:b].numel()
    return {k: sums[k] / cnt[k] for k in sums}


def run_one(pe, seed, steps, device, d, layers, batch, offset_max, train, val):
    assert TRAIN_LEN + offset_max <= P.MAX_LEN
    torch.manual_seed(seed); random.seed(seed)
    model = P.TinyGPT(pe, d=d, layers=layers, seed=seed).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=0.01)
    gen = torch.Generator().manual_seed(1000 + seed)
    t0 = time.time()
    for step in range(steps):
        for g in opt.param_groups:
            g["lr"] = 2e-3 * 0.5 * (1 + math.cos(math.pi * step / steps))
        model.train()
        x, y = windows(train, batch, TRAIN_LEN, device, gen)
        off = torch.randint(0, offset_max + 1, (batch,), device=device) if offset_max > 0 else None
        loss = F.cross_entropy(model(x, off).reshape(-1, P.VOCAB), y.reshape(-1))
        opt.zero_grad(); loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
    res = evaluate(model, val, device)
    return res, time.time() - t0


def summarize(path):
    rows = list(csv.DictReader(open(path)))
    print("average next-character error (lower is better), mean +/- std over seeds")
    print(f"  {'encoding':<20s}" + "".join(f"{b[0]:>16s}" for b in BUCKETS) + f"{'beyond-vs-home':>16s}")
    for pe in dict.fromkeys(r["pe"] for r in rows):
        rs = [r for r in rows if r["pe"] == pe]
        cells, means = [], {}
        for name, _, _ in BUCKETS:
            v = [float(r[name]) for r in rs]
            means[name] = st.mean(v)
            cells.append(f"{st.mean(v):.3f}+/-{(st.stdev(v) if len(v) > 1 else 0):.3f}")
        print(f"  {pe:<20s}" + "".join(f"{c:>16s}" for c in cells) + f"{means['128-255'] - means['0-63']:>+16.3f}")
    print("\n'beyond-vs-home' = how much worse the model does at positions 128-255 than at 0-63 (smaller = holds up better).")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--text", default="opticks.txt")
    ap.add_argument("--pe", default=",".join(ALL_PE))
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--steps", type=int, default=3000)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--d", type=int, default=64)
    ap.add_argument("--layers", type=int, default=2)
    ap.add_argument("--offset-max", type=int, default=108)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--out", default="results_text.csv")
    ap.add_argument("--summarize", default=None)
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    if a.summarize:
        summarize(a.summarize); return
    if a.smoke:
        a.seeds, a.steps = 1, 150
    train, val, V = load(a.text)
    P.VOCAB = V
    print(f"text: {a.text}  characters: {len(train)+len(val):,}  distinct symbols: {V}  device: {a.device}")
    pes = a.pe.split(",")
    total, n = len(pes) * a.seeds, 0
    new = not os.path.exists(a.out)
    with open(a.out, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["pe", "seed", "steps", "offset_max"] + [b[0] for b in BUCKETS])
        if new: w.writeheader()
        for pe in pes:
            for seed in range(a.seeds):
                n += 1
                res, secs = run_one(pe, seed, a.steps, a.device, a.d, a.layers, a.batch, a.offset_max, train, val)
                w.writerow(dict(pe=pe, seed=seed, steps=a.steps, offset_max=a.offset_max, **res)); f.flush()
                print(f"[{n}/{total}] {pe:<20s} seed{seed}  home={res['0-63']:.3f}  64-127={res['64-127']:.3f}  128-255={res['128-255']:.3f}  ({secs:.0f}s)", flush=True)
    summarize(a.out)


if __name__ == "__main__":
    main()

"""
Experiment 12, real-text part: rotary variants from pe_exp12.py on character-level English (opticks.txt).
Same data split and model as pe_text.py; train on 64-character pieces, evaluate 512-character pieces.
Loss (cross-entropy, nats per character, lower = better) reported in buckets 0-63, 64-127, 128-255, 256-511.
--task is accepted and ignored (so run_parallel.py can drive it).

  python pe_exp12_text.py --pe rope,rope_prime --seeds 3 --steps 3000 --out results_exp12_text.csv
"""
import argparse, csv, math, os, random, time
import torch, torch.nn.functional as F
import pe_exp12                       # registers rotary variants
import pe_experiment as P
import pe_text as T

TEST_LEN = 512
BUCKETS = [("0-63", 0, 64), ("64-127", 64, 128), ("128-255", 128, 256), ("256-511", 256, 512)]


@torch.no_grad()
def evaluate(model, val, device, n=256, bs=32):
    model.eval()
    gen = torch.Generator().manual_seed(12345)        # identical validation pieces for every encoding
    sums = {b[0]: 0.0 for b in BUCKETS}; cnt = {b[0]: 0 for b in BUCKETS}
    for _ in range(n // bs):
        x, y = T.windows(val, bs, TEST_LEN, device, gen)
        loss = F.cross_entropy(model(x).reshape(-1, P.VOCAB), y.reshape(-1), reduction="none").view(bs, TEST_LEN)
        for name, a, b in BUCKETS:
            sums[name] += loss[:, a:b].sum().item(); cnt[name] += loss[:, a:b].numel()
    return {k: round(sums[k] / cnt[k], 5) for k in sums}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", default="text")
    ap.add_argument("--text", default="opticks.txt")
    ap.add_argument("--pe", required=True)
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--seed-start", type=int, default=0)
    ap.add_argument("--steps", type=int, default=3000)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    torch.set_num_threads(int(os.environ.get("PE_THREADS", "2")))
    train, val, V = T.load(a.text)
    P.VOCAB = V
    new = not os.path.exists(a.out)
    with open(a.out, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["task", "pe", "seed", "steps", "rope_wavelengths", "seconds"] + [b[0] for b in BUCKETS])
        if new: w.writeheader()
        for pe in a.pe.split(","):
            for seed in range(a.seed_start, a.seed_start + a.seeds):
                torch.manual_seed(seed); random.seed(seed)
                model = P.TinyGPT(pe, d=64, layers=2, seed=seed)
                opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=0.01)
                gen = torch.Generator().manual_seed(1000 + seed)
                t0 = time.time()
                for step in range(a.steps):
                    for g in opt.param_groups:
                        g["lr"] = 2e-3 * 0.5 * (1 + math.cos(math.pi * step / a.steps))
                    model.train()
                    x, y = T.windows(train, a.batch, T.TRAIN_LEN, "cpu", gen)
                    loss = F.cross_entropy(model(x).reshape(-1, P.VOCAB), y.reshape(-1))
                    opt.zero_grad(); loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
                res = evaluate(model, val, "cpu")
                wl = model.__dict__.get("rope_wavelengths")
                w.writerow(dict(task="text", pe=pe, seed=seed, steps=a.steps, seconds=round(time.time() - t0, 1),
                                rope_wavelengths=" ".join(str(round(x, 2)) for x in wl) if wl else "", **res)); f.flush()
                print(pe, seed, res, flush=True)


if __name__ == "__main__":
    main()

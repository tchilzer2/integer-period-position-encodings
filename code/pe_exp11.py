"""
Experiment 11: absolute-phase tasks WITH phase-coverage training (random start offsets for every encoding).

Experiments 8-10 trained on positions 0-63 only. Experiment 2 had already shown that clocks extrapolate only
when every clock phase is seen in training (random start offsets). Here the labels are defined on the TRUE
absolute position (offset included), training rows start at a random offset in [0, offset_max], and evaluation
starts at position 0 out to length 512.

Tasks
  abs84_off       label = 1 if (pos mod 84) < 42 else 0; tokens are noise           (chance ~ .50)
  gated_copy_off  label = token 7 back if (pos mod 28) < 14, else token 3 back       (chance ~ .10)
Encodings: everything in pe_experiment / pe_alibi / pe_hybrid, plus
  sinlin_alibi    sin_lin clocks (non-integer geometric periods) at the input + plain ALiBi in attention (control)

  python pe_exp11.py --task abs84_off --pe alibi,prime_clock --seeds 5 --steps 2000 --offset-max 108 --out r.csv
"""
import math, random, sys, time, csv, statistics as st
import torch, torch.nn.functional as F
import pe_hybrid                       # loads pe_alibi too
import pe_experiment as P

P.TEST_LENS[:] = [64, 128, 256, 512]
P.MAX_LEN = 512

# ------------------------------------------------------------------ extra encoding: sin_lin + ALiBi
_gp = P.get_periods
def get_periods(pe, seed):
    if pe == "sinlin_alibi":
        return _gp("sin_lin", seed)
    return _gp(pe, seed)
P.get_periods = get_periods

_Hy = P.TinyGPT
class Exp11GPT(_Hy):
    def __init__(self, pe, d=64, layers=2, heads=4, seed=0):
        super().__init__(pe, d=d, layers=layers, heads=heads, seed=seed)
        if pe == "sinlin_alibi":
            self.blocks = torch.nn.ModuleList([pe_hybrid.LapBlock(d, heads, False, None) for _ in range(layers)])
P.TinyGPT = Exp11GPT
for n in ["sinlin_alibi"]:
    if n not in P.ALL_PE:
        P.ALL_PE.append(n)

# ------------------------------------------------------------------ tasks on absolute position
_old_mb = P.make_batch
def make_batch(task, B, L, device, off=None):
    o = off if off is not None else torch.zeros(B, dtype=torch.long, device=device)
    pos = torch.arange(L, device=device)[None, :] + o[:, None]                  # (B, L) absolute positions
    if task == "abs84_off":
        x = torch.randint(0, P.VOCAB, (B, L), device=device)
        return x, ((pos % 84) < 42).long()
    if task == "gated_copy_off":
        x = torch.randint(0, P.VOCAB, (B, L), device=device)
        gap = torch.where((pos % 28) < 14, 7, 3)                                 # (B, L)
        t = torch.arange(L, device=device)[None, :].expand(B, L)
        src = (t - gap).clamp(min=0)
        y = torch.gather(x, 1, src)
        y[t < 7] = -100                                                          # same masking as experiment 9
        return x, y
    return _old_mb(task, B, L, device, off)
P.make_batch = make_batch
for _t in ("abs84_off", "gated_copy_off"):
    if _t not in P.ALL_TASKS:
        P.ALL_TASKS.append(_t)

# ------------------------------------------------------------------ memory-safe evaluation at long lengths
@torch.no_grad()
def evaluate(model, task, L, device, n=512):
    model.eval()
    bs = max(16, min(128, 128 * 128 // L))
    hit_all = tot_all = hit_new = tot_new = 0
    done = 0
    while done < n:
        x, y = P.make_batch(task, bs, L, device)
        pred = model(x).argmax(-1)
        mask = y != -100
        ok = (pred == y) & mask
        hit_all += ok.sum().item(); tot_all += mask.sum().item()
        if L > P.TRAIN_LEN:
            hit_new += ok[:, P.TRAIN_LEN:].sum().item(); tot_new += mask[:, P.TRAIN_LEN:].sum().item()
        done += bs
    return hit_all / max(tot_all, 1), (hit_new / tot_new if tot_new else float("nan"))
P.evaluate = evaluate

# ------------------------------------------------------------------ training with offsets + steps-to-.90
def run_one(task, pe, seed, steps, device, d, layers, batch, offset_max=0):
    torch.manual_seed(seed); random.seed(seed)
    model = P.TinyGPT(pe, d=d, layers=layers, seed=seed).to(device)
    nparams = sum(p.numel() for p in model.parameters())
    opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=0.01)
    t0, loss_val, s90 = time.time(), float("nan"), ""
    for step in range(steps):
        for g in opt.param_groups:
            g["lr"] = 2e-3 * 0.5 * (1 + math.cos(math.pi * step / steps))
        model.train()
        off = torch.randint(0, offset_max + 1, (batch,), device=device) if offset_max > 0 else None
        x, y = P.make_batch(task, batch, P.TRAIN_LEN, device, off)
        loss = F.cross_entropy(model(x, off).reshape(-1, P.VOCAB), y.reshape(-1), ignore_index=-100)
        opt.zero_grad(set_to_none=True); loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
        if step % 50 == 0 or step == steps - 1:
            loss_val = loss.item()
        if s90 == "" and (step + 1) % 200 == 0:
            if evaluate(model, task, P.TRAIN_LEN, device, n=256)[0] >= 0.90:
                s90 = step + 1
    secs = time.time() - t0
    per = getattr(model.pos, "periods", None) or []
    lap = getattr(model, "lap_periods", None)
    rows = []
    for L in P.TEST_LENS:
        a_all, a_new = evaluate(model, task, L, device)
        rows.append(dict(task=task, pe=pe, seed=seed, steps=steps, offset_max=offset_max,
                         periods=' '.join(str(round(x, 1) if isinstance(x, float) else x) for x in per),
                         lap_periods=' '.join(str(x) for x in lap) if lap else "",
                         train_len=P.TRAIN_LEN, test_len=L, acc_all=round(a_all, 4),
                         acc_beyond=round(a_new, 4) if a_new == a_new else "", train_loss=round(loss_val, 4),
                         params=nparams, seconds=round(secs, 1), device=str(device), steps_to90=s90))
    return rows
P.run_one = run_one

if __name__ == "__main__":
    torch.set_num_threads(int(__import__("os").environ.get("PE_THREADS", "2")))
    P.main()

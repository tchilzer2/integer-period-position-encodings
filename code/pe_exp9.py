"""
Experiment 9: does your clock + distance beat ALiBi where ALiBi can be beaten?
Ladder: alibi | prime_clock | clock_alibi | clock_lap | clock_lap_rand   (from pe_hybrid.py)
Tasks (positions counted from 0, NO --offset-max):
  abs84       : absolute-phase square wave, cycle 84 (needs clocks; from experiment 8)
  gated_copy  : label at t = token seen 7 back if (t % 28) < 14, else token seen 3 back.
                Needs BOTH absolute phase (which rule is active) AND look-back distance.
                DISCLOSURE: I designed this task to need both ingredients, so it favors a hybrid by design.
                abs84 and the earlier copy tasks are the neutral checks.
Test lengths: 64 (train), 128, 256, 512.
Extra measure: steps_to90 = first checkpoint (every 200 steps) where accuracy at length 64 >= 0.90 (blank = never).
  python pe_exp9.py --task gated_copy --pe alibi,prime_clock,clock_alibi,clock_lap,clock_lap_rand --seeds 5 --steps 2000 --out results_exp9_gated.csv
  python pe_exp9.py --steps90 results_exp9_gated.csv      (extra table: steps to reach .90)
Add  --d 128 --layers 4  for the larger model.
"""
import sys, math, time, random, csv, statistics as st
import torch, torch.nn.functional as F
import pe_hybrid                      # also loads pe_alibi
import pe_experiment as P

P.TEST_LENS[:] = [64, 128, 256, 512]
P.MAX_LEN = 512

GAP_A, GAP_B, CYC = 7, 3, 28
_old_mb = P.make_batch
def make_batch(task, B, L, device, off=None):
    if task == "abs84":
        x = torch.randint(0, P.VOCAB, (B, L), device=device)
        t = torch.arange(L, device=device)
        return x, ((t % 84) < 42).long()[None, :].expand(B, L).clone()
    if task == "gated_copy":
        x = torch.randint(0, P.VOCAB, (B, L), device=device)
        t = torch.arange(L, device=device)
        y = torch.full((B, L), -100, dtype=torch.long, device=device)
        for tt in range(GAP_A, L):
            y[:, tt] = x[:, tt - (GAP_A if (tt % CYC) < CYC // 2 else GAP_B)]
        return x, y
    return _old_mb(task, B, L, device, off)
P.make_batch = make_batch
for _t in ("abs84", "gated_copy"):
    if _t not in P.ALL_TASKS:
        P.ALL_TASKS.append(_t)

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
        x, y = P.make_batch(task, batch, P.TRAIN_LEN, device)
        loss = F.cross_entropy(model(x).reshape(-1, P.VOCAB), y.reshape(-1), ignore_index=-100)
        opt.zero_grad(set_to_none=True); loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
        if step % 50 == 0 or step == steps - 1:
            loss_val = loss.item()
        if s90 == "" and (step + 1) % 200 == 0:
            if P.evaluate(model, task, P.TRAIN_LEN, device, n=256)[0] >= 0.90:
                s90 = step + 1
    secs = time.time() - t0
    rows = []
    for L in P.TEST_LENS:
        a_all, a_new = P.evaluate(model, task, L, device)
        rows.append(dict(task=task, pe=pe, seed=seed, steps=steps, offset_max=0,
                         periods=' '.join(str(round(x, 1) if isinstance(x, float) else x) for x in (model.pos.periods or [])),
                         train_len=P.TRAIN_LEN, test_len=L, acc_all=round(a_all, 4),
                         acc_beyond=round(a_new, 4) if a_new == a_new else "", train_loss=round(loss_val, 4),
                         params=nparams, seconds=round(secs, 1), device=str(device), steps_to90=s90))
    return rows
P.run_one = run_one

def steps90(path):
    by = {}
    for r in csv.DictReader(open(path)):
        if int(r["test_len"]) == P.TRAIN_LEN:
            by.setdefault((r["task"], r["pe"]), []).append(r["steps_to90"])
    print(f"{'task':<12}{'encoding':<18}{'reached .90':<13}{'mean steps (of those that did)'}")
    for (t, pe), v in by.items():
        ok = [int(x) for x in v if x != ""]
        print(f"{t:<12}{pe:<18}{len(ok)}/{len(v):<10}{(round(st.mean(ok)) if ok else '-')}")

if __name__ == "__main__":
    if "--steps90" in sys.argv:
        steps90(sys.argv[sys.argv.index("--steps90") + 1])
    else:
        P.main()

"""
Run many (task, encoding, seed) jobs of an experiment script in parallel, one process per job, then merge the
per-job CSVs into one results file (sorted, so the file does not depend on finishing order).

  python run_parallel.py --script pe_exp11.py --tasks abs84_off,gated_copy_off --pes alibi,prime_clock \
         --seeds 5 --workers 7 --out results_exp11.csv -- --steps 2000 --offset-max 108
Everything after "--" is passed unchanged to the experiment script.
"""
import argparse, csv, os, subprocess, sys, time
from concurrent.futures import ThreadPoolExecutor

ap = argparse.ArgumentParser()
ap.add_argument("--script", required=True)
ap.add_argument("--tasks", required=True)
ap.add_argument("--pes", required=True)
ap.add_argument("--seeds", type=int, default=5)
ap.add_argument("--seed-start", type=int, default=0)
ap.add_argument("--workers", type=int, default=7)
ap.add_argument("--threads", type=int, default=2)
ap.add_argument("--out", required=True)
ap.add_argument("--task-flag", default="--task")
if "--" in sys.argv:
    i = sys.argv.index("--"); own, extra = sys.argv[1:i], sys.argv[i + 1:]
else:
    own, extra = sys.argv[1:], []
a = ap.parse_args(own)

tmp = os.path.join("runs_tmp", os.path.splitext(os.path.basename(a.out))[0])
os.makedirs(tmp, exist_ok=True)
jobs = [(t, pe, s) for t in a.tasks.split(",") for pe in a.pes.split(",")
        for s in range(a.seed_start, a.seed_start + a.seeds)]
env = dict(os.environ, PE_THREADS=str(a.threads), OMP_NUM_THREADS=str(a.threads), MKL_NUM_THREADS=str(a.threads))
t0 = time.time(); done = [0]

def run(job):
    t, pe, s = job
    out = os.path.join(tmp, f"{t}__{pe}__{s}.csv")
    if os.path.exists(out) and os.path.getsize(out) > 0:
        done[0] += 1; return out, 0
    part = out + ".part"
    if os.path.exists(part): os.remove(part)
    cmd = [sys.executable, a.script, a.task_flag, t, "--pe", pe, "--seeds", "1", "--seed-start", str(s),
           "--out", part] + extra
    r = subprocess.run(cmd, env=env, capture_output=True, text=True)
    if r.returncode == 0:
        os.replace(part, out)
    done[0] += 1
    print(f"[{done[0]}/{len(jobs)}] {t} {pe} seed{s} rc={r.returncode} ({time.time()-t0:.0f}s elapsed)", flush=True)
    if r.returncode != 0:
        print(r.stderr[-2000:], flush=True)
    return out, r.returncode

with ThreadPoolExecutor(a.workers) as ex:
    res = list(ex.map(run, jobs))
bad = [o for o, rc in res if rc != 0]
rows, fields = [], None
for o, rc in res:
    if rc == 0 and os.path.exists(o):
        with open(o) as f:
            rd = csv.DictReader(f); fields = fields or rd.fieldnames; rows += list(rd)
order = {pe: i for i, pe in enumerate(a.pes.split(","))}
rows.sort(key=lambda r: (r.get("task", ""), order.get(r.get("pe"), 99), int(r.get("seed", 0)), int(r.get("test_len", 0) or 0)))
with open(a.out, "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=fields); w.writeheader(); w.writerows(rows)
print(f"merged {len(rows)} rows into {a.out}; failed jobs: {len(bad)}; total {time.time()-t0:.0f}s")

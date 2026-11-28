"""Summaries for experiments 11-13: mean +/- population std over seeds, per task, encoding and test length.
  python summarize_v2.py results_exp11.csv            (also accepts a runs_tmp/<name> folder of per-job CSVs)
  python summarize_v2.py results_exp13_frac30.csv     (detects the experiment-13 format)
  python summarize_v2.py results_exp12_text.csv       (detects the text format)
"""
import csv, glob, os, statistics as st, sys
from collections import defaultdict


def load(path):
    files = sorted(glob.glob(os.path.join(path, "*.csv"))) if os.path.isdir(path) else [path]
    rows = []
    for f in files:
        with open(f) as h:
            rows += list(csv.DictReader(h))
    return rows


def ms(v):
    return f"{st.mean(v):.3f}±{(st.pstdev(v) if len(v) > 1 else 0):.3f}"


def main(path):
    rows = load(path)
    if not rows:
        print("no rows"); return
    order = list(dict.fromkeys(r["pe"] for r in rows))
    if "steps_to99" in rows[0]:                                         # experiment 13
        print(f"{path}: steps to test acc >= .99 (n reached / n), final test accuracy")
        for task in dict.fromkeys(r["task"] for r in rows):
            print(f"\n {task}  (frac {rows[0]['frac']})")
            for pe in order:
                rs = [r for r in rows if r["task"] == task and r["pe"] == pe]
                if not rs: continue
                ok = [int(r["steps_to99"]) for r in rs if r["steps_to99"]]
                print(f"   {pe:<14} reached {len(ok)}/{len(rs)}  steps {('%.0f±%.0f' % (st.mean(ok), st.pstdev(ok))) if ok else '-':<12}"
                      f" test {ms([float(r['test_acc']) for r in rs])}  train {ms([float(r['train_acc']) for r in rs])}")
        return
    if "256-511" in rows[0]:                                            # experiment 12 text
        b = ["0-63", "64-127", "128-255", "256-511"]
        print(f"{path}: next-character loss in nats (lower is better)")
        print("   " + f"{'encoding':<15}" + "".join(f"{x:>16}" for x in b))
        for pe in order:
            rs = [r for r in rows if r["pe"] == pe]
            print(f"   {pe:<15}" + "".join(f"{ms([float(r[x]) for r in rs]):>16}" for x in b) + f"   n={len(rs)}")
        return
    agg = defaultdict(list); s90 = defaultdict(list)
    for r in rows:
        v = r["acc_beyond"] if r["acc_beyond"] != "" else r["acc_all"]
        agg[(r["task"], r["pe"], int(r["test_len"]))].append(float(v))
        if int(r["test_len"]) == 64 and "steps_to90" in r:
            s90[(r["task"], r["pe"])].append(r["steps_to90"])
    lens = sorted({k[2] for k in agg})
    print(f"{path}: accuracy beyond the training length (len 64 = all positions); mean ± std over seeds")
    for task in dict.fromkeys(r["task"] for r in rows):
        print(f"\n {task}")
        print("   " + f"{'encoding':<16}" + "".join(f"{'len' + str(L):>14}" for L in lens) + "   to.90  n")
        for pe in order:
            if (task, pe, lens[0]) not in agg: continue
            cells = "".join(f"{ms(agg[(task, pe, L)]):>14}" if (task, pe, L) in agg else " " * 14 for L in lens)
            ok = [int(x) for x in s90.get((task, pe), []) if x]
            n = len(agg[(task, pe, lens[0])])
            print(f"   {pe:<16}{cells}   {len(ok)}/{n}")


if __name__ == "__main__":
    for p in sys.argv[1:]:
        main(p)

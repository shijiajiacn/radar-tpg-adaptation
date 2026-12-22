"""Derived v11/v11b numbers used in the paper (from the verified result files only)."""
import csv, json, numpy as np
R = list(csv.DictReader(open("v11bres/x/results_v11b/per_run_v11b.csv")))
def scene(m, f): return 100 * np.mean([float(r["acc_k5"]) for r in R if r["set"] == "own" and r["method"] == m and int(r["scene"]) == f])
print("TC-SHOT - ROID_ext per scene H1..H4:", " ".join(f"{scene('tcshot', f) - scene('roid_ext', f):+.2f}" for f in range(4)))
print("ROID_ext worst scene:", f"{min(scene('roid_ext', f) for f in range(4)):.2f}")
s11 = json.load(open("v11res/x/results_v11/selection_roid.json"))["selected"]
ad = [v for v in s11.values() if v["rounds"] > 0]
print("v11: lr 1e-3 chosen in", sum(v["args"][1] == "1e-3" for v in ad), "of", len(ad), "adapted cells")
s = json.load(open("v11bres/x/results_v11b/selection_roid_ext.json"))["selected"]
print("v11b: lr 1e-2 chosen in", sum(v["rounds"] > 0 and v["args"][1] == "1e-2" for v in s.values()), "of", len(s), "cells")
for k, lr in enumerate(["2.5e-4", "1e-3", "4e-3", "1e-2"]):
    print(f"inner mean lr {lr}: max over rounds {100 * max(np.mean([v['all'][f'c{k}_r{j}'] for v in s.values()]) for j in (1, 2, 3)):.2f}")
# grid-edge counts of the other methods (own-data LOSO selections, v8 / v9)
for f, tops in (("v8res/results_v8/selection_tta.json", {"tcshot": "0.0003", "shot": "0.0003", "tent": "0.001"}),
                ("v9res/own/results_v9/selection_d.json", {"sar": "0.001", "aad": "0.0003", "nrc": "0.0003"})):
    S = json.load(open(f))["selected"]
    for m, top in tops.items():
        v = [x for k, x in S.items() if k.split("|")[0] == m]
        ad = [x for x in v if x["rounds"] > 0]
        n = sum(x["args"][x["args"].index("--lr") + 1] == top for x in ad)
        print(f"{m}: largest lr {top} chosen in {n} of {len(ad)} adapted cells ({len(v)} cells)")

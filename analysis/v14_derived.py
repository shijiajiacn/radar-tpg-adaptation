"""v14 derived numbers for the paper (independent recompute of N1-N3 + descriptive). Usage: python scripts/v14_derived.py v14res v8res"""
import json, os, sys, itertools
import numpy as np
from scipy import stats
R = sys.argv[1]; V8 = sys.argv[2]
SC = {"gr_h2": 1, "gr_h3": 2, "gr_h4": 3, "zhj_h4": 3}
BB, RF = ("PN-GRU", "PCT-4D"), ("median", "tdasc")
sel = json.load(open(f"{V8}/results_v8/selection_tta.json"))["selected"]
err = []
def stream_acc(npz, k):
    d = np.load(npz, allow_pickle=False); P, y, rec, st = d["prob"].astype(float), d["y"], d["rec"], d["start"]
    hit = 0; n = 0; flips = 0; nf = 0
    for u in np.unique(rec):
        i = np.flatnonzero(rec == u); i = i[np.lexsort((st[i],))]
        p = P[i]; out = np.empty_like(p)
        for j in range(len(p)): out[j] = p[max(0, j - k + 1):j + 1].mean(0)
        hit += (out.argmax(1) == y[i]).sum(); n += len(i)
        a = p.argmax(1); flips += (a[1:] != a[:-1]).sum(); nf += len(a) - 1
    return hit / n, flips / max(nf, 1), len(np.unique(rec)), len(rec)
acc = {}; fl = {}
for t, b, r, s in itertools.product(SC, BB, RF, range(5)):
    g = SC[t]
    d0 = f"{R}/runs_v14/n_src/{t}/{b}__{r}__s{s}"
    m0 = json.load(open(d0 + "/result.json")); mk = json.load(open(d0 + "/v14.json"))
    if mk["target"] != t or m0["src"] != f"runs_v8/a_main_src/{b}__{r}__o{g}__s{s}" or m0["outer"] != g: err.append(d0)
    a, f, nr, nw = stream_acc(d0 + "/test_predictions.npz", 5); acc[("source", t, b, r, s)] = a; fl[(t, b, r, s)] = f
    for m in ("shot", "tcshot"):
        d1 = f"{R}/runs_v14/n_adapt/{t}/{m}__{b}__{r}__s{s}"; j = json.load(open(d1 + "/result.json")); c = sel[f"{m}|{b}|{r}|{g}"]
        ok = json.load(open(d1 + "/v14.json"))["target"] == t and j["src"] == m0["src"] and j["rounds"] == c["rounds"] and j["method"] == m
        if c["args"] and "--lr" in c["args"]: ok &= abs(j["lr"] - float(c["args"][c["args"].index("--lr") + 1])) < 1e-12
        if m == "tcshot": ok &= str(j["h"]) == c["args"][c["args"].index("--h") + 1]
        if not ok: err.append(d1)
        a1, _, nr1, nw1 = stream_acc(d1 + "/adapt_predictions_inductive.npz", 5)
        if (nr1, nw1) != (nr, nw): err.append(d1 + " windows")
        acc[(m, t, b, r, s)] = a1
print("metadata/config errors:", len(err), err[:5])
U = [(t, s) for t in SC for s in range(5)]
u = {m: np.array([np.mean([acc[(m, t, b, r, s)] for b in BB for r in RF]) for t, s in U]) for m in ("source", "shot", "tcshot")}
for m in u: print(m, round(100 * u[m].mean(), 2))
d1, d2 = u["tcshot"] - u["shot"], u["tcshot"] - u["source"]
p1, p2 = stats.wilcoxon(d1).pvalue, stats.wilcoxon(d2).pvalue
o = sorted([p1, p2]); h = {p1: min(1, 2 * o[0]) if p1 == o[0] else max(min(1, 2 * o[0]), o[1])}
print(f"N1 {100*d1.mean():+.2f} {int((d1>0).sum())}/20 p={p1:.4g} holm={min(1,2*p1) if p1<=p2 else max(min(1,2*p2),p1):.4g}")
print(f"N2 {100*d2.mean():+.2f} {int((d2>0).sum())}/20 p={p2:.4g} holm={min(1,2*p2) if p2<=p1 else max(min(1,2*p1),p2):.4g}")
x = [fl[(t, b, r, s)] for t, s in U for b in BB for r in RF]; gg = [acc[("tcshot", t, b, r, s)] - acc[("shot", t, b, r, s)] for t, s in U for b in BB for r in RF]
rho, p = stats.spearmanr(x, gg); print(f"N3 rho={rho:.3f} p={p:.3g} n={len(x)}; flip median {np.median(x):.3f}")
for t in SC:
    i = [k for k, (tt, _) in enumerate(U) if tt == t]
    print(t, *(round(100 * u[m][i].mean(), 2) for m in u), "tc-shot", f"{100*d1[i].mean():+.2f}", "per-seed", np.round(100*d1[i],2))
# sensitivity (descriptive): leave one set out
for t in SC:
    i = [k for k, (tt, _) in enumerate(U) if tt != t]
    print("without", t, f"{100*d1[i].mean():+.2f}", f"p={stats.wilcoxon(d1[i]).pvalue:.3g}")
# per cell
for b, r in itertools.product(BB, RF):
    dd = np.array([acc[("tcshot", t, b, r, s)] - acc[("shot", t, b, r, s)] for t, s in U]); print(b, r, f"{100*dd.mean():+.2f}")
# source-model collapse on the GR sets: share of windows assigned to the most frequent class, per run
for t in SC:
    sh = []
    for b, r, s in itertools.product(BB, RF, range(5)):
        p = np.load(f"{R}/runs_v14/n_src/{t}/{b}__{r}__s{s}/test_predictions.npz")["prob"].argmax(1)
        sh.append(np.bincount(p, minlength=8).max() / len(p))
    print(t, "top-class share of source predictions: min %.1f%% median %.1f%% max %.1f%%" % (100*min(sh), 100*np.median(sh), 100*max(sh)))
# per-set mean flip rate
for t in SC:
    print(t, "mean flip %.3f" % np.mean([fl[(t, b, r, s)] for b in BB for r in RF for s in range(5)]))

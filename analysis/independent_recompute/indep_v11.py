import json, os, sys, itertools, numpy as np
from scipy.stats import wilcoxon
X = sys.argv[1]; B = sys.argv[2]   # X = v11res/x, B = project root
own = f"{X}/own/runs_v11"
sel = json.load(open(f"{X}/results_v11/selection_roid.json"))["selected"]
BB, RR = ["PN-GRU","PCT-4D"], ["median","tdasc"]
# --- 1. selection recompute
bad = 0
for b, r, f in itertools.product(BB, RR, range(4)):
    cand = {}
    vs = sorted({d.split("__v")[-1] for d in os.listdir(f"{own}/r_select") if f"__{b}__{r}__o{f}__" in d})
    src = []
    for c in (0, 1):
        accs = {}
        for v in vs:
            R = json.load(open(f"{own}/r_select/roid__c{c}__{b}__{r}__o{f}__v{v}/result.json"))
            src.append(R["source_window"]["accuracy"])
            for t in R["transductive"]:
                accs.setdefault(t["round"], []).append(t["eval_acc"])
        for k, a in accs.items(): cand[f"c{c}_r{k}"] = np.mean(a)
    cand["none_r0"] = np.mean(src[:len(vs)])
    S = sel[f"roid|{b}|{r}|{f}"]
    best = max(cand, key=lambda k: cand[k])
    ok = all(abs(cand[k] - S["all"][k]) < 1e-9 for k in cand)
    chosen = "none_r0" if S["rounds"] == 0 else f"c{S['config']}_r{S['rounds']}"
    if not ok or abs(cand[best] - cand[chosen]) > 1e-12: bad += 1; print("SEL MISMATCH", b, r, f, best, chosen)
print("selection cells checked 16, mismatches", bad, "| inner vals", vs)
# --- 2. main runs use the selected hyper-parameters
lrs = {0: 2.5e-4, 1: 1e-3}; bad = 0
for b, r, f, s in itertools.product(BB, RR, range(4), range(5)):
    R = json.load(open(f"{own}/r_main/roid__{b}__{r}__o{f}__s{s}/result.json")); S = sel[f"roid|{b}|{r}|{f}"]
    if S["rounds"] == 0: ok = R.get("no_adaptation_selected", False)
    else: ok = R["rounds"] == S["rounds"] and abs(R["lr"] - lrs[S["config"]]) < 1e-12 and R["src"].endswith(f"{b}__{r}__o{f}__s{s}")
    bad += not ok
print("main runs checked 80, hyper-param mismatches", bad)
# --- 3. independent P11
def acc_k5(p):
    z = np.load(p, allow_pickle=False); P, y, rec, st = z["prob"].astype(np.float64), z["y"], z["rec"], z["start"]
    o = np.lexsort((st, rec)); P, y, rec = P[o], y[o], rec[o]; key = tuple(map(tuple, np.c_[rec, st][:, :]))
    Q = np.empty_like(P)
    for u in np.unique(rec):
        i = np.where(rec == u)[0]; c = np.cumsum(P[i], 0); c = np.vstack([np.zeros((1, P.shape[1])), c])
        n = np.arange(1, len(i) + 1); lo = np.maximum(0, n - 5); Q[i] = (c[n] - c[lo]) / (n - lo)[:, None]
    return (Q.argmax(1) == y).mean(), (rec, st[o], y)
def path(m, b, r, f, s):
    if m == "tcshot": return f"{B}/v8res/runs_v8/a_main_tta/tcshot__{b}__{r}__o{f}__s{s}/adapt_predictions_inductive.npz"
    if m == "shot": return f"{B}/v8res/runs_v8/a_main_tta/shot__{b}__{r}__o{f}__s{s}/adapt_predictions_inductive.npz"
    if m == "source": return f"{B}/v8res/runs_v8/a_main_src/{b}__{r}__o{f}__s{s}/test_predictions.npz"
    d = f"{own}/r_main/roid__{b}__{r}__o{f}__s{s}"
    return f"{d}/adapt_predictions_inductive.npz"
U = {m: np.zeros((4, 5)) for m in ("tcshot", "roid", "shot", "source")}
for f, s in itertools.product(range(4), range(5)):
    for m in U:
        vals = []
        for b, r in itertools.product(BB, RR):
            a, key = acc_k5(path(m, b, r, f, s))
            if m != "tcshot":
                _, k2 = acc_k5(path("tcshot", b, r, f, s)); assert all((x == z).all() for x, z in zip(key, k2))
            vals.append(a)
        U[m][f, s] = np.mean(vals)
d = (U["tcshot"] - U["roid"]).ravel()
print("means %:", {m: round(100 * U[m].mean(), 2) for m in U})
print("P11 TC-SHOT - ROID: %+.2f pp, pos %d/20, Wilcoxon p = %.3g" % (100 * d.mean(), (d > 0).sum(), wilcoxon(d).pvalue))
print("per-scene TC-ROID:", np.round(100 * (U["tcshot"] - U["roid"]).mean(1), 2), " neg unit:", np.argwhere((U["tcshot"] - U["roid"]) <= 0).tolist())

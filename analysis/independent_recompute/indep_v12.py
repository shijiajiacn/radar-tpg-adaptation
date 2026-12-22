"""Independent recompute of v12: selection from raw result.json files, then S12 units from raw npz."""
import json, sys, itertools, numpy as np
from collections import Counter
from scipy.stats import wilcoxon
B = sys.argv[1]; X = f"{B}/v12res/x"
BB = ["PN-GRU", "PCT-4D"]; REFS = ["median", "tdasc"]
GR = {"shot": [(None, 1e-4), (None, 3e-4), (None, 1e-3), (None, 3e-3)],
      "tcshot": [(1, 1e-4), (1, 3e-4), (2, 1e-4), (2, 3e-4), (1, 1e-3), (1, 3e-3), (2, 1e-3), (2, 3e-3)],
      "tent": [(None, 1e-4), (None, 1e-3), (None, 3e-3), (None, 1e-2)],
      "sar": [(None, 2.5e-4), (None, 1e-3), (None, 4e-3), (None, 1e-2)]}
NOLD = {"shot": 2, "tcshot": 4, "tent": 2, "sar": 2}

def sel_dir(set_, m, k, b, r, f, v):
    if k >= NOLD[m]:
        return f"{X}/{set_}/runs_v12/{'r' if set_ == 'own' else 'pm'}_select/{m}__c{k}__{b}__{r}__o{f}__v{v}"
    if set_ == "own":
        return f"{B}/v9res/own/runs_v9/d_select/{m}__c{k}__{b}__{r}__o{f}__v{v}" if m == "sar" else f"{B}/v8res/runs_v8/a_select_tta/{m}__c{k}__{b}__{r}__o{f}__v{v}"
    return f"{B}/v9res/pantomime/runs_v9/f_select/{m}__c{k}__{b}__{r}__o{f}__v{v}"

def select(set_, refs):
    out = {}
    for m, b, r, f in itertools.product(GR, BB, refs, range(4)):
        cand = {}; src = None
        for k, (h, lr) in enumerate(GR[m]):
            R = [json.load(open(sel_dir(set_, m, k, b, r, f, v) + "/result.json")) for v in range(4) if v != f]
            assert all(abs(x["lr"] - lr) < 1e-15 and x["rounds"] == 3 and (h is None or x["h"] == h) for x in R), (m, k)
            s = np.mean([x["source_window"]["accuracy"] for x in R]); assert src is None or abs(s - src) < 1e-12; src = s
            for j in range(3):
                cand[(k, j + 1)] = np.mean([x["transductive"][j]["window"]["accuracy"] for x in R])
        cand[(0, 0)] = src
        out[(m, b, r, f)] = max(cand, key=cand.get)
    return out

def acc_k5(p):
    z = np.load(p, allow_pickle=False); P, y, rec, st = z["prob"].astype(float), z["y"], z["rec"], z["start"]
    ok = np.zeros(len(y), bool)
    for u in np.unique(rec):
        i = np.where(rec == u)[0]; i = i[np.argsort(st[i], kind="stable")]
        c = np.vstack([np.zeros((1, P.shape[1])), np.cumsum(P[i], 0)]); n = np.arange(1, len(i) + 1); lo = np.maximum(0, n - 5)
        ok[i] = ((c[n] - c[lo]) / (n - lo)[:, None]).argmax(1) == y[i]
    return ok.mean()

def old_main(set_, m, b, r, f, s):
    if set_ == "own":
        if m in ("sar", "aad", "nrc"): return f"{B}/v9res/own/runs_v9/d_main/{m}__{b}__{r}__o{f}__s{s}"
        return f"{B}/v8res/runs_v8/a_main_tta/{m}__{b}__{r}__o{f}__s{s}"
    ver = "v9b" if f >= 2 else "v9"
    return f"{B}/{ver}res/pantomime/runs_{ver}/f_main/{m}__{b}__{r}__o{f}__s{s}"

def ext_main(set_, m, best, b, r, f, s):
    od = old_main(set_, m, b, r, f, s); R = json.load(open(od + "/result.json"))
    oldbest = (0, 0) if R.get("no_adaptation_selected") else None
    if oldbest is None:
        k = [i for i, (h, lr) in enumerate(GR[m][:NOLD[m]]) if abs(R["lr"] - lr) < 1e-15 and (h is None or R.get("h") == h)]
        assert len(k) == 1; oldbest = (k[0], R["rounds"])
    d = od if oldbest == best else f"{X}/{set_}/runs_v12/{'r' if set_ == 'own' else 'pm'}_main/{m}__{b}__{r}__o{f}__s{s}"
    R = json.load(open(d + "/result.json"))
    if best == (0, 0): assert R.get("no_adaptation_selected"), d
    else:
        h, lr = GR[m][best[0]]; assert R["rounds"] == best[1] and abs(R["lr"] - lr) < 1e-15 and (h is None or R["h"] == h), d
    return d, oldbest == best

for set_, refs, sj in (("own", REFS, "selection_v12.json"), ("pantomime", ["median"], "selection_v12_pm.json")):
    S = select(set_, refs); J = json.load(open(f"{X}/results_v12/{sj}"))["selected"]
    mism = sum(((0, 0) if J[f"{m}|{b}|{r}|{f}"]["rounds"] == 0 else (J[f"{m}|{b}|{r}|{f}"]["config"], J[f"{m}|{b}|{r}|{f}"]["rounds"])) != v for (m, b, r, f), v in S.items())
    print(f"[{set_}] selection cells {len(S)}, mismatches vs server json: {mism}")
    for m in GR:
        c = Counter("none" if v == (0, 0) else GR[m][v[0]][1] for (mm, *_), v in S.items() if mm == m); print("   ", m, dict(c))
    globals()["SEL_" + set_] = S

# ROID_ext paths (v11b rule)
def roid_ext(set_, b, r, f, s):
    tag = "r" if set_ == "own" else "pm"; LR = [2.5e-4, 1e-3, 4e-3, 1e-2]
    o = json.load(open(f"{B}/v11res/x/results_v11/selection_roid{'' if set_ == 'own' else '_pm'}.json"))["selected"][f"roid|{b}|{r}|{f}"]
    n = json.load(open(f"{B}/v11bres/x/results_v11b/selection_roid_ext{'' if set_ == 'own' else '_pm'}.json"))["selected"][f"roid|{b}|{r}|{f}"]
    key = lambda q: (0, 0) if q["rounds"] == 0 else (q["config"], q["rounds"])
    base = f"{B}/v11res/x/{set_}/runs_v11/{tag}_main" if key(o) == key(n) else f"{B}/v11bres/x/{set_}/runs_v11/{tag}_main_ext"
    return f"{base}/roid__{b}__{r}__o{f}__s{s}"

def units(set_, refs, meth):
    U = np.zeros((4, 5)); S = globals()["SEL_" + set_]
    for f, s in itertools.product(range(4), range(5)):
        a = []
        for b, r in itertools.product(BB, refs):
            if meth.endswith("_ext") and meth != "roid_ext":
                d, _ = ext_main(set_, meth[:-4], S[(meth[:-4], b, r, f)], b, r, f, s)
            elif meth == "roid_ext": d = roid_ext(set_, b, r, f, s)
            else: d = old_main(set_, meth, b, r, f, s)
            a.append(acc_k5(d + "/adapt_predictions_inductive.npz"))
        U[f, s] = np.mean(a)
    return U

def holm(ps):
    o = np.argsort(ps); adj = np.empty(len(ps)); run = 0
    for i, j in enumerate(o): run = max(run, min(1, (len(ps) - i) * ps[j])); adj[j] = run
    return adj

for set_, refs in (("own", REFS), ("pantomime", ["median"])):
    ms = ["tcshot_ext", "shot_ext", "roid_ext", "aad", "sar_ext", "nrc", "tent_ext", "tcshot", "shot", "sar", "tent"]
    U = {m: units(set_, refs, m) for m in ms}
    print(f"[{set_}] means", {m: round(100 * U[m].mean(), 2) for m in ms})
    print(f"[{set_}] per-scene tcshot_ext", np.round(100 * U["tcshot_ext"].mean(1), 2), "shot_ext", np.round(100 * U["shot_ext"].mean(1), 2))
    tests = [("tcshot_ext", "shot_ext"), ("tcshot_ext", "roid_ext"), ("tcshot_ext", "aad"), ("tcshot_ext", "sar_ext"), ("tcshot_ext", "nrc"),
             ("tcshot_ext", "tent_ext"), ("tcshot_ext", "tcshot"), ("shot_ext", "shot"), ("sar_ext", "sar"), ("tent_ext", "tent")]
    ps = []
    for x, y in tests:
        d = (U[x] - U[y]).ravel(); p = wilcoxon(d).pvalue if np.any(d != 0) else np.nan; ps.append(p)
        print(f"   {x}-{y}: {100 * d.mean():+.2f} pp pos {(d > 0).sum()}/20 p={p:.3g}")
    if set_ == "own": print("   S12c Holm:", np.round(holm(np.array(ps[2:5])), 6))

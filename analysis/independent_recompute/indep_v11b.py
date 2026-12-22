import json, os, sys, itertools, numpy as np
from scipy.stats import wilcoxon
B = sys.argv[1]; X11 = f"{B}/v11res/x"; X = f"{B}/v11bres/x"
LR = [2.5e-4, 1e-3, 4e-3, 1e-2]; BB = ["PN-GRU", "PCT-4D"]
def seldir(set_, tag, k, b, r, f, v):
    base = X11 if k < 2 else X
    return f"{base}/{set_}/runs_v11/{tag}_select/roid__c{k}__{b}__{r}__o{f}__v{v}/result.json"
def select(set_, tag, refs, selfile):
    S = json.load(open(selfile))["selected"]; bad = 0; out = {}
    for b, r, f in itertools.product(BB, refs, range(4)):
        cand = {}; src = None
        for k in range(4):
            R = [json.load(open(seldir(set_, tag, k, b, r, f, v))) for v in range(4) if v != f]
            assert all(abs(x["lr"] - LR[k]) < 1e-15 and x["rounds"] == 3 for x in R)
            src = np.mean([x["source_window"]["accuracy"] for x in R])
            for j in range(3): cand[(k, j + 1)] = np.mean([x["transductive"][j]["window"]["accuracy"] for x in R])
        cand[(0, 0)] = src
        best = max(cand, key=cand.get)            # dict order = c0r1..c3r3, none (ties -> first)
        s = S[f"roid|{b}|{r}|{f}"]
        mine = (0, 0) if s["rounds"] == 0 else (s["config"], s["rounds"])
        bad += mine != best; out[(b, r, f)] = best
    return out, bad, S
def acc_k5(p):
    z = np.load(p, allow_pickle=False); P, y, rec, st = z["prob"].astype(float), z["y"], z["rec"], z["start"]
    ok = np.zeros(len(y), bool)
    for u in np.unique(rec):
        i = np.where(rec == u)[0]; i = i[np.argsort(st[i], kind="stable")]
        c = np.vstack([np.zeros((1, P.shape[1])), np.cumsum(P[i], 0)]); n = np.arange(1, len(i) + 1); lo = np.maximum(0, n - 5)
        ok[i] = ((c[n] - c[lo]) / (n - lo)[:, None]).argmax(1) == y[i]
    return ok.mean(), (y, rec, st)
def ext_npz(set_, tag, sel, cell, b, r, f, s):
    best = sel[cell]; S = OLD[set_][f"roid|{b}|{r}|{f}"]
    old = (0, 0) if S["rounds"] == 0 else (S["config"], S["rounds"])
    d = f"{X11}/{set_}/runs_v11/{tag}_main" if best == old else f"{X}/{set_}/runs_v11/{tag}_main_ext"
    d += f"/roid__{b}__{r}__o{f}__s{s}"; R = json.load(open(d + "/result.json"))
    if best == (0, 0): assert R.get("no_adaptation_selected")
    else: assert R["rounds"] == best[1] and abs(R["lr"] - LR[best[0]]) < 1e-15, d
    return d + "/adapt_predictions_inductive.npz"
OLD = {"own": json.load(open(f"{X11}/results_v11/selection_roid.json"))["selected"],
       "pantomime": json.load(open(f"{X11}/results_v11/selection_roid_pm.json"))["selected"]}
so, bo, _ = select("own", "r", ["median", "tdasc"], f"{X}/results_v11b/selection_roid_ext.json")
sp, bp, _ = select("pantomime", "pm", ["median"], f"{X}/results_v11b/selection_roid_ext_pm.json")
from collections import Counter
print("selection mismatches own", bo, "pm", bp, "| own lr counts", Counter("none" if v == (0, 0) else LR[v[0]] for v in so.values()),
      "| pm", Counter("none" if v == (0, 0) else LR[v[0]] for v in sp.values()))
# own S11b
U = {m: np.zeros((4, 5)) for m in ("tc", "ext")}
for f, s in itertools.product(range(4), range(5)):
    a = {"tc": [], "ext": []}
    for b, r in itertools.product(BB, ["median", "tdasc"]):
        x, k1 = acc_k5(f"{B}/v8res/runs_v8/a_main_tta/tcshot__{b}__{r}__o{f}__s{s}/adapt_predictions_inductive.npz")
        e, k2 = acc_k5(ext_npz("own", "r", so, (b, r, f), b, r, f, s))
        assert all(np.array_equal(p, q) for p, q in zip(k1, k2)); a["tc"].append(x); a["ext"].append(e)
    U["tc"][f, s], U["ext"][f, s] = np.mean(a["tc"]), np.mean(a["ext"])
d = (U["tc"] - U["ext"]).ravel()
print("own: tc %.2f ext %.2f | S11b %+.2f pp pos %d/20 p=%.3g" % (100 * U["tc"].mean(), 100 * U["ext"].mean(), 100 * d.mean(), (d > 0).sum(), wilcoxon(d).pvalue))
print("own per-scene TC-ext", np.round(100 * (U["tc"] - U["ext"]).mean(1), 2))
# Pantomime
V = {m: np.zeros((4, 5)) for m in ("tc", "ext", "shot")}
for f, s in itertools.product(range(4), range(5)):
    ver = "v9b" if f >= 2 else "v9"; root = f"{B}/{ver}res/pantomime/runs_{ver}/f_main"
    for m in V:
        vals = []
        for b in BB:
            p = ext_npz("pantomime", "pm", sp, (b, "median", f), b, "median", f, s) if m == "ext" else f"{root}/{'tcshot' if m == 'tc' else 'shot'}__{b}__median__o{f}__s{s}/adapt_predictions_inductive.npz"
            vals.append(acc_k5(p)[0])
        V[m][f, s] = np.mean(vals)
for x, y in (("tc", "ext"), ("ext", "shot")):
    d = (V[x] - V[y]).ravel(); print("pm %s-%s %+.2f pp pos %d/20 p=%.3g" % (x, y, 100 * d.mean(), (d > 0).sum(), wilcoxon(d).pvalue))
print("pm means", {m: round(100 * V[m].mean(), 2) for m in V})

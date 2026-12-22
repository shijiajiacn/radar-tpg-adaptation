"""Independent check of v9 (v9res/ + v8res/): counts, npz vs result.json, labels/scenes vs recordings_v5, single-scene
isolation, routine eval-set identity, selections re-derived, run args vs selections, P5-P8 recomputed with an independent
causal smoother, plus Pantomime domain sizes. Run from the repo root."""
import glob, json, os, itertools
import numpy as np
from scipy.stats import wilcoxon
O, PM, V8 = "v9res/own", "v9res/pantomime", "v8res"
BB, RF, SC = ("PN-GRU", "PCT-4D"), ("median", "tdasc"), range(4)
PAIRS = [(f, s) for f in SC for s in range(5)]
V5 = np.load("data_v5/recordings_v5.npz", allow_pickle=False); LAB, GRP = V5["label"], V5["group"]
J = lambda p: json.load(open(p))
issues = []

def sm(p, k=5):
    z = np.load(p, allow_pickle=False); P, y, rec, st = z["prob"].astype(float), z["y"], z["rec"], z["start"]
    out = np.empty(len(y), int)
    for r in np.unique(rec):
        i = np.where(rec == r)[0]; i = i[np.argsort(st[i], kind="stable")]
        c = np.cumsum(P[i], 0); c = np.vstack([np.zeros((1, P.shape[1])), c])
        for j in range(len(i)):
            out[i[j]] = (c[j + 1] - c[max(0, j - k + 1)]).argmax()
    return (out == y).mean()

def raw(p):
    z = np.load(p, allow_pickle=False); return (z["prob"].argmax(1) == z["y"]).mean(), z

def own_npz(p, scene, acc_json=None):
    a, z = raw(p)
    if not np.array_equal(LAB[z["rec"]], z["y"]): issues.append(f"labels {p}")
    if not np.all(GRP[z["rec"]] == scene): issues.append(f"scene {p}")
    if acc_json is not None and abs(a - acc_json) > 1e-9: issues.append(f"npz vs json {p}")
    return z

def wil(d): return wilcoxon(d).pvalue
def holm(ps):
    o = np.argsort(ps); adj = np.empty(len(ps)); run = 0
    for r, i in enumerate(o): run = max(run, min(1, (len(ps) - r) * ps[i])); adj[i] = run
    return adj
def rep(name, d, p=None):
    p = wil(d) if p is None else p
    v = "BETTER" if d.mean() > 0 and p < .05 else "WORSE" if d.mean() < 0 and p < .05 else "n.s."
    print(f"{name}: {100*d.mean():+.2f} pp, {int((d>0).sum())}/{len(d)}, p={p:.3g} -> {v}")

for d, n in ((f"{O}/runs_v9/d_main", 240), (f"{O}/runs_v9/e_src", 72), (f"{O}/runs_v9/e_adapt", 144), (f"{O}/runs_v9/g_calib", 80),
             (f"{PM}/runs_v9/f_main_src", 40), (f"{PM}/runs_v9/f_main", 260)):
    m = len(glob.glob(f"{d}/*/result.json"))
    if m != n: issues.append(f"{d}: {m} != {n}")

# ---------------- D: selection re-derived, args, npz
sel = J(f"{O}/results_v9/selection_d.json")["selected"]
for key, c in sel.items():
    m, b, r, f = key.split("|"); f = int(f)
    xs = {}
    for p in glob.glob(f"{O}/runs_v9/d_select/{m}__c*__{b}__{r}__o{f}__v*/result.json"):
        x = J(p); k = int(os.path.basename(os.path.dirname(p)).split("__")[1][1:])
        if x["outer"] != f or x["val_group"] == f or x["protocol"] != "inner": issues.append(f"sel isolation {p}")
        xs.setdefault(k, []).append(x)
    sc = {}
    for k, L in xs.items():
        if len(L) != 3: issues.append(f"sel count {key} c{k}")
        sc[("none", 0)] = np.mean([x["source_window"]["accuracy"] for x in L])
        for j in range(len(L[0]["transductive"])):
            sc[(k, j + 1)] = np.mean([x["transductive"][j]["window"]["accuracy"] for x in L])
    best = max(sc.values()); ch = ("none", 0) if c["rounds"] == 0 else (c["config"], c["rounds"])
    if abs(sc[ch] - best) > 1e-12: issues.append(f"D selection {key}")
A, nzero = {}, []
for p in glob.glob(f"{O}/runs_v9/d_main/*/result.json"):
    d = os.path.dirname(p); m, b, r, f, s = os.path.basename(d).split("__"); f, s = int(f[1:]), int(s[1:])
    x = J(p); c = sel[f"{m}|{b}|{r}|{f}"]
    if x["rounds"] != c["rounds"]: issues.append(f"rounds {d}")
    if c["rounds"] == 0: nzero.append(f"{m}|{b}|{r}|{f}")
    else:
        a = c["args"]
        for fl, kk in (("--lr", "lr"), ("--K", "K"), ("--KK", "KK")):
            if fl in a and abs(float(x[kk]) - float(a[a.index(fl) + 1])) > 1e-12: issues.append(f"{kk} {d}")
    if x["src"] != f"runs_v8/a_main_src/{b}__{r}__o{f}__s{s}": issues.append(f"src {d}")
    own_npz(d + "/adapt_predictions_inductive.npz", f, x["inductive"][-1]["window"]["accuracy"] if x["inductive"] else None)
    A[(m, b, r, f, s)] = sm(d + "/adapt_predictions_inductive.npz")
    # same windows as v8 tcshot
    z1 = np.load(d + "/adapt_predictions_inductive.npz"); z2 = np.load(f"{V8}/runs_v8/a_main_tta/tcshot__{b}__{r}__o{f}__s{s}/adapt_predictions_inductive.npz")
    if not (np.array_equal(np.sort(z1["rec"] * 100000 + z1["start"]), np.sort(z2["rec"] * 100000 + z2["start"]))): issues.append(f"windows differ {d}")
for b, r, f, s in itertools.product(BB, RF, SC, range(5)):
    A[("tcshot", b, r, f, s)] = sm(f"{V8}/runs_v8/a_main_tta/tcshot__{b}__{r}__o{f}__s{s}/adapt_predictions_inductive.npz")
    A[("source", b, r, f, s)] = sm(f"{V8}/runs_v8/a_main_src/{b}__{r}__o{f}__s{s}/test_predictions.npz")
print("D: no-adaptation selected in cells:", sorted(set(nzero)))
cell = lambda m, f, s: np.mean([A[(m, b, r, f, s)] for b, r in itertools.product(BB, RF)])
ds = {m: np.array([cell("tcshot", f, s) - cell(m, f, s) for f, s in PAIRS]) for m in ("aad", "nrc", "sar")}
hp = holm(np.array([wil(ds[m]) for m in ("aad", "nrc", "sar")]))
for m, p in zip(("aad", "nrc", "sar"), hp): rep(f"P5 TC-SHOT - {m} (Holm)", ds[m], p)
for m in ("aad", "nrc", "sar"):
    print(f"  {m} mean {100*np.mean([A[(m,b,r,f,s)] for b,r,(f,s) in itertools.product(BB,RF,PAIRS)]):.2f}; per backbone x ref:",
          [round(100*np.mean([A[(m,b,r,f,s)] for f,s in PAIRS]),2) for b,r in itertools.product(BB,RF)])
    for b, r in itertools.product(BB, RF):
        dd = np.array([A[("tcshot", b, r, f, s)] - A[(m, b, r, f, s)] for f, s in PAIRS])
        print(f"    {b} {r}: TC-SHOT - {m} {100*dd.mean():+.2f}, p={wil(dd) if np.any(dd) else 1:.3g}")

# ---------------- E
E = {}
for p in glob.glob(f"{O}/runs_v9/e_src/*/result.json"):
    d = os.path.dirname(p); b, r, t, o, s = os.path.basename(d).split("__"); i, j, s = int(t[1:]), int(o[1:]), int(s[1:])
    x = J(p)
    if (x["train_scene"], x["outer"], x["protocol"], x["seed"], x["ref"]) != (i, j, "outer", s, r) or i == j: issues.append(f"E args {d}")
    if x["n_train"] + x["n_val"] != (GRP == i).sum() or x["n_test"] != (GRP == j).sum(): issues.append(f"E sizes {d}")
    own_npz(d + "/test_predictions.npz", j, x["test_window"]["accuracy"]); E[("source", r, i, j, s)] = sm(d + "/test_predictions.npz")
for p in glob.glob(f"{O}/runs_v9/e_adapt/*/result.json"):
    d = os.path.dirname(p); m, b, r, t, o, s = os.path.basename(d).split("__"); i, j, s = int(t[1:]), int(o[1:]), int(s[1:])
    x = J(p)
    if x["src"] != f"runs_v9/e_src/{b}__{r}__t{i}__o{j}__s{s}" or x["outer"] != j or x["rounds"] != 3 or abs(x["lr"] - 3e-4) > 1e-12: issues.append(f"E adapt {d}")
    own_npz(d + "/adapt_predictions_inductive.npz", j, x["inductive"][-1]["window"]["accuracy"]); E[(m, r, i, j, s)] = sm(d + "/adapt_predictions_inductive.npz")
pp = [(i, j) for i in SC for j in SC if i != j]
d6 = np.array([np.mean([E[("tcshot", r, i, j, s)] - E[("shot", r, i, j, s)] for r in RF for s in range(3)]) for i, j in pp])
rep("P6 TC-SHOT - SHOT (12 pairs)", d6)
for r in RF:
    dd = np.array([np.mean([E[("tcshot", r, i, j, s)] - E[("shot", r, i, j, s)] for s in range(3)]) for i, j in pp]); rep(f"  {r} only", dd)
    for m in ("source", "shot", "tcshot"):
        print(f"  {m} {r} mean over 12 transfers: {100*np.mean([E[(m,r,i,j,s)] for i,j in pp for s in range(3)]):.2f}")
print("  H1 column (test H1):", {m: round(100*np.mean([E[(m,r,i,0,s)] for i in (1,2,3) for r in RF for s in range(3)]),2) for m in ("source","shot","tcshot")})

# ---------------- G
G = {}
for p in glob.glob(f"{O}/runs_v9/g_calib/*/result.json"):
    d = os.path.dirname(p); m, b, f, s = os.path.basename(d).split("__"); f, s = int(f[1:]), int(s[1:])
    x = J(p); res = set(x["reserved_recordings"])
    if x["src"] != f"runs_v8/a_main_src/{b}__tdasc__o{f}__s{s}": issues.append(f"G src {d}")
    if len(res) != 16 or any(GRP[q] != f for q in res) or sorted(np.bincount(LAB[list(res)], minlength=8)) != [2] * 8: issues.append(f"G reserved {d}")
    ref = None
    for t in ("source", "T1", "T2", "T5"):
        z = own_npz(f"{d}/{t}.npz", f)
        key = np.sort(z["rec"] * 100000 + z["start"])
        if ref is None: ref = key
        elif not np.array_equal(ref, key): issues.append(f"G eval set differs {d} {t}")
        if set(z["rec"]) & res: issues.append(f"G reserved in eval {d}")
        if len(set(z["rec"])) != (GRP == f).sum() - 16: issues.append(f"G eval recs {d}")
        G[(m, t, b, f, s)] = sm(f"{d}/{t}.npz")
gc = lambda m, t, f, s: np.mean([G[(m, t, b, f, s)] for b in BB])
rep("P8 TC-SHOT 2-min - source", np.array([gc("tcshot", "T2", f, s) - gc("tcshot", "source", f, s) for f, s in PAIRS]))
for t in ("T1", "T2", "T5"):
    rep(f"  TC-SHOT - SHOT {t}", np.array([gc("tcshot", t, f, s) - gc("shot", t, f, s) for f, s in PAIRS]))
    rep(f"  SHOT {t} - source", np.array([gc("shot", t, f, s) - gc("shot", "source", f, s) for f, s in PAIRS]))
print("  G source PN-GRU/PCT:", [round(100*np.mean([G[("tcshot","source",b,f,s)] for f,s in PAIRS]),2) for b in BB])

# ---------------- F
NREC = {0: 546, 1: 311, 2: 84, 3: 84}; NTR = {0: 5460, 1: 3551, 2: 1680, 3: 1680}
F = {}
for p in glob.glob(f"{PM}/runs_v9/f_main_src/*/result.json"):
    d = os.path.dirname(p); b, r, f, s = os.path.basename(d).split("__"); f, s = int(f[1:]), int(s[1:])
    x = J(p); a, z = raw(d + "/test_predictions.npz")
    if abs(a - x["test_window"]["accuracy"]) > 1e-9: issues.append(f"F npz {d}")
    if x["data"] != "data/pantomime_v9.npz" or x["outer"] != f or x["n_test"] != NREC[f] or x["n_train"] + x["n_val"] != 1025 - NREC[f]: issues.append(f"F src args {d}")
    if len(np.unique(z["rec"])) != NREC[f] or len(z["y"]) != NTR[f]: issues.append(f"F windows {d}: {len(np.unique(z['rec']))} recs {len(z['y'])} win")
    F[("source", b, f, s)] = sm(d + "/test_predictions.npz")
psel = J(f"{PM}/results_v9/selection_tta.json")["selected"]
for p in glob.glob(f"{PM}/runs_v9/f_main/*/result.json"):
    d = os.path.dirname(p); m, b, r, f, s = os.path.basename(d).split("__"); f, s = int(f[1:]), int(s[1:])
    x = J(p); c = psel[f"{m}|{b}|{r}|{f}"]
    if x["rounds"] != c["rounds"] or x["src"] != f"runs_v9/f_main_src/{b}__{r}__o{f}__s{s}": issues.append(f"F tta args {d}")
    a, z = raw(d + "/adapt_predictions_inductive.npz")
    if x["inductive"] and abs(a - x["inductive"][-1]["window"]["accuracy"]) > 1e-9: issues.append(f"F npz {d}")
    if len(z["y"]) != NTR[f]: issues.append(f"F tta windows {d}")
    F[(m, b, f, s)] = sm(d + "/adapt_predictions_inductive.npz")
for key, c in psel.items():
    m, b, r, f = key.split("|"); sc = {}
    for p in glob.glob(f"{PM}/runs_v9/f_select/{m}__c*__{b}__{r}__o{f}__v*/result.json"):
        x = J(p); k = int(os.path.basename(os.path.dirname(p)).split("__")[1][1:])
        if x["val_group"] == int(f): issues.append(f"F sel isolation {p}")
        sc.setdefault(("none", 0), []).append(x["source_window"]["accuracy"])
        for j, rr in enumerate(x["transductive"]): sc.setdefault((k, j + 1), []).append(rr["window"]["accuracy"])
    sc = {k: np.mean(v) for k, v in sc.items()}
    ch = ("none", 0) if c["rounds"] == 0 else (c["config"], c["rounds"])
    if abs(sc[ch] - max(sc.values())) > 1e-12: issues.append(f"F selection {key}")
print("F: no-adaptation selected:", sorted(k for k, c in psel.items() if c["rounds"] == 0))
fc = lambda m, f, s: np.mean([F[(m, b, f, s)] for b in BB if (m, b, f, s) in F])
rep("P7 Pantomime TC-SHOT - SHOT", np.array([fc("tcshot", f, s) - fc("shot", f, s) for f, s in PAIRS]))
for m in ("source", "tent", "aad", "nrc", "sar"):
    rep(f"  TC-SHOT - {m}", np.array([fc("tcshot", f, s) - fc(m, f, s) for f, s in PAIRS]))
for f in SC:
    print(f"  domain {f}:", {m: round(100*np.mean([fc(m, f, s) for s in range(5)]), 2) for m in ("source", "shot", "tcshot", "nrc")})
print("ISSUES:", len(issues)); [print("  ", i) for i in issues[:40]]

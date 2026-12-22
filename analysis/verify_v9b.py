"""Independent check of v9b (v9bres/ + v9res/): counts, args, split log lines, sizes, windows identical to v9,
npz vs result.json, selections reused, P7b recomputed with an independent causal smoother."""
import glob, json, os, itertools, re
import numpy as np
from scipy.stats import wilcoxon
B9, B = "v9res/pantomime", "v9bres/pantomime"
BB = ("PN-GRU", "PCT-4D"); NREC = {2: 84, 3: 84}; NTR = {2: 1680, 3: 1680}
J = lambda p: json.load(open(p)); issues = []

def sm(p, k=5):
    z = np.load(p, allow_pickle=False); P, y, rec, st = z["prob"].astype(float), z["y"], z["rec"], z["start"]
    out = np.empty(len(y), int)
    for r in np.unique(rec):
        i = np.where(rec == r)[0]; i = i[np.argsort(st[i], kind="stable")]
        c = np.vstack([np.zeros((1, P.shape[1])), np.cumsum(P[i], 0)])
        for j in range(len(i)): out[i[j]] = (c[j + 1] - c[max(0, j - k + 1)]).argmax()
    return (out == y).mean()
key = lambda z: np.sort(z["rec"].astype(np.int64) * 10**6 + z["start"])

ssel = J(f"{B9}/results_v9/selection_src.json")["selected"]; tsel = J(f"{B9}/results_v9/selection_tta.json")["selected"]
A9, A = {}, {}
for b, f, s in itertools.product(BB, (2, 3), range(5)):
    d = f"{B}/runs_v9b/f_main_src/{b}__median__o{f}__s{s}"; x = J(d + "/result.json"); c = ssel[f"{b}|median|{f}"]
    if (x["disjoint_users"], x["outer"], x["seed"], x["epochs"], x["aug"], x["v0"]) != (1, f, s, 60, c["aug"], c["v0"]): issues.append(f"src args {d}")
    v9x = J(f"{B9}/runs_v9/f_main_src/{b}__median__o{f}__s{s}/result.json")
    if x["n_test"] != NREC[f] or v9x["n_train"] + v9x["n_val"] - x["n_train"] - x["n_val"] != 42: issues.append(f"src sizes {d}")
    m = re.search(r"removed (\d+) train and (\d+) val .*\['1002', '1009'\]", open(d + "/run.log", encoding="utf-8").read())
    if not m or int(m[1]) + int(m[2]) != 42 or v9x["n_train"] - x["n_train"] != int(m[1]): issues.append(f"src log {d}")
    z = np.load(d + "/test_predictions.npz")
    if abs((z["prob"].argmax(1) == z["y"]).mean() - x["test_window"]["accuracy"]) > 1e-9: issues.append(f"npz {d}")
    if not np.array_equal(key(z), key(np.load(f"{B9}/runs_v9/f_main_src/{b}__median__o{f}__s{s}/test_predictions.npz"))) or len(z["y"]) != NTR[f]: issues.append(f"windows {d}")
for p in glob.glob(f"{B}/runs_v9b/f_main/*/result.json"):
    d = os.path.dirname(p); m, b, r, f, s = os.path.basename(d).split("__"); f, s = int(f[1:]), int(s[1:])
    x = J(p); c = tsel[f"{m}|{b}|median|{f}"]
    if x["rounds"] != c["rounds"] or x["src"] != f"runs_v9b/f_main_src/{b}__median__o{f}__s{s}": issues.append(f"tta args {d}")
    if c["rounds"]:
        a = c["args"]
        if "--lr" in a and abs(x["lr"] - float(a[a.index("--lr") + 1])) > 1e-12: issues.append(f"lr {d}")
    z = np.load(d + "/adapt_predictions_inductive.npz")
    if abs((z["prob"].argmax(1) == z["y"]).mean() - x["inductive"][-1]["window"]["accuracy"]) > 1e-9: issues.append(f"npz {d}")
    if not np.array_equal(key(z), key(np.load(f"{B9}/runs_v9/f_main/{m}__{b}__median__o{f}__s{s}/adapt_predictions_inductive.npz"))): issues.append(f"windows {d}")
    A[(m, b, f, s)] = sm(d + "/adapt_predictions_inductive.npz")
if len(A) != 130: issues.append(f"tta count {len(A)}")
for b, f, s in itertools.product(BB, (2, 3), range(5)):
    A[("source", b, f, s)] = sm(f"{B}/runs_v9b/f_main_src/{b}__median__o{f}__s{s}/test_predictions.npz")
for m, b, f, s in itertools.product(("source", "shot", "tcshot", "nrc", "tent", "aad", "sar"), BB, range(4), range(5)):
    p = f"{B9}/runs_v9/f_main_src/{b}__median__o{f}__s{s}/test_predictions.npz" if m == "source" else f"{B9}/runs_v9/f_main/{m}__{b}__median__o{f}__s{s}/adapt_predictions_inductive.npz"
    A9[(m, b, f, s)] = sm(p)
C = lambda m, b, f, s: A[(m, b, f, s)] if f in (2, 3) else A9[(m, b, f, s)]
u = lambda m1, m2, f, s: np.mean([C(m1, b, f, s) - C(m2, b, f, s) for b in BB])
def rep(n, d): p = wilcoxon(d).pvalue; print(f"{n}: {100*d.mean():+.2f} pp, {int((d>0).sum())}/{len(d)}, p={p:.3g}")
rep("P7b TC-SHOT - SHOT", np.array([u("tcshot", "shot", f, s) for f in range(4) for s in range(5)]))
for m in ("source", "nrc", "tent", "aad", "sar"): rep(f"  TC-SHOT - {m}", np.array([u("tcshot", m, f, s) for f in range(4) for s in range(5)]))
for m in ("source", "shot", "tcshot"):
    rep(f"  {m} v9 - v9b (folds 2,3)", np.array([np.mean([A9[(m, b, f, s)] - A[(m, b, f, s)] for b in BB]) for f in (2, 3) for s in range(5)]))
print("ISSUES:", len(issues)); [print("  ", i) for i in issues[:30]]

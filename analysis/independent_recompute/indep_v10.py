"""Independent recompute of v10 primary metrics (no import of the v10 package).
Usage: python -I indep_v10.py <dir with data/ and runs_v10/>"""
import sys, os, itertools
import numpy as np
from scipy.stats import wilcoxon

root = sys.argv[1]
W, STRIDE = 100, 25
B, R, F, S = ["PN-GRU", "PCT-4D"], ["median", "tdasc"], [0, 1, 2, 3], [0, 1, 2, 3, 4]
M = ["source", "shot", "nrc", "tcshot"]
issues = []

for regime in ["short", "long"]:
    z = np.load(os.path.join(root, f"data/streams_v10_{regime}.npz"), allow_pickle=False)
    group, sp = z["group"], z["seg_ptr"]
    # per-frame label arrays, frames 1..n
    flab = {}
    for r in range(len(group)):
        lo, hi, lab = z["seg_lo"][sp[r]:sp[r+1]], z["seg_hi"][sp[r]:sp[r+1]], z["seg_label"][sp[r]:sp[r+1]]
        a = np.full(hi[-1] + 1, -1, np.int64)
        for l, h, c in zip(lo, hi, lab): a[l:h+1] = c
        assert (a[1:] >= 0).all()
        flab[r] = a
    acc = {}
    keysets = {}
    for m, b, ref, f, s in itertools.product(M, B, R, F, S):
        d = os.path.join(root, f"runs_v10/{regime}/{m}/{b}__{ref}__o{f}__s{s}")
        fn = "test_predictions.npz" if m == "source" else "adapt_predictions_inductive.npz"
        p = np.load(os.path.join(d, fn), allow_pickle=False)
        P, rec, st = p["prob"].astype(np.float64), p["rec"].astype(np.int64), p["start"].astype(np.int64)
        if not np.all(np.isfinite(P)): issues.append(f"nonfinite {d}")
        if np.abs(P.sum(1) - 1).max() > 1e-3: issues.append(f"prob not normalised {d}")
        key = set(zip(rec.tolist(), st.tolist()))
        if len(key) != len(rec): issues.append(f"duplicate windows {d}")
        keysets.setdefault((f,), []).append((m, key))
        if set(np.unique(rec)) != set(np.flatnonzero(group == f)): issues.append(f"wrong streams {d}")
        ok = []
        for r in np.unique(rec):
            i = np.flatnonzero(rec == r); i = i[np.argsort(st[i])]
            ss = st[i]
            n = len(flab[r]) - 1
            exp = np.arange(1, n - W + 2, STRIDE)
            if not np.array_equal(ss, exp): issues.append(f"starts differ {d} r{r}: {ss[:3]}..{ss[-1]} vs {exp[:3]}..{exp[-1]}")
            # label: majority; window covers <=2 segments (segments >= 200 frames), tie -> later = last frame label
            y = np.empty(len(ss), np.int64)
            for k, s0 in enumerate(ss):
                fr = flab[r][s0:s0 + W]
                c = np.bincount(fr, minlength=8)
                top = np.flatnonzero(c == c.max())
                y[k] = top[0] if len(top) == 1 else fr[-1]
            Q = P[i]; sm = np.array([Q[max(0, j - 4):j + 1].mean(0) for j in range(len(Q))])
            ok.append(sm.argmax(1) == y)
        acc[(m, b, ref, f, s)] = np.concatenate(ok).mean()
    # window sets identical across methods within scene
    for (f,), lst in keysets.items():
        k0 = lst[0][1]
        if any(k != k0 for _, k in lst): issues.append(f"{regime} scene {f}: window sets differ across runs")
    u = {m: np.array([np.mean([acc[(m, b, ref, f, s)] for b in B for ref in R]) for f in F for s in S]) for m in M}
    print(f"== {regime}")
    for m in M: print(f"  {m:7s} acc k5 = {100*u[m].mean():.2f}")
    for o in ["shot", "nrc", "source"]:
        dlt = 100 * (u["tcshot"] - u[o])
        rng = np.random.RandomState(0); bm = dlt[rng.randint(0, 20, (10000, 20))].mean(1)
        print(f"  tcshot-{o}: {dlt.mean():+.2f} CI [{np.percentile(bm,2.5):+.2f},{np.percentile(bm,97.5):+.2f}] "
              f"wins {int((dlt>0).sum())}/20 p={wilcoxon(dlt).pvalue:.3g}")
    # sanity: adapted predictions actually differ from source
    same = np.mean([acc[("tcshot", b, ref, f, s)] == acc[("source", b, ref, f, s)] for b in B for ref in R for f in F for s in S])
    print(f"  share of runs where tcshot acc == source acc: {same:.3f}")
import collections; print("ISSUE TYPES:", collections.Counter(x.split(" ")[0]+" "+x.split(" ")[1] if x.startswith(("short","long")) else x.split(" ")[0] for x in issues))

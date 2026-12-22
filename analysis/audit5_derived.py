import sys, itertools, numpy as np
from scipy.stats import wilcoxon
B = sys.argv[1]
def acc_k5(p):
    z = np.load(p, allow_pickle=False); P, y, rec, st = z["prob"].astype(float), z["y"], z["rec"], z["start"]
    ok = np.zeros(len(y), bool)
    for u in np.unique(rec):
        i = np.where(rec == u)[0]; i = i[np.argsort(st[i], kind="stable")]
        c = np.vstack([np.zeros((1, P.shape[1])), np.cumsum(P[i], 0)]); n = np.arange(1, len(i) + 1); lo = np.maximum(0, n - 5)
        ok[i] = ((c[n] - c[lo]) / (n - lo)[:, None]).argmax(1) == y[i]
    return ok.mean()
U = {}
for m in ("tcshot", "tcshot_nosmooth", "tcshot_nofilter", "shot"):
    A = np.zeros((4, 5))
    for f, s in itertools.product(range(4), range(5)):
        A[f, s] = np.mean([acc_k5(f"{B}/v8res/runs_v8/a_main_tta/{m}__{b}__{r}__o{f}__s{s}/adapt_predictions_inductive.npz")
                           for b in ("PN-GRU", "PCT-4D") for r in ("median", "tdasc")])
    U[m] = A; print(m, round(100 * A.mean(), 2))
for x, y in (("tcshot", "tcshot_nosmooth"), ("tcshot", "tcshot_nofilter"), ("tcshot_nosmooth", "shot"), ("tcshot_nofilter", "shot")):
    d = (U[x] - U[y]).ravel(); print(f"{x} - {y}: {100*d.mean():+.2f} pp, pos {(d>0).sum()}/20, p = {wilcoxon(d).pvalue:.3g}")
d = (U["tcshot_nosmooth"] - U["shot"]).ravel(); a = np.sort(np.abs(d)); print("min gap between |d|:", np.diff(a).min(), "smallest |d|:", a[:3])
for zm in ("wilcox", "pratt", "zsplit"):
    print(zm, wilcoxon(d, zero_method=zm).pvalue, wilcoxon(d, zero_method=zm, method="approx").pvalue)

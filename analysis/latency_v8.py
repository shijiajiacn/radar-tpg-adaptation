"""Decision latency vs. wrong decisions, from the saved LOSO inductive prediction streams (secondary, descriptive analysis).
Same streams and decision definition as scripts/e4_safety_v8.py: windows of 4 s, stride 1 s; a decision is issued at the first
window j at which the causally smoothed prediction (mean of the current and k-1 previous windows) has been the same class for M
consecutive windows and, if tau > 0, its smoothed max probability is >= tau. Latency = 4 s + j (s from recording start).
Recordings without any decision count as 'none'. Units: 20 (scene, seed) pairs, mean over 2 backbones x 2 references.
Usage: python scripts/latency_v8.py <root> > scripts/latency_v8.out
"""
import sys, itertools
import numpy as np
from scipy.stats import wilcoxon

ROOT = sys.argv[1] if len(sys.argv) > 1 else "."
METHODS = ("source", "shot", "nrc", "tcshot")
BB, REFS = ("PN-GRU", "PCT-4D"), ("median", "tdasc")
RULES = [(k, M, 0.0) for k in (1, 3, 5) for M in (1, 2, 3, 4)] + [(5, 1, t) for t in (0.6, 0.8, 0.9)] + [(5, 2, t) for t in (0.6, 0.8, 0.9)]


def path(m, b, r, f, s):
    if m == "source":
        return f"{ROOT}/v8res/runs_v8/a_main_src/{b}__{r}__o{f}__s{s}/test_predictions.npz"
    if m == "nrc":
        return f"{ROOT}/v9res/own/runs_v9/d_main/{m}__{b}__{r}__o{f}__s{s}/adapt_predictions_inductive.npz"
    return f"{ROOT}/v8res/runs_v8/a_main_tta/{m}__{b}__{r}__o{f}__s{s}/adapt_predictions_inductive.npz"


def streams(p):
    d = np.load(p, allow_pickle=False); P, y, rec, st = d["prob"].astype(np.float64), d["y"], d["rec"], d["start"]
    out = []
    for u in np.unique(rec):
        i = np.where(rec == u)[0]; i = i[np.argsort(st[i], kind="stable")]
        out.append((P[i], y[i[0]]))
    return out


def decide(P, k, M, tau):
    c = np.vstack([np.zeros((1, P.shape[1])), np.cumsum(P, 0)]); n = np.arange(1, len(P) + 1); lo = np.maximum(0, n - k)
    S = (c[n] - c[lo]) / (n - lo)[:, None]; pred, conf = S.argmax(1), S.max(1)
    for j in range(M - 1, len(P)):
        if np.all(pred[j - M + 1:j + 1] == pred[j]) and conf[j] >= tau:
            return pred[j], 4 + j
    return None, None


R = {}   # (method, rule) -> arrays [20] of wrong rate, none rate, mean latency
for m in METHODS:
    acc = {rule: np.zeros((4, 5, 3)) for rule in RULES}
    for f, s in itertools.product(range(4), range(5)):
        cells = [streams(path(m, b, r, f, s)) for b in BB for r in REFS]
        for rule in RULES:
            v = []
            for S in cells:
                res = [decide(P, *rule) + (y,) for P, y in S]
                dec = [(c, t, y) for c, t, y in res if c is not None]
                v.append((sum(c != y for c, t, y in dec) / len(res), 1 - len(dec) / len(res), np.mean([t for _, t, _ in dec])))
            acc[rule][f, s] = np.mean(v, 0)
    for rule in RULES:
        R[(m, rule)] = acc[rule].reshape(20, 3)

print("# Decision latency vs. wrong decisions (LOSO, inductive; mean over 20 scene-seed units x 4 cells)\n")
print("Check against the paper (k=5, M=3): wrong % =", {m: round(100 * R[(m, (5, 3, 0.0))][:, 0].mean(), 2) for m in METHODS})
print("\nCells: wrong % / no decision % / mean latency of decided recordings (s).")
print("\n| k | M | tau | source | SHOT | NRC | TC-SHOT | TC-SHOT - SHOT wrong pp (p) | TC-SHOT - source wrong pp (p) |")
print("|---|---|---|---|---|---|---|---|---|")
for rule in RULES:
    w = {m: R[(m, rule)][:, 0] for m in METHODS}
    def t(a, b):
        d = w[a] - w[b]; p = wilcoxon(d).pvalue if np.any(d) else float("nan"); return f"{100 * d.mean():+.2f} ({p:.2g})"
    cell = lambda m: f"{100 * R[(m, rule)][:, 0].mean():.2f} / {100 * R[(m, rule)][:, 1].mean():.2f} / {R[(m, rule)][:, 2].mean():.2f}"
    print(f"| {rule[0]} | {rule[1]} | {rule[2]:g} | " + " | ".join(cell(m) for m in METHODS) + f" | {t('tcshot', 'shot')} | {t('tcshot', 'source')} |")

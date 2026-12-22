"""E4 on the final v8/v9 runs (recordings_v5): safety / deployment analysis from saved inductive prediction streams (own data, outer test sessions).
Methods: source model, SHOT (v5), TC-SHOT (v6); backbones PN-GRU / PCT-4D; front ends median / T-DASC; 4 folds x 5 seeds.
Window = 4 s, stride 1 s. Causal smoothing k (mean prob of current + k-1 previous windows of the recording).

Window level : accuracy, ECE (15 equal-width bins), AURC (area under risk-coverage, max-prob ranking),
               selective accuracy at 80 % coverage.
Gesture level: a decision is issued when the smoothed prediction has been the same class for M = 3 consecutive windows
               (first such time per recording). Rates of correct / wrong / no decision; latency of correct decisions
               (seconds from recording start = 4 s + index of the deciding window).
Usage: python analysis/e4_safety_v8.py <folder holding the unpacked v8 results>
"""
import os, sys, json
from collections import defaultdict
import numpy as np
from scipy.stats import wilcoxon

ROOT = sys.argv[1] if len(sys.argv) > 1 else "."
M_CONSEC = 3
METHODS = ("source", "shot", "nrc", "tcshot")


def path(m, b, r, f, s):
    if m == "source":
        return f"{ROOT}/v8res/runs_v8/a_main_src/{b}__{r}__o{f}__s{s}/test_predictions.npz"
    if m in ("nrc", "aad", "sar"):
        return f"{ROOT}/v9res/own/runs_v9/d_main/{m}__{b}__{r}__o{f}__s{s}/adapt_predictions_inductive.npz"
    return f"{ROOT}/v8res/runs_v8/a_main_tta/{m}__{b}__{r}__o{f}__s{s}/adapt_predictions_inductive.npz"


def smooth(P, rec, st, k):
    out = np.zeros_like(P); order = {}
    for r in np.unique(rec):
        i = np.where(rec == r)[0]; i = i[np.argsort(st[i], kind="stable")]; order[r] = i
        c = np.cumsum(P[i], 0)
        for j, ii in enumerate(i):
            lo = max(0, j - k + 1)
            out[ii] = (c[j] - (c[lo - 1] if lo > 0 else 0)) / (j - lo + 1)
    return out, order


def ece(conf, ok, nb=15):
    e = 0.0
    bins = np.minimum((conf * nb).astype(int), nb - 1)
    for b in range(nb):
        m = bins == b
        if m.any():
            e += m.mean() * abs(ok[m].mean() - conf[m].mean())
    return e


def risk_cov(conf, ok):
    o = np.argsort(-conf, kind="stable"); okc = ok[o]
    cum = np.cumsum(okc) / np.arange(1, len(okc) + 1)
    aurc = float(np.mean(1 - cum))
    sel80 = float(cum[int(np.ceil(0.8 * len(okc))) - 1])
    return aurc, sel80


def gesture(P, y, order):
    res = []
    for r, i in order.items():
        pred = P[i].argmax(1); dec = None
        for j in range(M_CONSEC - 1, len(i)):
            if np.all(pred[j - M_CONSEC + 1:j + 1] == pred[j]):
                dec = (pred[j], 4 + j); break
        yt = y[i[0]]
        res.append("none" if dec is None else ("ok" if dec[0] == yt else "wrong"))
        if dec is not None and dec[0] == yt:
            res[-1] = ("ok", dec[1])
    n = len(res)
    ok = [x for x in res if isinstance(x, tuple)]
    return {"correct": len(ok) / n, "wrong": sum(x == "wrong" for x in res) / n, "none": sum(x == "none" for x in res) / n,
            "latency_s": float(np.median([x[1] for x in ok])) if ok else float("nan")}


rows = defaultdict(lambda: defaultdict(list))
for b in ("PN-GRU", "PCT-4D"):
    for r in ("median", "tdasc"):
        for m in METHODS:
            for f in range(4):
                for s in range(5):
                    d = np.load(path(m, b, r, f, s))
                    P, y, rec, st = d["prob"].astype(np.float64), d["y"], d["rec"], d["start"]
                    for k in (1, 5):
                        Ps, order = smooth(P, rec, st, k)
                        conf, ok = Ps.max(1), (Ps.argmax(1) == y).astype(float)
                        aurc, sel80 = risk_cov(conf, ok)
                        g = gesture(Ps, y, order)
                        R = rows[(b, r, m, k)]
                        R["acc"].append(ok.mean()); R["ece"].append(ece(conf, ok)); R["aurc"].append(aurc); R["sel80"].append(sel80)
                        for kk, v in g.items():
                            R["g_" + kk].append(v)
                        R["pair"].append((f, s))

L = ["# E4 (final runs, recordings_v5): safety and deployment analysis (own data, inductive, outer test sessions; mean over 4 folds x 5 seeds)", "",
     f"Gesture decision: same smoothed class for {M_CONSEC} consecutive 1-s steps. Latency = median over correctly decided recordings "
     "(s from recording start; the first window ends at 4 s).", ""]
for k in (1, 5):
    L += [f"## k = {k}", "", "| Backbone | Front end | Method | Acc % | ECE % | AURC % | Sel. acc @80% cov. % | Correct decision % | Wrong decision % | No decision % | Latency s |",
          "|---|---|---|---|---|---|---|---|---|---|---|"]
    for b in ("PN-GRU", "PCT-4D"):
        for r in ("median", "tdasc"):
            for m in METHODS:
                R = rows[(b, r, m, k)]
                L.append(f"| {b} | {r} | {m} | {100*np.mean(R['acc']):.2f} | {100*np.mean(R['ece']):.2f} | {100*np.mean(R['aurc']):.2f} | "
                         f"{100*np.mean(R['sel80']):.2f} | {100*np.mean(R['g_correct']):.1f} | {100*np.mean(R['g_wrong']):.1f} | "
                         f"{100*np.mean(R['g_none']):.1f} | {np.nanmean(R['g_latency_s']):.1f} |")
    L.append("")
    L.append("Pooled over the 4 backbone x front-end combinations (paired over 20 fold-seed pairs, Wilcoxon):")
    for key in ("ece", "aurc", "sel80", "g_wrong", "g_correct", "g_latency_s"):
        for base in ("source", "shot", "nrc"):
            d = np.array([np.mean([rows[(b, r, "tcshot", k)][key][i] - rows[(b, r, base, k)][key][i]
                                   for b in ("PN-GRU", "PCT-4D") for r in ("median", "tdasc")]) for i in range(20)])
            p = wilcoxon(d).pvalue if np.any(d) else float("nan")
            sc = 1 if key == "g_latency_s" else 100
            L.append(f"- {key}: TC-SHOT - {base} = {sc*d.mean():+.2f}{' s' if sc == 1 else ' pp'} (p = {p:.3g})")
    L.append("")
out = f"{ROOT}/E4_SAFETY_V8.md"
open(out, "w", encoding="utf-8").write("\n".join(L) + "\n")
print("\n".join(L))

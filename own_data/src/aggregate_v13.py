"""v13 results -> results_v13/RESULTS_V13.md (+ tables_v13.csv). Every number is read from saved prediction streams
(runs_v13 and, for the 4-s / undegraded references, runs_v8).

PRE-REGISTERED COMPARISONS (fixed before any v13 run; see 00_START_HERE_v13.md). Unit: inductive window accuracy with
causal smoothing k = 5, one value per (outer scene, seed) pair -> 20 paired values, two-sided Wilcoxon signed-rank.
Verdict: BETTER (mean > 0, p < 0.05), WORSE (mean < 0, p < 0.05), otherwise NO SIGNIFICANT DIFFERENCE.
  W1  2-s windows: TC-SHOT - SHOT, pooled over 2 backbones x 2 front ends.
  W2  2-s windows: TC-SHOT - source, same pooling.
  S1  SNR loss D = 2 / 4 / 6 dB: TC-SHOT - SHOT, pooled over 2 backbones x 2 front ends; Holm over the three D.
  S2  SNR loss D = 2 / 4 / 6 dB: TC-SHOT - source, same pooling; Holm over the three D.
  B1  baseline backbones mmTPG-R / Tesla-R: TC-SHOT - SHOT, pooled over 2 front ends; Holm over the two backbones.
  B2  baseline backbones: SHOT - source and TC-SHOT - source, pooled over 2 front ends; Holm over the four tests.
Everything else (k = 1, accuracy at 2 s vs 4 s, accuracy loss vs D, decision latency, flip-rate correlation, source
accuracy of the baselines vs PN-GRU with the same recipe) is secondary / descriptive.
"""
import csv, json, os
import numpy as np
from scipy.stats import wilcoxon, spearmanr

OUT = "results_v13"
BACKBONES, REFS, K = ["PN-GRU", "PCT-4D"], ["median", "tdasc"], 5
BASE = ["mmTPG-R", "Tesla-R"]
DROPS = [2, 4, 6]
PAIRS = [(f, s) for f in range(4) for s in range(5)]
METHODS = ["source", "shot", "tcshot"]
LAB = {"source": "Source", "shot": "SHOT", "tcshot": "TC-SHOT"}
rows, missing = [], []


def wil(d):
    d = np.asarray(d, float)
    return float(wilcoxon(d).pvalue) if len(d) > 3 and np.any(d) else float("nan")


def holm(ps):
    ps = np.asarray(ps, float); o = np.argsort(ps); adj = np.empty_like(ps); run = 0.0
    for i, j in enumerate(o):
        run = max(run, min(1.0, (len(ps) - i) * ps[j])); adj[j] = run
    return adj


def verdict(d, p):
    if p < 0.05:
        return "BETTER" if np.mean(d) > 0 else "WORSE"
    return "NO SIGNIFICANT DIFFERENCE"


def streams(path):
    d = np.load(path, allow_pickle=False)
    P, y, rec, st = d["prob"].astype(np.float64), d["y"], d["rec"], d["start"]
    out = []
    for u in np.unique(rec):
        i = np.where(rec == u)[0]; i = i[np.argsort(st[i], kind="stable")]
        out.append((P[i], y[i]))
    return out


def smooth(P, k):
    c = np.vstack([np.zeros((1, P.shape[1])), np.cumsum(P, 0)]); n = np.arange(1, len(P) + 1); lo = np.maximum(0, n - k)
    return (c[n] - c[lo]) / (n - lo)[:, None]


_cache = {}


def load(path):
    if path not in _cache:
        if not os.path.exists(path):
            missing.append(path); _cache[path] = None
        else:
            _cache[path] = streams(path)
    return _cache[path]


def acc(path, k):
    S = load(path)
    if S is None:
        return None
    ok = np.concatenate([smooth(P, k).argmax(1) == y for P, y in S])
    return float(ok.mean())


def flip(path):
    S = load(path)
    if S is None:
        return None
    a = b = 0
    for P, _ in S:
        p = P.argmax(1); a += int((p[1:] != p[:-1]).sum()); b += max(len(p) - 1, 0)
    return a / max(b, 1)


def decide(P, k, M, win_s):
    S = smooth(P, k); pred = S.argmax(1)
    for j in range(M - 1, len(P)):
        if np.all(pred[j - M + 1:j + 1] == pred[j]):
            return pred[j], win_s + j                      # stride 1 s: window j ends at win_s + j seconds
    return None, None


def latency(path, k, M, win_s):
    S = load(path)
    if S is None:
        return None
    res = [decide(P, k, M, win_s) + (y[0],) for P, y in S]
    dec = [(c, t, y) for c, t, y in res if c is not None]
    return (sum(c != y for c, _, y in dec) / len(res), 1 - len(dec) / len(res), float(np.mean([t for _, t, _ in dec])) if dec else float("nan"))


# ------------------------------------------------------------------------------------------------- paths
def v8_path(m, b, r, f, s):
    if m == "source":
        return f"runs_v8/a_main_src/{b}__{r}__o{f}__s{s}/test_predictions.npz"
    return f"runs_v8/a_main_tta/{m}__{b}__{r}__o{f}__s{s}/adapt_predictions_inductive.npz"


def w_path(m, b, r, f, s):
    if m == "source":
        return f"runs_v13/w_src/{b}__{r}__o{f}__s{s}/test_predictions.npz"
    return f"runs_v13/w_adapt/{m}__{b}__{r}__o{f}__s{s}/adapt_predictions_inductive.npz"


def s_path(d):
    def p(m, b, r, f, s):
        if d == 0:
            return v8_path(m, b, r, f, s)
        if m == "source":
            return f"runs_v13/s_src/d{d}/{b}__{r}__o{f}__s{s}/test_predictions.npz"
        return f"runs_v13/s_adapt/d{d}/{m}__{b}__{r}__o{f}__s{s}/adapt_predictions_inductive.npz"
    return p


def b_path(m, b, r, f, s):
    if m == "source":
        return f"runs_v13/b_src/{b}__{r}__o{f}__s{s}/test_predictions.npz"
    return f"runs_v13/b_adapt/{m}__{b}__{r}__o{f}__s{s}/adapt_predictions_inductive.npz"


def v8b_path(m, rep, f, s):
    if m == "source":
        return f"runs_v8/b_src/{rep}__o{f}__s{s}/test_predictions.npz"
    return f"runs_v8/b_adapt/{m}__{rep}__o{f}__s{s}/adapt_predictions_inductive.npz"


def unit(pathfn, m, cells, k=K):
    """20 values: mean over cells [(b, r)] per (f, s); a pair with a missing run is dropped (reported)."""
    out = []
    for f, s in PAIRS:
        v = [acc(pathfn(m, b, r, f, s), k) for b, r in cells]
        out.append(np.mean(v) if all(x is not None for x in v) else np.nan)
    return np.array(out)


def nz(x):
    return np.nan if x is None else x


def diff(a, b):
    ok = np.isfinite(a) & np.isfinite(b)
    return (a - b)[ok]


def line(name, d, p=None, padj=None, primary=True):
    p = wil(d) if p is None else p
    v = verdict(d, p if padj is None else padj) if primary else "secondary"
    rows.append({"test": name, "mean_pp": 100 * d.mean(), "better": int((d > 0).sum()), "n": len(d), "p": p,
                 "p_holm": "" if padj is None else padj, "verdict": v})
    hs = "" if padj is None else f", Holm p = {padj:.3g}"
    return f"| {name} | {100 * d.mean():+.2f} | {(d > 0).sum()}/{len(d)} | {p:.3g}{hs} | {v} |"


def main():
    os.makedirs(OUT, exist_ok=True)
    L = ["# v13 results (deployment-oriented supplementary experiments)", "",
         "Unit: inductive window accuracy, causal smoothing k = 5, one value per (scene, seed) pair (20). Means in %.", ""]
    cells = [(b, r) for b in BACKBONES for r in REFS]

    # ---------------------------------------------------------------------------------------- Part W
    L += ["## Part W: 2-s windows (50 frames), v8-selected configurations", "",
          "| Method | 2 s, k=5 | 4 s (v8), k=5 | 2 s, k=1 | 4 s (v8), k=1 |", "|---|---|---|---|---|"]
    W = {m: unit(w_path, m, cells) for m in METHODS}
    for m in METHODS:
        v4 = unit(v8_path, m, cells)
        L.append(f"| {LAB[m]} | {100 * np.nanmean(W[m]):.2f} | {100 * np.nanmean(v4):.2f} | {100 * np.nanmean(unit(w_path, m, cells, 1)):.2f} | "
                 f"{100 * np.nanmean(unit(v8_path, m, cells, 1)):.2f} |")
    per = {f"{b} / {r}": {m: unit(w_path, m, [(b, r)]) for m in METHODS} for b, r in cells}
    L += ["", "Per cell (2 s, k = 5): " + "; ".join(f"{c}: " + ", ".join(f"{LAB[m]} {100 * np.nanmean(v[m]):.2f}" for m in METHODS)
                                                  for c, v in per.items()), "",
          "| Pre-registered test | mean diff (pp) | better | p | verdict |", "|---|---|---|---|---|",
          line("W1 2 s: TC-SHOT - SHOT", diff(W["tcshot"], W["shot"])),
          line("W2 2 s: TC-SHOT - source", diff(W["tcshot"], W["source"])),
          line("(secondary) 2 s: SHOT - source", diff(W["shot"], W["source"]), primary=False), ""]
    L += ["### Decision latency (secondary): first window at which the smoothed prediction is stable for M windows; "
          "latency = window length + index (s); wrong / no decision in % of recordings", "",
          "| Window | k | M | " + " | ".join(LAB[m] for m in METHODS) + " |", "|---|---|---|" + "---|" * len(METHODS)]
    for name, pfn, ws in (("2 s", w_path, 2), ("4 s (v8)", v8_path, 4)):
        for k, M in ((1, 1), (3, 1), (5, 1), (5, 3)):
            cellv = []
            for m in METHODS:
                v = [latency(pfn(m, b, r, f, s), k, M, ws) for f, s in PAIRS for b, r in cells]
                v = np.array([x for x in v if x is not None])
                cellv.append(f"{100 * v[:, 0].mean():.2f} / {100 * v[:, 1].mean():.2f} / {np.nanmean(v[:, 2]):.2f} s" if len(v) else "n/a")
            L.append(f"| {name} | {k} | {M} | " + " | ".join(cellv) + " |")
    L.append("")

    # ---------------------------------------------------------------------------------------- Part S
    L += ["## Part S: SNR-loss stress test (detections below min SNR + D dB removed from the target scene; v8 models)", "",
          "| D (dB) | " + " | ".join(LAB[m] for m in METHODS) + " | TC-SHOT - SHOT | TC-SHOT - source |", "|---|---|---|---|---|---|"]
    S = {d: {m: unit(s_path(d), m, cells) for m in METHODS} for d in [0] + DROPS}
    for d in [0] + DROPS:
        L.append(f"| {d} | " + " | ".join(f"{100 * np.nanmean(S[d][m]):.2f}" for m in METHODS) +
                 f" | {100 * np.mean(diff(S[d]['tcshot'], S[d]['shot'])):+.2f} | {100 * np.mean(diff(S[d]['tcshot'], S[d]['source'])):+.2f} |")
    L += ["", "| Pre-registered test | mean diff (pp) | better | p | verdict |", "|---|---|---|---|---|"]
    for tag, a, b in (("S1", "tcshot", "shot"), ("S2", "tcshot", "source")):
        ds = [diff(S[d][a], S[d][b]) for d in DROPS]; ps = [wil(x) for x in ds]; pa = holm(ps)
        for d, x, p, q in zip(DROPS, ds, ps, pa):
            L.append(line(f"{tag} D = {d} dB: {LAB[a]} - {LAB[b]}", x, p, q))
    for d in DROPS:
        L.append(line(f"(secondary) D = {d} dB: SHOT - source", diff(S[d]["shot"], S[d]["source"]), primary=False))
    prep = json.load(open(f"{OUT}/prep.json")) if os.path.exists(f"{OUT}/prep.json") else {}
    if prep:
        L += ["", "Kept detections: " + "; ".join(f"D = {d} dB: {100 * prep[str(d)]['kept_fraction']:.1f}%" for d in DROPS) +
              f" (minimum SNR of the dataset {prep['min_snr_db']:.2f} dB)."]
    L.append("")

    # ---------------------------------------------------------------------------------------- Part B
    L += ["## Part B: baseline backbones (same inputs, recipe and adaptation code; fixed configurations)", "",
          "| Backbone | Source | SHOT | TC-SHOT | Source k=1 |", "|---|---|---|---|---|"]
    B = {b: {m: unit(b_path, m, [(b, r) for r in REFS]) for m in METHODS} for b in BASE}
    for b in BASE:
        L.append(f"| {b} | " + " | ".join(f"{100 * np.nanmean(B[b][m]):.2f}" for m in METHODS) +
                 f" | {100 * np.nanmean(unit(b_path, 'source', [(b, r) for r in REFS], 1)):.2f} |")
    ref = {m: np.array([np.mean([nz(acc(v8b_path(m, rep, f, s), K)) for rep in ("pc_median", "pc_tdasc")]) for f, s in PAIRS]) for m in METHODS}
    L.append("| PN-GRU, same recipe (v8 part B) | " + " | ".join(f"{100 * np.nanmean(ref[m]):.2f}" for m in METHODS) + " | |")
    L += ["", "| Pre-registered test | mean diff (pp) | better | p | verdict |", "|---|---|---|---|---|"]
    ds = [diff(B[b]["tcshot"], B[b]["shot"]) for b in BASE]; ps = [wil(x) for x in ds]; pa = holm(ps)
    for b, x, p, q in zip(BASE, ds, ps, pa):
        L.append(line(f"B1 {b}: TC-SHOT - SHOT", x, p, q))
    t2 = [(b, m) for b in BASE for m in ("shot", "tcshot")]
    ds = [diff(B[b][m], B[b]["source"]) for b, m in t2]; ps = [wil(x) for x in ds]; pa = holm(ps)
    for (b, m), x, p, q in zip(t2, ds, ps, pa):
        L.append(line(f"B2 {b}: {LAB[m]} - source", x, p, q))
    for b in BASE:
        L.append(line(f"(secondary) {b} source - PN-GRU source (same recipe)", diff(B[b]["source"], ref["source"]), primary=False))

    # flip rate of the source predictions vs TC-SHOT gain over SHOT (secondary), units = backbone x ref x fold x seed
    L += ["", "### Flip rate of the source predictions vs. TC-SHOT - SHOT (secondary; Spearman over runs)", ""]
    for name, pfn, cl in (("2-s windows", w_path, cells), ("SNR loss 4 dB", s_path(4), cells),
                          ("baselines", b_path, [(b, r) for b in BASE for r in REFS])):
        fr, g = [], []
        for b, r in cl:
            for f, s in PAIRS:
                x = flip(pfn("source", b, r, f, s)); a1 = acc(pfn("tcshot", b, r, f, s), K); a0 = acc(pfn("shot", b, r, f, s), K)
                if None not in (x, a1, a0):
                    fr.append(x); g.append(a1 - a0)
        if len(fr) > 3:
            rho, p = spearmanr(fr, g)
            L.append(f"- {name}: rho = {rho:.3f}, p = {p:.3g}, n = {len(fr)}")

    if missing:
        L += ["", f"## MISSING RUNS ({len(missing)}): " + ", ".join(sorted(set(missing))[:20])]
    open(f"{OUT}/RESULTS_V13.md", "w", encoding="utf-8").write("\n".join(L) + "\n")
    with open(f"{OUT}/tables_v13.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    print("\n".join(L))


if __name__ == "__main__":
    main()

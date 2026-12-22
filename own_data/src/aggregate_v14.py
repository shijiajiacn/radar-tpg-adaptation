"""v14 results -> results_v14/RESULTS_V14.md (+ tables_v14.csv). Every number is read from saved prediction streams
(runs_v14; runs_v8 for the context rows).

PRE-REGISTERED COMPARISONS (fixed before any v14 run; see 00_START_HERE_v14.md).
Unit: inductive window accuracy with causal smoothing k = 5, mean over the 4 cells (2 backbones x 2 front ends), one
value per (target set, seed): 4 sets (GR-H2, GR-H3, GR-H4, ZHJ-H4) x 5 seeds = 20 paired values; two-sided Wilcoxon
signed-rank. Verdict: BETTER (mean > 0, p < 0.05), WORSE (mean < 0, p < 0.05), otherwise NO SIGNIFICANT DIFFERENCE.
  N1  TC-SHOT - SHOT                          } Holm over N1, N2
  N2  TC-SHOT - source                        }
  N3  flip-rate diagnostic, out of sample: Spearman rho between the flip rate of the source predictions and the
      TC-SHOT - SHOT gain over the 80 runs (4 sets x 4 cells x 5 seeds). SUPPORTED if rho > 0 and p < 0.05, CONTRADICTED
      if rho < 0 and p < 0.05, otherwise NOT SUPPORTED.
Everything else (per set / source, per cell, k = 1, A-grade recordings only, SHOT - source, the v8 rows on the original
recordings of the same scenes) is secondary / descriptive.
"""
import csv, json, os
import numpy as np
from scipy.stats import wilcoxon, spearmanr

OUT = "results_v14"
BACKBONES, REFS, K = ["PN-GRU", "PCT-4D"], ["median", "tdasc"], 5
SETS = {"gr_h2": 1, "gr_h3": 2, "gr_h4": 3, "zhj_h4": 3}
NAME = {"gr_h2": "GR-H2", "gr_h3": "GR-H3", "gr_h4": "GR-H4", "zhj_h4": "ZHJ-H4"}
SEEDS = range(5)
UNITS = [(t, s) for t in SETS for s in SEEDS]
METHODS = ["source", "shot", "tcshot"]
LAB = {"source": "Source", "shot": "SHOT", "tcshot": "TC-SHOT"}
CELLS = [(b, r) for b in BACKBONES for r in REFS]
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


_cache = {}


def streams(path):
    """[(recording index, P, y)] with windows in stream order, or None if the run is missing."""
    if path not in _cache:
        if not os.path.exists(path):
            missing.append(path); _cache[path] = None
        else:
            d = np.load(path, allow_pickle=False)
            P, y, rec, st = d["prob"].astype(np.float64), d["y"], d["rec"], d["start"]
            out = []
            for u in np.unique(rec):
                i = np.where(rec == u)[0]; i = i[np.argsort(st[i], kind="stable")]
                out.append((int(u), P[i], y[i]))
            _cache[path] = out
    return _cache[path]


def smooth(P, k):
    c = np.vstack([np.zeros((1, P.shape[1])), np.cumsum(P, 0)]); n = np.arange(1, len(P) + 1); lo = np.maximum(0, n - k)
    return (c[n] - c[lo]) / (n - lo)[:, None]


def acc(path, k=K, keep=None):
    S = streams(path)
    if S is None:
        return None
    ok = [smooth(P, k).argmax(1) == y for u, P, y in S if keep is None or u in keep]
    return float(np.concatenate(ok).mean()) if ok else None


def flip(path):
    S = streams(path)
    if S is None:
        return None
    a = b = 0
    for _, P, _ in S:
        p = P.argmax(1); a += int((p[1:] != p[:-1]).sum()); b += max(len(p) - 1, 0)
    return a / max(b, 1)


def path(m, t, b, r, s):
    if m == "source":
        return f"runs_v14/n_src/{t}/{b}__{r}__s{s}/test_predictions.npz"
    return f"runs_v14/n_adapt/{t}/{m}__{b}__{r}__s{s}/adapt_predictions_inductive.npz"


def v8_path(m, b, r, f, s):
    if m == "source":
        return f"runs_v8/a_main_src/{b}__{r}__o{f}__s{s}/test_predictions.npz"
    return f"runs_v8/a_main_tta/{m}__{b}__{r}__o{f}__s{s}/adapt_predictions_inductive.npz"


def a_grade():
    keep = {}
    for t in SETS:
        p = f"data/recordings_v14_{t}.npz"
        if os.path.exists(p):
            z = np.load(p, allow_pickle=False)
            if "quality" in z.files:
                keep[t] = {i for i, q in enumerate(z["quality"].tolist()) if str(q).upper().startswith("A")}
    return keep


def unit(m, cells=CELLS, k=K, units=UNITS, keep=None):
    out = []
    for t, s in units:
        v = [acc(path(m, t, b, r, s), k, None if keep is None else keep.get(t)) for b, r in cells]
        out.append(np.mean(v) if all(x is not None for x in v) else np.nan)
    return np.array(out)


def diff(a, b):
    ok = np.isfinite(a) & np.isfinite(b)
    return (a - b)[ok]


def line(name, d, p=None, padj=None, primary=True):
    p = wil(d) if p is None else p
    v = verdict(d, p if padj is None else padj) if primary else "secondary"
    rows.append({"test": name, "mean_pp": 100 * d.mean() if len(d) else float("nan"), "better": int((d > 0).sum()), "n": len(d),
                 "p": p, "p_holm": "" if padj is None else padj, "verdict": v})
    hs = "" if padj is None else f", Holm p = {padj:.3g}"
    return f"| {name} | {100 * d.mean():+.2f} | {(d > 0).sum()}/{len(d)} | {p:.3g}{hs} | {v} |"


def main():
    os.makedirs(OUT, exist_ok=True)
    L = ["# v14 results (confirmation on recordings never used in development)", "",
         "Unit: inductive window accuracy, causal smoothing k = 5, mean over 2 backbones x 2 front ends, one value per "
         "(target set, seed) (20). Source models: the v8 final models whose held-out scene is the target scene. Means in %.", ""]
    prep = json.load(open(f"{OUT}/prep.json")) if os.path.exists(f"{OUT}/prep.json") else {}
    if prep:
        L += ["| Target set | Recordings | Scene | Class counts (0-7) | Quality |", "|---|---|---|---|---|"]
        for t, v in prep["sets"].items():
            L.append(f"| {NAME[t]} | {v['n']} | {v['scene']} | {v['class_counts']} | {v['quality']} |")
        L.append("")
    A = {m: unit(m) for m in METHODS}
    L += ["## Accuracy", "", "| Target | " + " | ".join(LAB[m] for m in METHODS) + " | TC-SHOT - SHOT | TC-SHOT - source |",
          "|---|---|---|---|---|---|"]
    groups = [("all 4 sets (20 units)", UNITS)] + [(NAME[t], [(t, s) for s in SEEDS]) for t in SETS] + \
             [("GR, 3 sets (15 units)", [(t, s) for t in ("gr_h2", "gr_h3", "gr_h4") for s in SEEDS])]
    for name, us in groups:
        v = {m: unit(m, units=us) for m in METHODS}
        L.append(f"| {name} | " + " | ".join(f"{100 * np.nanmean(v[m]):.2f}" for m in METHODS) +
                 f" | {100 * np.mean(diff(v['tcshot'], v['shot'])):+.2f} | {100 * np.mean(diff(v['tcshot'], v['source'])):+.2f} |")
    ctx = {m: np.array([np.mean([np.nan if (x := acc(v8_path(m, b, r, f, s))) is None else x for b, r in CELLS]) for f in (1, 2, 3) for s in SEEDS]) for m in METHODS}
    L.append("| context: v8, original recordings of H2-H4 (15 units) | " + " | ".join(f"{100 * np.nanmean(ctx[m]):.2f}" for m in METHODS) +
             f" | {100 * np.nanmean(ctx['tcshot'] - ctx['shot']):+.2f} | {100 * np.nanmean(ctx['tcshot'] - ctx['source']):+.2f} |")
    L += ["", "Per cell (all sets, k = 5): " + "; ".join(
        f"{b} / {r}: " + ", ".join(f"{LAB[m]} {100 * np.nanmean(unit(m, [(b, r)])):.2f}" for m in METHODS) for b, r in CELLS), ""]

    L += ["## Pre-registered tests", "", "| Test | mean diff (pp) | better | p | verdict |", "|---|---|---|---|---|"]
    ds = [diff(A["tcshot"], A["shot"]), diff(A["tcshot"], A["source"])]; ps = [wil(x) for x in ds]; pa = holm(ps)
    L.append(line("N1 TC-SHOT - SHOT", ds[0], ps[0], pa[0]))
    L.append(line("N2 TC-SHOT - source", ds[1], ps[1], pa[1]))
    fr, g = [], []
    for t, s in UNITS:
        for b, r in CELLS:
            x = flip(path("source", t, b, r, s)); a1 = acc(path("tcshot", t, b, r, s)); a0 = acc(path("shot", t, b, r, s))
            if None not in (x, a1, a0):
                fr.append(x); g.append(a1 - a0)
    if len(fr) > 3:
        rho, p = spearmanr(fr, g)
        v = "SUPPORTED" if (rho > 0 and p < 0.05) else "CONTRADICTED" if (rho < 0 and p < 0.05) else "NOT SUPPORTED"
        rows.append({"test": "N3 flip rate vs TC-SHOT - SHOT (Spearman)", "mean_pp": rho, "better": "", "n": len(fr), "p": p,
                     "p_holm": "", "verdict": v})
        L.append(f"| N3 flip rate of source vs TC-SHOT - SHOT | rho = {rho:.3f} | n = {len(fr)} runs | {p:.3g} | {v} |")
    L += ["", "| Secondary | mean diff (pp) | better | p | |", "|---|---|---|---|---|",
          line("(secondary) SHOT - source", diff(A["shot"], A["source"]), primary=False)]
    A1 = {m: unit(m, k=1) for m in METHODS}
    L.append(line("(secondary) k = 1: TC-SHOT - SHOT", diff(A1["tcshot"], A1["shot"]), primary=False))
    keep = a_grade()
    if keep:
        AA = {m: unit(m, keep=keep) for m in METHODS}
        L.append(line("(secondary) A-grade recordings only: TC-SHOT - SHOT", diff(AA["tcshot"], AA["shot"]), primary=False))
    gr = [(t, s) for t in ("gr_h2", "gr_h3", "gr_h4") for s in SEEDS]; zh = [("zhj_h4", s) for s in SEEDS]
    for name, us in (("GR only (15 units)", gr), ("ZHJ only (5 units; minimum attainable p = 0.0625)", zh)):
        L.append(line(f"(secondary) {name}: TC-SHOT - SHOT", diff(unit("tcshot", units=us), unit("shot", units=us)), primary=False))
    if len(fr) > 3:
        L += ["", f"Flip rate of the source predictions: median {np.median(fr):.3f} (range {min(fr):.3f}-{max(fr):.3f})."]

    if missing:
        L += ["", f"## MISSING RUNS ({len(set(missing))}): " + ", ".join(sorted(set(missing))[:20])]
    open(f"{OUT}/RESULTS_V14.md", "w", encoding="utf-8").write("\n".join(L) + "\n")
    with open(f"{OUT}/tables_v14.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    print("\n".join(L))


if __name__ == "__main__":
    main()

"""v8 results -> results_v8/RESULTS_V8.md (+ tables_v8.csv). Every number is read from saved prediction streams.

PRE-REGISTERED PRIMARY COMPARISONS (fixed before any v8 run). Unit: inductive window accuracy with causal smoothing
k = 5 (v6 / v7 convention), one value per (outer scene, seed) pair -> 20 paired values, two-sided Wilcoxon signed-rank.
  P1 (part A, replication on v5 data): TC-SHOT - SHOT, pooled over 2 backbones x 2 front ends (median, T-DASC).
  P2 (part B, representation): source accuracy of RD-GRU - PN-GRU(T-DASC) and Fuse-GRU - PN-GRU(T-DASC);
     Holm correction over these two tests.
  P3 (part B, generality): TC-SHOT - SHOT pooled over the 5 representations (fixed configurations).
  P4 (part C, budget): TC-SHOT after a 2-min prefix - source, on the common evaluation set, pooled over 2 backbones.
Verdict: BETTER (mean > 0, p < 0.05), WORSE (mean < 0, p < 0.05), otherwise NO SIGNIFICANT DIFFERENCE.
Everything else is secondary / descriptive.
"""
import csv, glob, json, os
import numpy as np
from scipy.stats import wilcoxon

from .aggregate import smooth_acc

OUT = "results_v8"
BACKBONES, REFS, K = ["PN-GRU", "PCT-4D"], ["median", "tdasc"], 5
PAIRS = [(f, s) for f in range(4) for s in range(5)]
A_METHODS = ["source", "adabn", "tent", "shot", "tcshot_nosmooth", "tcshot_nofilter", "tcshot"]
REPS = ["pc_median", "pc_tdasc", "rd", "ra", "fuse"]
REP_LABEL = {"pc_median": "Point cloud, PN-GRU (median)", "pc_tdasc": "Point cloud, PN-GRU (T-DASC)", "rd": "Range-Doppler, RD-GRU",
             "ra": "Range-azimuth, RA-GRU", "fuse": "Fusion PC(T-DASC)+RD, Fuse-GRU"}
MINUTES = ["1", "2", "5", "10"]
CLASSES = ["lane change", "straight ahead", "left turn waiting", "left turn", "pull over", "stop", "slow down", "right turn"]
rows = []
missing = []


def wil(d):
    d = np.asarray(d, float)
    return float(wilcoxon(d).pvalue) if len(d) > 3 and np.any(d) else float("nan")


def verdict(d, p=None):
    d = np.asarray(d, float); p = wil(d) if p is None else p
    if p < 0.05:
        return ("BETTER" if d.mean() > 0 else "WORSE"), p
    return "NO SIGNIFICANT DIFFERENCE", p


def acc(path, k):
    if not os.path.exists(path):
        missing.append(path); return None
    return smooth_acc(path, k)


def a_path(m, b, r, f, s):
    if m == "source":
        return f"runs_v8/a_main_src/{b}__{r}__o{f}__s{s}/test_predictions.npz"
    return f"runs_v8/a_main_tta/{m}__{b}__{r}__o{f}__s{s}/adapt_predictions_inductive.npz"


def b_path(m, k, f, s):
    if m == "source":
        return f"runs_v8/b_src/{k}__o{f}__s{s}/test_predictions.npz"
    return f"runs_v8/b_adapt/{m}__{k}__o{f}__s{s}/adapt_predictions_inductive.npz"


def pooled(fn, keys):
    """fn(key, f, s) -> value or None; mean over keys per pair; pairs with any None are dropped."""
    d = []
    for f, s in PAIRS:
        v = [fn(k, f, s) for k in keys]
        if all(x is not None for x in v):
            d.append(float(np.mean(v)))
    return np.array(d)


def fmt(d):
    return f"{100 * d.mean():+.2f} pp, better in {(d > 0).sum()}/{len(d)}"


def main():
    os.makedirs(OUT, exist_ok=True)
    S = ["# v8 results (final experiments on recordings_v5)", "",
         "Unit: inductive window accuracy (%) on the held-out scene (leave-one-scene-out), 4 scenes x 5 seeds; "
         "k = causal smoothing window (k = 5 is the pre-registered unit).", ""]
    # ------------------------------------------------------------------------------------------------ part A
    A = {}
    for m in A_METHODS:
        for b in BACKBONES:
            for r in REFS:
                if m == "adabn" and b != "PCT-4D":
                    continue
                for f, s in PAIRS:
                    p = a_path(m, b, r, f, s)
                    A[(m, b, r, f, s)] = (acc(p, 1), acc(p, K)) if os.path.exists(p) else (missing.append(p) or None)
    S += ["## Part A: final pipeline on v5 data", "", "| method | " + " | ".join(f"{b} {r} (k1 / k5)" for b in BACKBONES for r in REFS) + " |",
          "|---" * 5 + "|"]
    for m in A_METHODS:
        cells = []
        for b in BACKBONES:
            for r in REFS:
                v = [A.get((m, b, r, f, s)) for f, s in PAIRS]
                v = [x for x in v if x]
                cells.append(f"{100*np.mean([x[0] for x in v]):.2f} / {100*np.mean([x[1] for x in v]):.2f}" if v else "n/a")
                if v:
                    rows.append(dict(part="A", method=m, backbone=b, ref=r, k1=np.mean([x[0] for x in v]), k5=np.mean([x[1] for x in v]),
                                     worst_scene_k5=min(np.mean([A[(m, b, r, f, s)][1] for s in range(5) if A.get((m, b, r, f, s))]) for f in range(4)), n=len(v)))
        S.append(f"| {m} | " + " | ".join(cells) + " |")
    get = lambda m: (lambda key, f, s: (A.get((m,) + key + (f, s)) or (None, None))[1])
    keys = [(b, r) for b in BACKBONES for r in REFS]
    d = pooled(lambda key, f, s: None if get("tcshot")(key, f, s) is None or get("shot")(key, f, s) is None
               else get("tcshot")(key, f, s) - get("shot")(key, f, s), keys)
    v, p = verdict(d)
    S += ["", f"**P1 (pre-registered): TC-SHOT - SHOT, k = 5, pooled over 2 backbones x 2 front ends: {fmt(d)}, p = {p:.3g} -> {v}**", ""]
    for name, a_, b_ in (("TC-SHOT w/o filter - SHOT", "tcshot_nofilter", "shot"), ("TC-SHOT w/o smoothing - SHOT", "tcshot_nosmooth", "shot"),
                         ("TC-SHOT - source", "tcshot", "source"), ("SHOT - source", "shot", "source")):
        dd = pooled(lambda key, f, s: None if get(a_)(key, f, s) is None or get(b_)(key, f, s) is None else get(a_)(key, f, s) - get(b_)(key, f, s), keys)
        if len(dd):
            S.append(f"- secondary: {name}: {fmt(dd)}, p = {wil(dd):.3g}")
    # per-class recall of the full pipeline (PN-GRU, T-DASC, TC-SHOT), k = 1, pooled over all runs
    cm = np.zeros((8, 8), int)
    for f, s in PAIRS:
        pth = a_path("tcshot", "PN-GRU", "tdasc", f, s)
        if os.path.exists(pth):
            z = np.load(pth); np.add.at(cm, (z["y"], z["prob"].argmax(1)), 1)
    if cm.sum():
        rec = cm.diagonal() / np.maximum(cm.sum(1), 1)
        S += ["", "Per-class recall, PN-GRU + T-DASC + TC-SHOT (k = 1, all scenes and seeds): " +
              ", ".join(f"{c} {100*x:.1f}" for c, x in zip(CLASSES, rec))]
        np.savetxt(f"{OUT}/confusion_pngru_tdasc_tcshot.csv", cm, fmt="%d", delimiter=",")
    # robustness / early recognition from the final source models
    for key, label in (("tilt_eval", "Mounting tilt (deg) -> source accuracy"), ("early", "Early recognition (fraction of window) -> source accuracy")):
        S.append(f"\n{label}:")
        for b in BACKBONES:
            for r in REFS:
                vals = {}
                for f, s in PAIRS:
                    q = f"runs_v8/a_main_src/{b}__{r}__o{f}__s{s}/result.json"
                    if os.path.exists(q):
                        for kk, x in json.load(open(q)).get(key, {}).items():
                            vals.setdefault(kk, []).append(x)
                if vals:
                    S.append(f"- {b} {r}: " + ", ".join(f"{kk}: {100*np.mean(x):.1f}" for kk, x in sorted(vals.items(), key=lambda t: float(t[0]))))
    # ------------------------------------------------------------------------------------------------ part B
    B = {}
    for m in ("source", "shot", "tcshot"):
        for k in REPS:
            for f, s in PAIRS:
                B[(m, k, f, s)] = acc(b_path(m, k, f, s), K)
    S += ["", "## Part B: representation study (fixed recipe; SHOT / TC-SHOT fixed configurations)", "",
          "| representation | source | SHOT | TC-SHOT | worst scene (TC-SHOT) |", "|---|---|---|---|---|"]
    for k in REPS:
        cells = []
        for m in ("source", "shot", "tcshot"):
            v = [B[(m, k, f, s)] for f, s in PAIRS if B[(m, k, f, s)] is not None]
            cells.append(f"{100*np.mean(v):.2f}" if v else "n/a")
            if v:
                rows.append(dict(part="B", method=m, backbone=k, ref="", k1="", k5=np.mean(v), worst_scene_k5="", n=len(v)))
        ws = [np.mean([B[("tcshot", k, f, s)] for s in range(5) if B[("tcshot", k, f, s)] is not None] or [np.nan]) for f in range(4)]
        S.append(f"| {REP_LABEL[k]} | " + " | ".join(cells) + f" | {100*np.nanmin(ws):.2f} |")
    tests = []
    for k in ("rd", "fuse"):
        dd = pooled(lambda key, f, s: None if B[("source", key, f, s)] is None or B[("source", "pc_tdasc", f, s)] is None
                    else B[("source", key, f, s)] - B[("source", "pc_tdasc", f, s)], [k])
        tests.append((k, dd, wil(dd) if len(dd) else float("nan")))
    ps = sorted(range(len(tests)), key=lambda i: tests[i][2])
    holm = {}
    run = 0.0
    for rank, i in enumerate(ps):
        run = max(run, min(1.0, tests[i][2] * (len(tests) - rank)))
        holm[i] = run
    S.append("")
    for i, (k, dd, p) in enumerate(tests):
        if len(dd):
            v, _ = verdict(dd, holm[i])
            S.append(f"**P2 (pre-registered): source {REP_LABEL[k]} - PN-GRU (T-DASC): {fmt(dd)}, p = {p:.3g}, Holm p = {holm[i]:.3g} -> {v}**")
    dd = pooled(lambda key, f, s: None if B[("tcshot", key, f, s)] is None or B[("shot", key, f, s)] is None
                else B[("tcshot", key, f, s)] - B[("shot", key, f, s)], REPS)
    if len(dd):
        v, p = verdict(dd)
        S.append(f"\n**P3 (pre-registered): TC-SHOT - SHOT pooled over the 5 representations: {fmt(dd)}, p = {p:.3g} -> {v}**")
    for k in REPS:
        dd = pooled(lambda key, f, s: None if B[("tcshot", key, f, s)] is None or B[("shot", key, f, s)] is None
                    else B[("tcshot", key, f, s)] - B[("shot", key, f, s)], [k])
        if len(dd):
            S.append(f"- secondary: TC-SHOT - SHOT, {REP_LABEL[k]}: {fmt(dd)}, p = {wil(dd):.3g}")
    # ------------------------------------------------------------------------------------------------ part C
    C = {}
    for m in ("shot", "tcshot"):
        for b in BACKBONES:
            for f, s in PAIRS:
                d0 = f"runs_v8/c_calib/{m}__{b}__o{f}__s{s}"
                C[("source", m, b, f, s)] = acc(d0 + "/source.npz", K)
                for t in MINUTES:
                    C[(m, t, b, f, s)] = acc(d0 + f"/T{t}.npz", K)
    S += ["", "## Part C: calibration budget (adapt once on the first T minutes; same evaluation set for every T)", "",
          "| backbone (T-DASC) | source | " + " | ".join(f"SHOT {t} min" for t in MINUTES) + " | " + " | ".join(f"TC-SHOT {t} min" for t in MINUTES) + " |",
          "|---" * (2 + 2 * len(MINUTES)) + "|"]
    for b in BACKBONES:
        src = [C[("source", "tcshot", b, f, s)] for f, s in PAIRS if C[("source", "tcshot", b, f, s)] is not None]
        cells = [f"{100*np.mean(src):.2f}" if src else "n/a"]
        for m in ("shot", "tcshot"):
            for t in MINUTES:
                v = [C[(m, t, b, f, s)] for f, s in PAIRS if C[(m, t, b, f, s)] is not None]
                cells.append(f"{100*np.mean(v):.2f}" if v else "n/a")
        S.append(f"| {b} | " + " | ".join(cells) + " |")
    dd = pooled(lambda b, f, s: None if C[("tcshot", "2", b, f, s)] is None or C[("source", "tcshot", b, f, s)] is None
                else C[("tcshot", "2", b, f, s)] - C[("source", "tcshot", b, f, s)], BACKBONES)
    if len(dd):
        v, p = verdict(dd)
        S.append(f"\n**P4 (pre-registered): TC-SHOT after 2 min - source, pooled over backbones: {fmt(dd)}, p = {p:.3g} -> {v}**")
    for t in MINUTES:
        dd = pooled(lambda b, f, s: None if C[("tcshot", t, b, f, s)] is None or C[("shot", t, b, f, s)] is None
                    else C[("tcshot", t, b, f, s)] - C[("shot", t, b, f, s)], BACKBONES)
        if len(dd):
            S.append(f"- secondary: TC-SHOT - SHOT after {t} min: {fmt(dd)}, p = {wil(dd):.3g}")
    S += ["", f"Missing prediction files: {len(set(missing))}" + ("" if not missing else " -> " + ", ".join(sorted(set(missing))[:10]))]
    open(f"{OUT}/RESULTS_V8.md", "w", encoding="utf-8").write("\n".join(S) + "\n")
    if rows:
        with open(f"{OUT}/tables_v8.csv", "w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, list(rows[0].keys())); w.writeheader(); w.writerows(rows)
    print("\n".join(S))


if __name__ == "__main__":
    main()

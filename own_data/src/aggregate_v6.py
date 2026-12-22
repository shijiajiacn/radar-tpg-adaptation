"""v6 results -> results_v6/RESULTS_V6.md (+ tables_v6.csv). Every number is read from saved prediction streams.

PRE-REGISTERED PRIMARY COMPARISON (fixed before any v6 run):
  TC-SHOT minus SHOT (v5), inductive window accuracy with causal smoothing k = 5, averaged per (outer fold, seed) pair
  over the 2 backbones x 2 front ends (median, T-DASC) -> 20 paired values, two-sided Wilcoxon signed-rank test.
  Verdict per dataset: BETTER (mean > 0 and p < 0.05), WORSE (mean < 0 and p < 0.05), otherwise NO SIGNIFICANT DIFFERENCE.
Everything else (k = 1, per backbone / front end, ablations, other baselines) is secondary.
"""
import json, os
from collections import defaultdict
import numpy as np
from scipy.stats import wilcoxon

from .aggregate import smooth_acc

BACKBONES, REFS, K = ["PN-GRU", "PCT-4D"], ["median", "tdasc"], 5
METHODS = ["source", "acts", "tent", "shot", "tcshot_nosmooth", "tcshot_nofilter", "tcshot"]
LABEL = {"source": "Source model", "acts": "ACTS (v4)", "tent": "TENT", "shot": "SHOT", "tcshot": "TC-SHOT",
         "tcshot_nofilter": "TC-SHOT w/o temporal filter", "tcshot_nosmooth": "TC-SHOT w/o temporal smoothing"}
PAIRS = [(f, s) for f in range(4) for s in range(5)]
OUT = "results_v6"


def wil(d):
    d = np.asarray(d, float)
    return float(wilcoxon(d).pvalue) if len(d) > 3 and np.any(d) else float("nan")


def npz_of(m, b, r, f, s):
    if m == "source":
        return f"runs/main_src/{b}__{r}__o{f}__s{s}/test_predictions.npz"
    if m == "acts":
        return f"runs/main_acts/{b}__{r}__o{f}__s{s}/adapt_predictions_inductive.npz"
    if m in ("tent", "shot"):
        return f"runs_v5/main_tta/{m}__{b}__{r}__o{f}__s{s}/adapt_predictions_inductive.npz"
    return f"runs_v6/main/{m}__{b}__{r}__o{f}__s{s}/adapt_predictions_inductive.npz"


def verdict(d):
    d = np.asarray(d, float); p = wil(d)
    if p < 0.05:
        return ("BETTER" if d.mean() > 0 else "WORSE"), p
    return "NO SIGNIFICANT DIFFERENCE", p


def main():
    os.makedirs(OUT, exist_ok=True)
    acc = {}                                           # (b, r, m) -> {(f, s): (k1, k5)}
    missing = []
    for b in BACKBONES:
        for r in REFS:
            for m in METHODS:
                v = {}
                for f, s in PAIRS:
                    p = npz_of(m, b, r, f, s)
                    if os.path.exists(p):
                        v[(f, s)] = (smooth_acc(p, 1), smooth_acc(p, K))
                    else:
                        missing.append(p)
                acc[(b, r, m)] = v
    S = ["# v6 results: TC-SHOT (temporally consistent SHOT)", "",
         "All numbers: inductive window accuracy (%) on the outer test session, 4 folds x 5 seeds; k = causal smoothing window.",
         f"Missing prediction files: {len(missing)}" + ("" if not missing else " -> " + ", ".join(missing[:10]))]
    # ---------------------------------------------------------------------------------------------- primary test
    S += ["", "## 1. Pre-registered primary comparison: TC-SHOT vs SHOT (k = 5, pooled over 2 backbones x 2 front ends)", ""]
    d = []
    for kk in PAIRS:
        x = [acc[(b, r, "tcshot")][kk][1] - acc[(b, r, "shot")][kk][1] for b in BACKBONES for r in REFS
             if kk in acc[(b, r, "tcshot")] and kk in acc[(b, r, "shot")]]
        if len(x) == len(BACKBONES) * len(REFS):
            d.append(np.mean(x))
    v, p = verdict(d)
    S.append(f"TC-SHOT - SHOT: {100 * np.mean(d):+.2f} pp over {len(d)} pairs (TC-SHOT better in {int((np.array(d) > 0).sum())}), "
             f"Wilcoxon p = {p:.3g} -> **{v}**")
    json.dump({"diff_pp": 100 * float(np.mean(d)), "n": len(d), "p": p, "verdict": v, "per_pair_pp": [100 * float(x) for x in d]},
              open(f"{OUT}/primary.json", "w"), indent=1)
    # ---------------------------------------------------------------------------------------------- full table
    S += ["", "## 2. All methods (same source models)", "",
          "| Backbone | Front end | Method | Mean k=1 | Worst k=1 | Mean k=5 | Worst k=5 | TC-SHOT - method (k=1) | p | TC-SHOT - method (k=5) | p |",
          "|---|---|---|---|---|---|---|---|---|---|---|"]
    csv = ["backbone,ref,method,n,mean_k1,worst_k1,mean_k5,worst_k5,tc_minus_k1,p_k1,tc_minus_k5,p_k5"]
    pooled = defaultdict(lambda: defaultdict(list))
    for b in BACKBONES:
        for r in REFS:
            tc = acc[(b, r, "tcshot")]
            for m in METHODS:
                v = acc[(b, r, m)]
                if not v:
                    continue
                k1 = np.array([x[0] for x in v.values()]); k5 = np.array([x[1] for x in v.values()])
                w1 = min(np.mean([v[(f, s)][0] for s in range(5) if (f, s) in v]) for f in range(4))
                w5 = min(np.mean([v[(f, s)][1] for s in range(5) if (f, s) in v]) for f in range(4))
                cells = [f"{100 * k1.mean():.2f}", f"{100 * w1:.1f}", f"{100 * k5.mean():.2f}", f"{100 * w5:.1f}"]
                row = [b, r, m, len(k1), k1.mean(), w1, k5.mean(), w5]
                if m != "tcshot" and tc:
                    ks = [kk for kk in v if kk in tc]
                    d1 = np.array([tc[kk][0] - v[kk][0] for kk in ks]); d5 = np.array([tc[kk][1] - v[kk][1] for kk in ks])
                    cells += [f"{100 * d1.mean():+.2f}", f"{wil(d1):.2g}", f"{100 * d5.mean():+.2f}", f"{wil(d5):.2g}"]
                    row += [100 * d1.mean(), wil(d1), 100 * d5.mean(), wil(d5)]
                    for kk in ks:
                        pooled[m][kk].append(tc[kk][1] - v[kk][1])
                else:
                    cells += ["", "", "", ""]; row += ["", "", "", ""]
                S.append(f"| {b} | {r} | {LABEL[m]} | " + " | ".join(cells) + " |")
                csv.append(",".join(map(str, row)))
    S += ["", "TC-SHOT minus method, k = 5, averaged per (fold, seed) pair over all backbone x front-end combinations:"]
    for m, dd in pooled.items():
        x = np.array([np.mean(y) for y in dd.values()])
        S.append(f"- vs {LABEL[m]}: {100 * x.mean():+.2f} pp over {len(x)} pairs (TC-SHOT better in {int((x > 0).sum())}), p = {wil(x):.3g}")
    # ---------------------------------------------------------------------------------------------- pseudo-label diagnostics
    S += ["", "## 3. Pseudo-label diagnostics (final runs, transductive round 1; precision uses target labels for REPORTING only)", "",
          "| Method | Backbone | Front end | kept fraction | precision of kept | precision of all |", "|---|---|---|---|---|---|"]
    for m in ("tcshot", "tcshot_nofilter", "tcshot_nosmooth"):
        for b in BACKBONES:
            for r in REFS:
                kf, pk, pa = [], [], []
                for f, s in PAIRS:
                    p = f"runs_v6/main/{m}__{b}__{r}__o{f}__s{s}/result.json"
                    if not os.path.exists(p):
                        continue
                    x = json.load(open(p))
                    if x.get("no_adaptation_selected"):
                        continue
                    t = x["transductive"][0]
                    kf.append(t["n_pseudo"] / t["n_target"])
                    if t["pseudo_label_precision_for_reporting_only"] is not None:
                        pk.append(t["pseudo_label_precision_for_reporting_only"])
                    pa.append(t["pseudo_label_precision_all_for_reporting_only"])
                if kf:
                    S.append(f"| {LABEL[m]} | {b} | {r} | {np.mean(kf):.3f} | {np.mean(pk) if pk else float('nan'):.3f} | {np.mean(pa):.3f} |")
    # ---------------------------------------------------------------------------------------------- selections
    sel = json.load(open(f"{OUT}/selection.json"))["selected"]
    S += ["", "## 4. Selected configurations (config index into run_v6.METHODS grid, rounds; 0 rounds = no adaptation)", ""]
    for k, v in sorted(sel.items()):
        S.append(f"- {k}: config {v['config']} {' '.join(v['args'][2:])}, rounds {v['rounds']} "
                 f"(inner source {100 * v['inner_source']:.2f} -> {100 * v['inner_adapted']:.2f})")
    open(f"{OUT}/RESULTS_V6.md", "w", encoding="utf-8").write("\n".join(S) + "\n")
    open(f"{OUT}/tables_v6.csv", "w", encoding="utf-8").write("\n".join(csv) + "\n")
    print("\n".join(S))


if __name__ == "__main__":
    main()

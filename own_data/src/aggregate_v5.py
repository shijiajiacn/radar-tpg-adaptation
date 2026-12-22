"""v5 results -> results_v5/RESULTS_V5.md (+ csv). Every number is read from run files and saved prediction streams.

1. TTA comparison: on the same final source models (median and T-DASC front ends), inductive window accuracy of
   source / ACTS (v4 or B' runs/main_acts) / ACTS-noreplay / PL / TENT / SHOT / AdaBN, without and with causal
   smoothing (k = 5); worst session; paired Wilcoxon of ACTS vs each baseline over the 20 (outer fold, seed) pairs.
2. [own data] Mounting-shift grid (15 conditions) per front end: median, median + tilt20 augmentation, PCA
   canonicalisation, per-window anchor (v3), T-DASC; Wilcoxon of T-DASC vs each over the 20 pairs (mean over grid).
3. [own data] Ego-motion simulation per front end.
4. [own data] Deployment cost (results_v5/latency.json).
"""
import glob, json, os
from collections import defaultdict
import numpy as np
from scipy.stats import wilcoxon

from .aggregate import smooth_acc

BACKBONES, REFS, K = ["PN-GRU", "PCT-4D"], ["median", "tdasc"], 5
METHODS = ["source", "acts", "acts_noreplay", "pl", "tent", "shot", "adabn"]
LABEL = {"source": "Source model", "acts": "ACTS (ours)", "acts_noreplay": "ACTS w/o source replay", "pl": "Plain pseudo-labelling",
         "tent": "TENT", "shot": "SHOT", "adabn": "AdaBN"}
PAIRS = [(f, s) for f in range(4) for s in range(5)]
OUT = "results_v5"


def wil(d):
    d = np.asarray(d, float)
    return float(wilcoxon(d).pvalue) if len(d) > 3 and np.any(d) else float("nan")


def npz_of(m, b, r, f, s):
    if m == "source":
        return f"runs/main_src/{b}__{r}__o{f}__s{s}/test_predictions.npz"
    if m == "acts":
        return f"runs/main_acts/{b}__{r}__o{f}__s{s}/adapt_predictions_inductive.npz"
    return f"runs_v5/main_tta/{m}__{b}__{r}__o{f}__s{s}/adapt_predictions_inductive.npz"


def tta_section(S, csv):
    S.append("\n## 1. Test-time adaptation: ACTS vs baselines (inductive; window accuracy %; same source models)\n")
    S.append("| Backbone | Front end | Method | Mean k=1 | Worst k=1 | Mean k=5 | Worst k=5 | ACTS - method (k=1) | p | ACTS - method (k=5) | p |")
    S.append("|---|---|---|---|---|---|---|---|---|---|---|")
    csv.append("backbone,ref,method,n,mean_k1,worst_k1,mean_k5,worst_k5,acts_minus_k1,p_k1,acts_minus_k5,p_k5")
    pooled = defaultdict(lambda: defaultdict(list))
    for b in BACKBONES:
        for r in REFS:
            acc = {}
            for m in METHODS:
                v = {}
                for f, s in PAIRS:
                    p = npz_of(m, b, r, f, s)
                    if os.path.exists(p):
                        v[(f, s)] = (smooth_acc(p, 1), smooth_acc(p, K))
                if v:
                    acc[m] = v
            for m, v in acc.items():
                k1 = np.array([x[0] for x in v.values()]); k5 = np.array([x[1] for x in v.values()])
                w1 = min(np.mean([v[(f, s)][0] for s in range(5) if (f, s) in v]) for f in range(4))
                w5 = min(np.mean([v[(f, s)][1] for s in range(5) if (f, s) in v]) for f in range(4))
                cells = [f"{100 * k1.mean():.2f}", f"{100 * w1:.1f}", f"{100 * k5.mean():.2f}", f"{100 * w5:.1f}"]
                row = [b, r, m, len(k1), k1.mean(), w1, k5.mean(), w5]
                if m != "acts" and "acts" in acc:
                    ks = [kk for kk in v if kk in acc["acts"]]
                    d1 = np.array([acc["acts"][kk][0] - v[kk][0] for kk in ks]); d5 = np.array([acc["acts"][kk][1] - v[kk][1] for kk in ks])
                    cells += [f"{100 * d1.mean():+.2f}", f"{wil(d1):.2g}", f"{100 * d5.mean():+.2f}", f"{wil(d5):.2g}"]
                    row += [100 * d1.mean(), wil(d1), 100 * d5.mean(), wil(d5)]
                    for kk in ks:
                        pooled[(r, m)][kk].append(acc["acts"][kk][1] - v[kk][1])
                else:
                    cells += ["", "", "", ""]
                    row += ["", "", "", ""]
                S.append(f"| {b} | {r} | {LABEL[m]} | " + " | ".join(cells) + " |")
                csv.append(",".join(map(str, row)))
    S.append("\nACTS minus baseline with smoothing (k=5), averaged over the backbones available per (fold, seed) pair:")
    for (r, m), d in sorted(pooled.items()):
        dd = np.array([np.mean(x) for x in d.values()])
        S.append(f"- {r} | ACTS vs {LABEL[m]}: {100 * dd.mean():+.2f} pp over {len(dd)} pairs (ACTS better in {(dd > 0).sum()}), p={wil(dd):.3g}")
    sel = "results_v5/selection_tta.json"
    if os.path.exists(sel):
        d = json.load(open(sel))["selected"]
        S.append("\nSelected baseline configurations (config index into run_v5.METHODS grid, rounds; 0 rounds = no adaptation):")
        for k, v in sorted(d.items()):
            S.append(f"- {k}: config {v['config']} {v['args']}, rounds {v['rounds']}, inner source {100 * v['inner_source']:.2f} -> "
                     f"adapted {100 * v['inner_adapted']:.2f}")
    pl = [s for f in glob.glob("runs_v5/main_tta/*/result.json") for s in json.load(open(f)).get("transductive", [])
          if s.get("pseudo_label_precision_for_reporting_only") is not None]
    if pl:
        S.append(f"\nBaseline pseudo-label precision (PL / ACTS-noreplay / SHOT, transductive, all rounds): "
                 f"{100 * np.mean([s['pseudo_label_precision_for_reporting_only'] for s in pl]):.1f}% (reporting only)")


def robust_section(S, csv):
    R = [json.load(open(f)) for f in glob.glob("runs_v5/robust/*/result.json")]
    if not R:
        return
    names = ["median", "median-tilt20", "pca", "anchor", "tdasc"]
    S.append("\n## 2. Mounting-shift grid (source models; window accuracy %; el in {-20..20}, az in {-15,0,15})\n")
    S.append("| Backbone | Front end | 0/0 | Mean over 15 | Worst condition | Mean at |el|=20 | T-DASC - this (mean) | p |")
    S.append("|---|---|---|---|---|---|---|---|")
    key = lambda x: ("median-tilt20" if x["ref"] == "median" and x["aug"] == "tilt20" else x["ref"])
    M = defaultdict(dict)
    for x in R:
        if x["mode"] == "mount":
            M[(x["backbone"], key(x))][(x["outer"], x["seed"])] = x["acc"]
    for b in BACKBONES:
        for nm in names:
            v = M.get((b, nm))
            if not v:
                continue
            conds = list(next(iter(v.values())).keys())
            mean = {kk: np.mean(list(a.values())) for kk, a in v.items()}
            percond = {c: np.mean([a[c] for a in v.values()]) for c in conds}
            far = np.mean([percond[c] for c in conds if abs(int(c.split("|")[0])) == 20])
            cells = [f"{100 * percond['0|0']:.1f}", f"{100 * np.mean(list(mean.values())):.2f}", f"{100 * min(percond.values()):.1f}", f"{100 * far:.1f}"]
            t = M.get((b, "tdasc"), {})
            if nm != "tdasc" and t:
                ks = [kk for kk in mean if kk in t]
                d = np.array([np.mean(list(t[kk].values())) - mean[kk] for kk in ks])
                cells += [f"{100 * d.mean():+.2f}", f"{wil(d):.2g}"]
            else:
                cells += ["", ""]
            S.append(f"| {b} | {nm} | " + " | ".join(cells) + " |")
            csv.append(",".join(map(str, ["mount", b, nm] + [percond[c] for c in conds])))
    E = defaultdict(dict)
    for x in R:
        if x["mode"] == "ego":
            E[(x["backbone"], x["ref"])][(x["outer"], x["seed"])] = x["acc"]
    if E:
        conds = list(next(iter(next(iter(E.values())).values())).keys())
        S.append("\n## 3. Ego-motion simulation (source models; window accuracy %; kind|u m/s|eps m/s)\n")
        S.append("| Backbone | Front end | " + " | ".join(conds) + " |")
        S.append("|---|---|" + "---|" * len(conds))
        for b in BACKBONES:
            for nm in ("median", "anchor", "tdasc"):
                v = E.get((b, nm))
                if v:
                    S.append(f"| {b} | {nm} | " + " | ".join(f"{100 * np.mean([a[c] for a in v.values()]):.1f}" for c in conds) + " |")
                    csv.append(",".join(map(str, ["ego", b, nm] + [np.mean([a[c] for a in v.values()]) for c in conds])))


def main():
    os.makedirs(OUT, exist_ok=True)
    S = [f"# RESULTS V5 (auto-generated) — {os.path.basename(os.getcwd())}\n"]
    csv = []
    tta_section(S, csv)
    robust_section(S, csv)
    if os.path.exists(f"{OUT}/selection_pca.json"):
        S += ["\n## PCA front-end selection\n```", json.dumps({k: (v["aug"], round(v["inner_val"], 4)) for k, v in
                                                              json.load(open(f"{OUT}/selection_pca.json"))["selected"].items()}, indent=1), "```"]
    src5 = [json.load(open(f)) for f in glob.glob("runs_v5/main_src/*/result.json")]
    if src5:
        S.append("\n## New source models (no shift; window accuracy %, mean over 4 folds x 5 seeds)")
        for b in BACKBONES:
            for nm, cond in (("pca", lambda x: x["ref"] == "pca"), ("median-tilt20", lambda x: x["aug"] == "tilt20")):
                v = [x["test_window"]["accuracy"] for x in src5 if x["backbone"] == b and cond(x)]
                if v:
                    S.append(f"- {b} / {nm}: {100 * np.mean(v):.2f} (n={len(v)})")
    if os.path.exists(f"{OUT}/latency.json"):
        S += ["\n## 4. Deployment cost\n```", open(f"{OUT}/latency.json").read(), "```"]
    open(f"{OUT}/RESULTS_V5.md", "w", encoding="utf-8").write("\n".join(S) + "\n")
    open(f"{OUT}/tables_v5.csv", "w").write("\n".join(csv) + "\n")
    print("\n".join(S)[:40000])


if __name__ == "__main__":
    main()

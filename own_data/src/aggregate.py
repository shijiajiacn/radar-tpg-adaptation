"""Tables, figures and statistics for the v4 pipeline study. Every number is read from runs/*/result.json and the saved
prediction streams (*.npz).

Headline (gate G2): full pipeline = T-DASC + ACTS (inductive) + causal stream smoothing (k = 5: the current window and
the 4 previous windows of the same stream, 1-s stride, i.e. an 8-s decision horizon) vs the v2-style baseline (median
front end, source model, no smoothing). Differences are averaged over the backbones within each matched (outer fold,
seed) pair: 20 pairs, two-sided Wilcoxon signed-rank. G2 passes if the mean gain >= 3.0 pp and p < 0.05.
G3 isolates the front end: full pipeline vs median + ACTS + smoothing (same back end). k = 5 is fixed a priori.
"""
import glob, json, os
from collections import defaultdict
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import wilcoxon

BACKBONES, REFS = ["PN-GRU", "PCT-4D"], ["median", "anchor", "tdasc"]
LBL = {"median": "Median-centred (v2)", "anchor": "Per-window anchor (v3)", "tdasc": "T-DASC (ours)"}
NAME = {("median", "source"): "Median (v2)", ("median", "ind"): "Median + ACTS", ("anchor", "source"): "Per-window anchor (v3)",
        ("tdasc", "source"): "T-DASC", ("tdasc", "ind"): "T-DASC + ACTS"}
OUT, G2_PP, SMOOTH_K = "results", 3.0, 5


def J(p):
    return json.load(open(p))


def load(pat):
    return [dict(J(f), _dir=os.path.dirname(f)) for f in glob.glob(pat)]


def acc_of(r, kind):
    if kind == "source":
        return r["test_window"]["accuracy"] if "test_window" in r else r["source_window"]["accuracy"]
    return r["transductive"][-1]["window"]["accuracy"] if kind == "trans" else r["inductive"][-1]["window"]["accuracy"]


def ms(v):
    v = np.asarray(v, float) * 100
    return f"{v.mean():.2f} $\\pm$ {v.std(ddof=1) if len(v) > 1 else 0:.2f}"


def wil(d):
    d = np.asarray(d, float)
    return float(wilcoxon(d).pvalue) if len(d) > 3 and np.any(d) else float("nan")


def smooth_acc(npz_path, k):
    """Causal smoothing: mean probability of the current and the k-1 previous windows of the same stream."""
    d = np.load(npz_path); prob, y, rec = d["prob"], d["y"], d["rec"]
    start = d["start"] if "start" in d.files else np.arange(len(rec))
    sm = np.zeros_like(prob)
    for r in np.unique(rec):
        idx = np.where(rec == r)[0]; idx = idx[np.argsort(start[idx], kind="stable")]
        c = np.cumsum(prob[idx], 0)
        for j, ii in enumerate(idx):
            lo = max(0, j - k + 1)
            sm[ii] = (c[j] - (c[lo - 1] if lo > 0 else 0)) / (j - lo + 1)
    return float((sm.argmax(1) == y).mean())


def value(src, ada, b, r, kind, k, f, s):
    key = (b, r, f, s)
    # every row (k = 1 included) is computed from the same saved prediction stream, so the table is internally consistent
    if kind == "source":
        if key not in src:
            return None
        return smooth_acc(os.path.join(src[key]["_dir"], "test_predictions.npz"), k)
    if key not in ada or "inductive" not in ada[key]:
        return None
    return smooth_acc(os.path.join(ada[key]["_dir"], "adapt_predictions_inductive.npz"), k)


def pipeline_section(src, ada, S):
    rows = [("median", "source", 1), ("median", "source", SMOOTH_K), ("median", "ind", 1), ("median", "ind", SMOOTH_K),
            ("anchor", "source", 1), ("anchor", "source", SMOOTH_K),
            ("tdasc", "source", 1), ("tdasc", "source", SMOOTH_K), ("tdasc", "ind", 1), ("tdasc", "ind", SMOOTH_K)]
    tex = ["\\begin{tabular}{lllccccc}", "\\toprule",
           "Backbone & Pipeline & Smoothing & Mean & Worst & H1 / H2 / H3 / H4 & $\\Delta$ vs. v2 & $p$ \\\\", "\\midrule"]
    S.append(f"\n## Pipeline, stage by stage (window accuracy %, ACTS inductive, smoothing = causal k={SMOOTH_K})\n")
    full_pairs, g3_pairs = defaultdict(list), defaultdict(list)
    keys = [(f, s) for f in range(4) for s in range(5)]
    for b in BACKBONES:
        base = {kk: value(src, ada, b, "median", "source", 1, *kk) for kk in keys}
        for r, kind, k in rows:
            vals = {kk: value(src, ada, b, r, kind, k, *kk) for kk in keys}
            vals = {kk: v for kk, v in vals.items() if v is not None}
            if not vals:
                continue
            a = np.array(list(vals.values()))
            folds = [np.mean([v for (f, s), v in vals.items() if f == ff]) for ff in range(4)]
            ks = [kk for kk in vals if base.get(kk) is not None]
            d = np.array([vals[kk] - base[kk] for kk in ks])
            p = wil(d)
            lab = NAME[(r, kind)]
            S.append(f"- {b} | {lab} | k={k}: mean {100*a.mean():.2f}, worst {100*min(folds):.2f}, folds "
                     + " / ".join(f"{100*x:.1f}" for x in folds) + f", delta vs v2 {100*d.mean():+.2f} pp, p={p:.3g}")
            tex.append(f"{b} & {lab} & {'k=' + str(k) if k > 1 else '--'} & {100*a.mean():.2f} & {100*min(folds):.2f} & "
                       + " / ".join(f"{100*x:.1f}" for x in folds) + f" & {100*d.mean():+.2f} & {'--' if np.isnan(p) else f'{p:.2g}'} \\\\")
            if (r, kind, k) == ("tdasc", "ind", SMOOTH_K):
                for kk in ks:
                    full_pairs[kk].append(vals[kk] - base[kk])
                    m = value(src, ada, b, "median", "ind", SMOOTH_K, *kk)
                    if m is not None:
                        g3_pairs[kk].append(vals[kk] - m)
        tex.append("\\midrule")
    tex[-1] = "\\bottomrule"; tex.append("\\end{tabular}")
    for nm, pairs, crit in (("G2 (full pipeline vs v2 baseline)", full_pairs, G2_PP),
                            ("G3 (front end under equal back end: full pipeline vs median + ACTS + smoothing)", g3_pairs, 0.0)):
        if pairs:
            d = np.array([np.mean(v) for v in pairs.values()])
            p = wil(d) if len(d) > 3 else float("nan")
            ok = 100 * d.mean() >= crit and p < 0.05
            S.append(f"\n## {nm}: {100*d.mean():+.2f} pp over {len(d)} (fold, seed) pairs (averaged over backbones), "
                     f"Wilcoxon p={p:.3g} -> {'PASSED' if ok else 'NOT passed'} (criterion >= {crit} pp and p < 0.05)")
    S.append("\n## Causal smoothing curve (mean window accuracy %, k = 1..5)")
    for b in BACKBONES:
        for r, kind in (("median", "source"), ("tdasc", "source"), ("tdasc", "ind")):
            line = []
            for k in range(1, 6):
                v = [x for x in (value(src, ada, b, r, kind, k, *kk) for kk in keys) if x is not None]
                if v:
                    line.append(f"k={k}: {100*np.mean(v):.2f}")
            if line:
                S.append(f"- {b} | {NAME[(r, kind)]}: " + ", ".join(line))
    return tex


def main():
    os.makedirs(f"{OUT}/tables", exist_ok=True); os.makedirs(f"{OUT}/figures", exist_ok=True)
    S = ["# RESULTS SUMMARY (auto-generated; v4 pipeline study)\n"]
    for f in ("gate.json", "selection_src.json", "selection_acts.json"):
        if os.path.exists(f"{OUT}/{f}"):
            d = J(f"{OUT}/{f}")
            if f == "gate.json":
                S += ["## Gate G1\n```", json.dumps(d, indent=1), "```"]
            else:
                S.append(f"\n## {f}")
                S += [f"- {k}: " + ", ".join(f"{kk}={vv:.4f}" if isinstance(vv, float) else f"{kk}={vv}" for kk, vv in v.items() if kk != "all")
                      for k, v in sorted(d["selected"].items())]
    if os.path.exists(f"{OUT}/gate.json") and not J(f"{OUT}/gate.json")["G1_passed"]:
        S.append("\nG1 failed: final stages were not run by protocol.")
    src = {(r["backbone"], r["ref"], r["outer"], r["seed"]): r for r in load("runs/main_src/*/result.json")}
    ada = {(r["backbone"], r["ref"], r["outer"], r["seed"]): r for r in load("runs/main_acts/*/result.json")}
    if src:
        S.append("\n## Source models and ACTS without smoothing (leave-one-session-out; 4 outer folds x 5 seeds; window accuracy %)\n")
        csv = ["backbone,ref,adapt,n,mean,std,worst,H1,H2,H3,H4,recording"]
        for b in BACKBONES:
            for r in REFS:
                for kind in ("source", "trans", "ind"):
                    D = src if kind == "source" else ada
                    ks = [(b, r, f, s) for f in range(4) for s in range(5) if (b, r, f, s) in D]
                    if not ks or (kind == "ind" and "inductive" not in D[ks[0]]):
                        continue
                    a = [acc_of(D[k], kind) for k in ks]
                    folds = [np.mean([acc_of(D[k], kind) for k in ks if k[2] == f]) for f in range(4)]
                    rec = [(D[k]["test_recording"] if kind == "source" else D[k]["transductive" if kind == "trans" else "inductive"][-1]["recording"])["accuracy"] for k in ks]
                    csv.append(",".join(map(str, [b, r, kind, len(a), np.mean(a), np.std(a, ddof=1), min(folds)] + folds + [np.mean(rec)])))
        open(f"{OUT}/tables/summary_main.csv", "w").write("\n".join(csv) + "\n")
        S += ["```", *csv, "```"]
        S.append("\n## ACTS gain over the same source model (inductive, no smoothing)\n")
        for b in BACKBONES:
            for r in REFS:
                ks = [(b, r, f, s) for f in range(4) for s in range(5) if (b, r, f, s) in ada and "inductive" in ada[(b, r, f, s)]]
                if ks:
                    g = np.array([acc_of(ada[k], "ind") - acc_of(src[k], "source") for k in ks])
                    w0 = min(np.mean([acc_of(src[k], "source") for k in ks if k[2] == f]) for f in range(4))
                    w1 = min(np.mean([acc_of(ada[k], "ind") for k in ks if k[2] == f]) for f in range(4))
                    S.append(f"- {b} / {r}: {100*g.mean():+.2f} pp (better in {(g > 0).sum()}/{len(g)}, p={wil(g):.3g}); worst session {100*w0:.1f} -> {100*w1:.1f}")
        tex_p = pipeline_section(src, ada, S)
        open(f"{OUT}/tables/tab_pipeline.tex", "w").write("\n".join(tex_p) + "\n")
        for key, title, xs, xl in (("tilt_eval", "tilt", [-20, -10, -5, 0, 5, 10, 20], "Added elevation tilt (deg)"),
                                   ("early", "early", ["0.25", "0.5", "0.75", "1.0"], "Observed fraction of the window")):
            fig, axes = plt.subplots(1, len(BACKBONES), figsize=(4.2 * len(BACKBONES), 3), squeeze=False)
            S.append(f"\n## {title} (source models, window accuracy %)\n")
            for ax, b in zip(axes[0], BACKBONES):
                for r in REFS:
                    v = [src[k] for k in src if k[0] == b and k[1] == r and key in src[k]]
                    if not v:
                        continue
                    y = [np.mean([x[key][str(t)] for x in v]) * 100 for t in xs]
                    xx = xs if key == "tilt_eval" else [float(t) * 100 for t in xs]
                    ax.plot(xx, y, marker="o", ms=3, lw=1.8 if r == "tdasc" else 1, label=LBL[r])
                    S.append(f"- {b} / {r}: " + ", ".join(f"{t}: {yy:.1f}" for t, yy in zip(xs, y)))
                ax.set_title(b, fontsize=9); ax.set_xlabel(xl); ax.set_ylabel("Accuracy (%)")
            axes[0][0].legend(fontsize=6); fig.tight_layout()
            fig.savefig(f"{OUT}/figures/fig_{title}.pdf"); fig.savefig(f"{OUT}/figures/fig_{title}.png", dpi=300); plt.close(fig)
        pl = [s for r in ada.values() for s in r["transductive"] if s.get("pseudo_label_precision_for_reporting_only") is not None]
        if pl:
            S.append(f"\n## Pseudo-labels (transductive, all rounds): selected fraction {np.mean([s['n_pseudo']/s['n_target'] for s in pl])*100:.1f}%, "
                     f"precision {np.mean([s['pseudo_label_precision_for_reporting_only'] for s in pl])*100:.1f}% (reporting only)")
        anc = [r.get("anchor_sources_test") for r in src.values() if r["ref"] == "tdasc" and r.get("anchor_sources_test")]
        if anc:
            tot = defaultdict(int)
            for d in anc:
                for k, v in d.items():
                    tot[k] += v
            S.append("## T-DASC anchor source on test windows: " + ", ".join(f"{k} {100*v/sum(tot.values()):.1f}%" for k, v in tot.items()))
    abs_, aba = load("runs/ablation_src/*/result.json"), load("runs/ablation_acts/*/result.json")
    if abs_ or aba:
        S.append("\n## Ablation (PN-GRU, T-DASC, 4 folds x 3 seeds; window accuracy %)\n")
        G = defaultdict(list)
        for r in abs_:
            G["source " + os.path.basename(r["_dir"]).split("__")[0]].append(acc_of(r, "source"))
        for r in aba:
            G["ACTS(transd.) " + os.path.basename(r["_dir"]).split("__")[0]].append(acc_of(r, "trans"))
        for f in range(4):
            for s in range(3):
                if ("PN-GRU", "tdasc", f, s) in src:
                    G["source horizon400 (main)"].append(acc_of(src[("PN-GRU", "tdasc", f, s)], "source"))
                if ("PN-GRU", "tdasc", f, s) in ada:
                    G["ACTS(transd.) full (main)"].append(acc_of(ada[("PN-GRU", "tdasc", f, s)], "trans"))
        t = ["\\begin{tabular}{lc}", "\\toprule", "Setting & Window acc. (\\%) \\\\", "\\midrule"]
        for k, v in sorted(G.items()):
            t.append(f"{k} & {ms(v)} \\\\"); S.append(f"- {k}: {100*np.mean(v):.2f} (n={len(v)})")
        open(f"{OUT}/tables/tab_ablation.tex", "w").write("\n".join(t + ["\\bottomrule", "\\end{tabular}"]) + "\n")
    for f in sorted(glob.glob(f"{OUT}/e0/*.txt")) + sorted(glob.glob(f"{OUT}/pantomime/inspection.md")):
        S += [f"\n## {os.path.relpath(f, OUT)}\n```", open(f, encoding="utf-8").read()[:12000], "```"]
    open(f"{OUT}/RESULTS_SUMMARY.md", "w", encoding="utf-8").write("\n".join(S) + "\n")
    print("\n".join(S)[:30000])


if __name__ == "__main__":
    main()

"""v7 results -> results_v7/RESULTS_V7.md (+ tables_v7.csv). Every number is read from saved prediction streams.

PRE-REGISTERED PRIMARY COMPARISONS (fixed before any v7 run). All: k = 5 causal smoothing, averaged per (fold, seed)
pair over the 2 backbones x 2 front ends, two-sided Wilcoxon signed-rank; verdict BETTER / WORSE (p < 0.05) or
NO SIGNIFICANT DIFFERENCE.
  E1 (own)  : for each stitching (rec, seg8): TC-SHOT adapted with stitched streams minus SHOT, both evaluated on the
              same stitched inductive streams (smoothing crosses gesture changes). 20 pairs.
  E2 (both) : online TC-SHOT minus online SHOT on the continuous stream (prequential). 20 pairs.
  E3 (own)  : gain (TC-SHOT - SHOT) under the strongest mounting rotation (el 20, az 15) minus the gain without rotation,
              paired over (fold, seed) for seeds 0-1 -> 8 pairs (averaged over backbone x front end).
              Secondary (descriptive): Spearman correlation between source accuracy and gain over all units.
"""
import json, os
from collections import defaultdict
import numpy as np
from scipy.stats import wilcoxon, spearmanr

from .stitch import stitched_inductive_acc, causal_smooth

BACKBONES, REFS, K = ["PN-GRU", "PCT-4D"], ["median", "tdasc"], 5
PAIRS = [(f, s) for f in range(4) for s in range(5)]
OUT = "results_v7"
OWN = not os.path.exists("src/aggregate_mmfi.py")


def wil(d):
    d = np.asarray(d, float)
    return float(wilcoxon(d).pvalue) if len(d) > 3 and np.any(d) else float("nan")


def verdict(d):
    p = wil(d)
    return (("BETTER" if np.mean(d) > 0 else "WORSE") if p < 0.05 else "NO SIGNIFICANT DIFFERENCE"), p


def load_npz(p):
    d = np.load(p)
    return d["prob"].astype(np.float64), d["y"], d["rec"], d["start"]


def offline_npz(m, b, r, f, s, st=None):
    if m == "source":
        return f"runs/main_src/{b}__{r}__o{f}__s{s}/test_predictions.npz"
    if m == "shot":
        return f"runs_v5/main_tta/shot__{b}__{r}__o{f}__s{s}/adapt_predictions_inductive.npz"
    if m == "tcshot_v6":
        return f"runs_v6/main/tcshot__{b}__{r}__o{f}__s{s}/adapt_predictions_inductive.npz"
    return f"runs_v7/e1_main/{st}__{m}__{b}__{r}__o{f}__s{s}/adapt_predictions_inductive.npz"


def pooled_primary(acc, m1, m2, pairs):
    d = []
    for kk in pairs:
        x = [acc[(b, r, m1)][kk] - acc[(b, r, m2)][kk] for b in BACKBONES for r in REFS if kk in acc[(b, r, m1)] and kk in acc[(b, r, m2)]]
        if len(x) == len(BACKBONES) * len(REFS):
            d.append(np.mean(x))
    return np.array(d)


def table(S, acc1, acc5, methods, label):
    S += ["| Backbone | Front end | Method | Mean k=1 | Mean k=5 | Worst session k=5 |", "|---|---|---|---|---|---|"]
    for b in BACKBONES:
        for r in REFS:
            for m in methods:
                v1, v5 = acc1[(b, r, m)], acc5[(b, r, m)]
                if not v5:
                    continue
                w = min(np.mean([v5[(f, s)] for s in range(5) if (f, s) in v5]) for f in range(4) if any((f, s) in v5 for s in range(5)))
                S.append(f"| {b} | {r} | {label[m]} | {100 * np.mean(list(v1.values())):.2f} | {100 * np.mean(list(v5.values())):.2f} | {100 * w:.1f} |")


def e1(S, csv):
    S += ["", "## E1. Continuous streams with gesture changes (own data, inductive, stitched evaluation streams)", ""]
    label = {"source": "Source model", "shot": "SHOT", "tcshot_v6": "TC-SHOT (v6, adapted per recording; reference)",
             "tcshot": "TC-SHOT (adapted on stitched streams)", "tcshot_nofilter": "TC-SHOT w/o filter (stitched)"}
    primary = {}
    for st in ("rec", "seg8"):
        acc1, acc5 = defaultdict(dict), defaultdict(dict)
        for b in BACKBONES:
            for r in REFS:
                for m in label:
                    for f, s in PAIRS:
                        p = offline_npz(m, b, r, f, s, st)
                        if os.path.exists(p):
                            P, y, rec, start = load_npz(p)
                            acc1[(b, r, m)][(f, s)] = stitched_inductive_acc(P, y, rec, start, st, s, 1)
                            acc5[(b, r, m)][(f, s)] = stitched_inductive_acc(P, y, rec, start, st, s, K)
        S += [f"### Stitching '{st}'", ""]
        table(S, acc1, acc5, list(label), label)
        d = pooled_primary(acc5, "tcshot", "shot", PAIRS)
        v, p = verdict(d)
        primary[st] = {"diff_pp": 100 * float(d.mean()) if len(d) else None, "n": len(d), "p": p, "verdict": v}
        S += ["", f"**Primary E1 ({st}): TC-SHOT (stitched) - SHOT, k=5: {100 * d.mean():+.2f} pp over {len(d)} pairs "
              f"(better in {int((d > 0).sum())}), p = {p:.3g} -> {v}**"]
        for m2 in ("source", "tcshot_nofilter", "tcshot_v6"):
            d2 = pooled_primary(acc5, "tcshot", m2, PAIRS)
            if len(d2):
                S.append(f"- TC-SHOT (stitched) - {label[m2]}: {100 * d2.mean():+.2f} pp (better in {int((d2 > 0).sum())}/{len(d2)}), p = {wil(d2):.3g}")
        S.append("")
        for (b, r, m), v5 in acc5.items():
            csv.append(f"E1,{st},{b},{r},{m},{len(v5)},{np.mean(list(acc1[(b, r, m)].values()))},{np.mean(list(v5.values()))}")
    return primary


def e2(S, csv):
    S += ["", "## E2. Online / prequential adaptation on one continuous stream (chunk 60 windows, buffer 600)", ""]
    label = {"source": "Source model", "shot": "SHOT (online)", "tcshot": "TC-SHOT (online)"}
    acc1, acc5, curves = defaultdict(dict), defaultdict(dict), defaultdict(list)
    for b in BACKBONES:
        for r in REFS:
            for m in label:
                for f, s in PAIRS:
                    d = f"runs_v7/e2/{m}__{b}__{r}__o{f}__s{s}"
                    if not os.path.exists(d + "/online_predictions.npz"):
                        continue
                    P, y, _, _ = load_npz(d + "/online_predictions.npz")
                    order = np.arange(len(y))
                    acc1[(b, r, m)][(f, s)] = float((P.argmax(1) == y).mean())
                    acc5[(b, r, m)][(f, s)] = float((causal_smooth(P, order, K).argmax(1) == y).mean())
                    q = np.array_split((P.argmax(1) == y).astype(float), 4)
                    curves[m].append([x.mean() for x in q])
    table(S, acc1, acc5, list(label), label)
    d = pooled_primary(acc5, "tcshot", "shot", PAIRS)
    v, p = verdict(d)
    S += ["", f"**Primary E2: online TC-SHOT - online SHOT, k=5: {100 * d.mean():+.2f} pp over {len(d)} pairs "
          f"(better in {int((d > 0).sum())}), p = {p:.3g} -> {v}**"]
    for m1, m2 in (("tcshot", "source"), ("shot", "source")):
        d2 = pooled_primary(acc5, m1, m2, PAIRS)
        S.append(f"- {label[m1]} - {label[m2]}: {100 * d2.mean():+.2f} pp (better in {int((d2 > 0).sum())}/{len(d2)}), p = {wil(d2):.3g}")
    S += ["", "Window accuracy (k=1) per quarter of the stream (mean over all runs):", ""]
    for m in label:
        if curves[m]:
            S.append(f"- {label[m]}: " + " | ".join(f"Q{i + 1} {100 * x:.2f}" for i, x in enumerate(np.mean(curves[m], 0))))
    for (b, r, m), v5 in acc5.items():
        csv.append(f"E2,-,{b},{r},{m},{len(v5)},{np.mean(list(acc1[(b, r, m)].values()))},{np.mean(list(v5.values()))}")
    return {"diff_pp": 100 * float(d.mean()) if len(d) else None, "n": len(d), "p": p, "verdict": v}


def e3(S, csv):
    S += ["", "## E3. Shift severity: additional mounting rotations of the test session (own data, seeds 0-1, inductive)", "",
          "| Rotation (el, az) | Backbone | Front end | Source k=1 | SHOT k=5 | TC-SHOT k=5 | TC-SHOT - SHOT |", "|---|---|---|---|---|---|---|"]
    conds = [(0, 0), (10, 0), (20, 0), (20, 15)]
    pairs = [(f, s) for f in range(4) for s in (0, 1)]
    units = {}
    for c in conds:
        for b in BACKBONES:
            for r in REFS:
                for f, s in pairs:
                    if c == (0, 0):
                        ps = offline_npz("shot", b, r, f, s); pt = offline_npz("tcshot_v6", b, r, f, s)
                        rj = f"runs_v6/main/tcshot__{b}__{r}__o{f}__s{s}/result.json"
                    else:
                        ps = f"runs_v7/e3/shot__{c[0]}_{c[1]}__{b}__{r}__o{f}__s{s}/adapt_predictions_inductive.npz"
                        pt = f"runs_v7/e3/tcshot__{c[0]}_{c[1]}__{b}__{r}__o{f}__s{s}/adapt_predictions_inductive.npz"
                        rj = os.path.dirname(pt) + "/result.json"
                    if not (os.path.exists(ps) and os.path.exists(pt)):
                        continue
                    a_s = stitched_inductive_acc(*load_npz(ps), "none", s, K)
                    a_t = stitched_inductive_acc(*load_npz(pt), "none", s, K)
                    units[(c, b, r, f, s)] = (json.load(open(rj))["source_window"]["accuracy"], a_s, a_t)
                vals = [units[(c, b, r, f, s)] for f, s in pairs if (c, b, r, f, s) in units]
                if vals:
                    v = np.mean(vals, 0)
                    S.append(f"| {c} | {b} | {r} | {100 * v[0]:.2f} | {100 * v[1]:.2f} | {100 * v[2]:.2f} | {100 * (v[2] - v[1]):+.2f} |")
                    csv.append(f"E3,{c[0]}_{c[1]},{b},{r},-,{len(vals)},{v[0]},{v[1]},{v[2]}")
    gain = lambda c, f, s: np.mean([units[(c, b, r, f, s)][2] - units[(c, b, r, f, s)][1] for b in BACKBONES for r in REFS])
    ok = [(f, s) for f, s in pairs if all((c, b, r, f, s) in units for c in ((0, 0), (20, 15)) for b in BACKBONES for r in REFS)]
    d = np.array([gain((20, 15), f, s) - gain((0, 0), f, s) for f, s in ok])
    v, p = verdict(d) if len(d) > 3 else ("NOT ENOUGH DATA", float("nan"))
    S += ["", f"**Primary E3: gain at (20, 15) minus gain at (0, 0): {100 * d.mean():+.2f} pp over {len(d)} pairs "
          f"(larger in {int((d > 0).sum())}), p = {p:.3g} -> {v}**"]
    for c in conds:
        g = [gain(c, f, s) for f, s in pairs if all((c, b, r, f, s) in units for b in BACKBONES for r in REFS)]
        if g:
            S.append(f"- mean gain TC-SHOT - SHOT at {c}: {100 * np.mean(g):+.2f} pp (n = {len(g)}), p = {wil(g):.3g}")
    x = np.array(list(units.values()))
    if len(x) > 3:
        rho, pr = spearmanr(x[:, 0], x[:, 2] - x[:, 1])
        S.append(f"- Spearman(source accuracy, gain) over {len(x)} units: rho = {rho:.3f} (p = {pr:.3g}; units not independent, descriptive)")
    return {"diff_pp": 100 * float(d.mean()) if len(d) else None, "n": len(d), "p": p, "verdict": v}


def main():
    os.makedirs(OUT, exist_ok=True)
    S = ["# v7 results: TC-SHOT under continuous streams, online deployment and shift severity", "",
         f"Dataset: {'own' if OWN else 'MM-Fi'}. k = causal smoothing window (windows of 4 s, stride 1 s)."]
    csv = ["exp,setting,backbone,ref,method,n,mean_k1_or_source,mean_k5_or_shot,tcshot_k5"]
    prim = {}
    if OWN:
        prim["E1"] = e1(S, csv)
    prim["E2"] = e2(S, csv)
    if OWN:
        prim["E3"] = e3(S, csv)
    json.dump(prim, open(f"{OUT}/primary.json", "w"), indent=1)
    open(f"{OUT}/RESULTS_V7.md", "w", encoding="utf-8").write("\n".join(S) + "\n")
    open(f"{OUT}/tables_v7.csv", "w", encoding="utf-8").write("\n".join(csv) + "\n")
    print("\n".join(S))


if __name__ == "__main__":
    main()

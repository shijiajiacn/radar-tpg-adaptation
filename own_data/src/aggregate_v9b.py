"""v9b results -> results_v9b/RESULTS_V9B.md (+ tables_v9b.csv). Every number is read from saved prediction streams.

PRE-REGISTERED PRIMARY COMPARISON (fixed before any v9b run). Unit: inductive window accuracy with causal smoothing
k = 5; two-sided Wilcoxon signed-rank; BETTER (mean > 0, p < 0.05) / WORSE (mean < 0, p < 0.05) / NO SIGNIFICANT
DIFFERENCE. Differences are "TC-SHOT minus the other".
  P7b (Pantomime, subject-disjoint): TC-SHOT - SHOT; per (environment, seed) mean over 2 backbones -> 20 values;
      environments office and open from v9 (runs_v9), industrial and restaurant from v9b (runs_v9b).
Everything else is secondary / descriptive, including the v9 -> v9b change on the two re-run folds.
"""
import argparse, csv, itertools, os
import numpy as np
from scipy.stats import wilcoxon

from .aggregate import smooth_acc

K = 5
BB = ["PN-GRU", "PCT-4D"]
ENVS = ["office", "open", "industrial", "restaurant"]
METHODS = ["source", "adabn", "tent", "shot", "aad", "nrc", "sar", "tcshot"]
PAIRS = [(f, s) for f in range(4) for s in range(5)]
missing, problems = set(), []


def path(pm, ver, m, b, f, s):
    if m == "source":
        return os.path.join(pm, f"runs_{ver}/f_main_src/{b}__median__o{f}__s{s}/test_predictions.npz")
    return os.path.join(pm, f"runs_{ver}/f_main/{m}__{b}__median__o{f}__s{s}/adapt_predictions_inductive.npz")


def acc(p):
    if not os.path.exists(p):
        missing.add(p); return None
    return smooth_acc(p, K)


def wil(d):
    d = np.asarray(d, float)
    return float(wilcoxon(d).pvalue) if len(d) > 3 and np.any(d) else float("nan")


def verdict(d, p):
    if p < 0.05:
        return "BETTER" if np.mean(d) > 0 else "WORSE"
    return "NO SIGNIFICANT DIFFERENCE"


def fmt(d, who="TC-SHOT"):
    d = np.asarray(d); return f"{100 * d.mean():+.2f} pp, {who} better in {(d > 0).sum()}/{len(d)}"


def pct(x):
    return "n/a" if x is None else f"{100 * x:.2f}"


def mean(v):
    v = [x for x in v if x is not None]
    return float(np.mean(v)) if v else None


def same_windows(p, q):
    if not (os.path.exists(p) and os.path.exists(q)):
        return
    a, b = np.load(p), np.load(q)
    ka = np.sort(a["rec"].astype(np.int64) * 10 ** 6 + a["start"]); kb = np.sort(b["rec"].astype(np.int64) * 10 ** 6 + b["start"])
    if not np.array_equal(ka, kb) or not np.array_equal(np.sort(a["y"]), np.sort(b["y"])):
        problems.append(f"evaluation windows differ: {p} vs {q}")


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--pm", required=True); a = ap.parse_args()
    V9, V9B = {}, {}
    for m, b, (f, s) in itertools.product(METHODS, BB, PAIRS):
        if m == "adabn" and b != "PCT-4D":
            continue
        V9[(m, b, f, s)] = acc(path(a.pm, "v9", m, b, f, s))
        if f in (2, 3):
            V9B[(m, b, f, s)] = acc(path(a.pm, "v9b", m, b, f, s))
            same_windows(path(a.pm, "v9", m, b, f, s), path(a.pm, "v9b", m, b, f, s))
    C = {k: (V9B.get(k) if k[2] in (2, 3) else v) for k, v in V9.items()}      # combined, subject-disjoint
    rows = []
    S = ["# v9b results: Pantomime with subject-disjoint industrial / restaurant folds", "",
         "Unit: inductive window accuracy (%) with causal smoothing k = 5. Office and open from v9 (already "
         "subject-disjoint); industrial and restaurant re-run without training recordings of users 1002 / 1009.", "",
         "## Combined (subject-disjoint) table", "",
         "| method | PN-GRU | PCT-4D | " + " | ".join(ENVS) + " | mean |", "|---" * 8 + "|"]
    for m in METHODS:
        cells = [pct(mean([C.get((m, b, f, s)) for f, s in PAIRS])) for b in BB]
        cells += [pct(mean([C.get((m, b, f, s)) for b in BB for s in range(5)])) for f in range(4)]
        allv = mean([C.get((m, b, f, s)) for b in BB for f, s in PAIRS])
        S.append(f"| {m} | " + " | ".join(cells) + f" | {pct(allv)} |"); rows.append(dict(part="F-combined", item=m, value=allv))

    def unit_diff(X, m1, m2, units):
        out = []
        for f, s in units:
            v = [(X.get((m1, b, f, s)), X.get((m2, b, f, s))) for b in BB]
            v = [(x, y) for x, y in v if x is not None and y is not None]
            if len(v) == len(BB) or (len(v) and m2 == "adabn"):
                out.append(np.mean([x - y for x, y in v]))
        return np.array(out)

    d = unit_diff(C, "tcshot", "shot", PAIRS)
    if len(d) == 20:
        S.append(f"\n**P7b (pre-registered): Pantomime (subject-disjoint) TC-SHOT - SHOT: {fmt(d)}, p = {wil(d):.3g} -> {verdict(d, wil(d))}**")
    else:
        S.append(f"\n**P7b: incomplete ({len(d)} of 20 units)**")
    for m in ("source", "tent", "aad", "nrc", "sar"):
        dd = unit_diff(C, "tcshot", m, PAIRS)
        if len(dd):
            S.append(f"- secondary: TC-SHOT - {m}: {fmt(dd)}, p = {wil(dd):.3g}")
    S += ["", "## The two re-run folds: v9 (users shared) vs v9b (subject-disjoint)", "",
          "| method | industrial v9 | industrial v9b | restaurant v9 | restaurant v9b |", "|---|---|---|---|---|"]
    for m in METHODS:
        cells = []
        for f in (2, 3):
            for X in (V9, V9B):
                cells.append(pct(mean([X.get((m, b, f, s)) for b in BB for s in range(5)])))
        S.append(f"| {m} | " + " | ".join(cells) + " |")
    u23 = [(f, s) for f in (2, 3) for s in range(5)]
    for m in ("source", "shot", "tcshot"):
        dd = np.array([mean([V9[(m, b, f, s)] - V9B[(m, b, f, s)] for b in BB]) for f, s in u23
                       if all(V9.get((m, b, f, s)) is not None and V9B.get((m, b, f, s)) is not None for b in BB)])
        if len(dd):
            S.append(f"- secondary: {m}, v9 (shared users) - v9b (disjoint) on industrial + restaurant: {fmt(dd, 'v9')}, p = {wil(dd):.3g}")
    dd = unit_diff(V9B, "tcshot", "shot", u23)
    if len(dd):
        S.append(f"- secondary: TC-SHOT - SHOT on the two re-run folds only (v9b): {fmt(dd)}, p = {wil(dd):.3g}")
    S += ["", f"Missing prediction files: {len(missing)}" + ("" if not missing else " -> " + ", ".join(sorted(missing)[:10])),
          f"Evaluation-window mismatches v9 vs v9b: {len(problems)}" + ("" if not problems else " -> " + "; ".join(problems[:5]))]
    os.makedirs("results_v9b", exist_ok=True)
    open("results_v9b/RESULTS_V9B.md", "w", encoding="utf-8").write("\n".join(S) + "\n")
    with open("results_v9b/tables_v9b.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, ["part", "item", "value"]); w.writeheader(); w.writerows(rows)
    print("\n".join(S))


if __name__ == "__main__":
    main()

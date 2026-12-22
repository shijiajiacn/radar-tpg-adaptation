"""v9 results -> results_v9/RESULTS_V9.md (+ tables_v9.csv). Every number is read from saved prediction streams.

PRE-REGISTERED PRIMARY COMPARISONS (fixed before any v9 run). Unit: inductive window accuracy with causal smoothing
k = 5; two-sided Wilcoxon signed-rank; BETTER (mean > 0, p < 0.05) / WORSE (mean < 0, p < 0.05) / NO SIGNIFICANT
DIFFERENCE. Differences are always "TC-SHOT minus the other".
  P5 (D, own data): TC-SHOT (v8 part A runs) - AaD, - NRC, - SAR (v9, same source models and windows); per
     (scene, seed) mean over 2 backbones x 2 front ends -> 20 values; Holm correction over the 3 tests.
  P6 (E, single-scene transfer): TC-SHOT - SHOT; per ordered scene pair mean over 2 front ends x 3 seeds -> 12 values.
  P7 (F, Pantomime): TC-SHOT - SHOT; per (environment, seed) mean over 2 backbones -> 20 values.
  P8 (G, gesture routine): TC-SHOT after the 2-min routine - source on the routine evaluation set; per (scene, seed)
     mean over 2 backbones -> 20 values.
Everything else is secondary / descriptive.
"""
import argparse, csv, itertools, os
import numpy as np
from scipy.stats import wilcoxon

from .aggregate import smooth_acc

K = 5
BB, REFS, SC = ["PN-GRU", "PCT-4D"], ["median", "tdasc"], range(4)
PAIRS = [(f, s) for f in SC for s in range(5)]
rows, missing = [], set()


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


def holm(ps):
    o = np.argsort(ps); out = np.empty(len(ps)); run = 0.0
    for r, i in enumerate(o):
        run = max(run, min(1.0, ps[i] * (len(ps) - r))); out[i] = run
    return out


def fmt(d):
    d = np.asarray(d); return f"{100 * d.mean():+.2f} pp, TC-SHOT better in {(d > 0).sum()}/{len(d)}"


def mean_or_none(v):
    v = [x for x in v if x is not None]
    return float(np.mean(v)) if v else None


def diffs(a, b, keys, units):
    """a, b: fn(key, unit) -> acc | None ; mean over keys per unit; units with a missing value are dropped."""
    out = []
    for u in units:
        v = [(a(k, u), b(k, u)) for k in keys]
        if all(x is not None and y is not None for x, y in v):
            out.append(np.mean([x - y for x, y in v]))
    return np.array(out)


def pct(x):
    return "n/a" if x is None else f"{100 * x:.2f}"


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--pm", required=True); a = ap.parse_args()
    S = ["# v9 results", "", "Unit: inductive window accuracy (%) with causal smoothing k = 5 unless stated.", ""]
    # ------------------------------------------------------------------------------------------- D
    def own(m, b, r, f, s):
        if m == "source":
            return f"runs_v8/a_main_src/{b}__{r}__o{f}__s{s}/test_predictions.npz"
        if m in ("aad", "nrc", "sar"):
            return f"runs_v9/d_main/{m}__{b}__{r}__o{f}__s{s}/adapt_predictions_inductive.npz"
        return f"runs_v8/a_main_tta/{m}__{b}__{r}__o{f}__s{s}/adapt_predictions_inductive.npz"
    A = {}
    methods = ["source", "adabn", "tent", "shot", "aad", "nrc", "sar", "tcshot"]
    for m, b, r, (f, s) in itertools.product(methods, BB, REFS, PAIRS):
        if not (m == "adabn" and b != "PCT-4D"):
            A[(m, b, r, f, s)] = acc(own(m, b, r, f, s))
    S += ["## Part D: newer source-free baselines on our data (same source models and windows as v8)", "",
          "| method | " + " | ".join(f"{b} {r}" for b in BB for r in REFS) + " | mean | worst scene |", "|---" * 7 + "|"]
    for m in methods:
        cells = []
        for b, r in itertools.product(BB, REFS):
            cells.append(mean_or_none([A.get((m, b, r, f, s)) for f, s in PAIRS]))
        allv = [A.get((m, b, r, f, s)) for b, r, (f, s) in itertools.product(BB, REFS, PAIRS) if A.get((m, b, r, f, s)) is not None]
        ws = [mean_or_none([A.get((m, b, r, f, s)) for b, r, s in itertools.product(BB, REFS, range(5))]) for f in SC]
        S.append(f"| {m} | " + " | ".join(pct(c) for c in cells) + f" | {pct(mean_or_none(allv))} | {pct(min([w for w in ws if w is not None], default=None))} |")
        rows.append(dict(part="D", item=m, value=mean_or_none(allv)))
    keys = [(b, r) for b in BB for r in REFS]
    g = lambda m: (lambda k, u: A.get((m,) + k + u))
    tests = [(m, diffs(g("tcshot"), g(m), keys, PAIRS)) for m in ("aad", "nrc", "sar")]
    ps = holm([wil(d) if len(d) else np.nan for _, d in tests])
    S.append("")
    for (m, d), ph in zip(tests, ps):
        if len(d):
            S.append(f"**P5 (pre-registered): TC-SHOT - {m.upper()}: {fmt(d)}, p = {wil(d):.3g}, Holm p = {ph:.3g} -> {verdict(d, ph)}**")
    for m in ("aad", "nrc", "sar"):
        d = diffs(g(m), g("source"), keys, PAIRS)
        if len(d):
            S.append(f"- secondary: {m.upper()} - source: {100 * d.mean():+.2f} pp, p = {wil(d):.3g}")
    # ------------------------------------------------------------------------------------------- E
    E = {}
    for m, r, i, j, s in itertools.product(("source", "shot", "tcshot"), REFS, SC, SC, range(3)):
        if i != j:
            p = (f"runs_v9/e_src/PN-GRU__{r}__t{i}__o{j}__s{s}/test_predictions.npz" if m == "source"
                 else f"runs_v9/e_adapt/{m}__PN-GRU__{r}__t{i}__o{j}__s{s}/adapt_predictions_inductive.npz")
            E[(m, r, i, j, s)] = acc(p)
    S += ["", "## Part E: single-scene transfer (PN-GRU; train on one scene, test on another; mean over 3 seeds)", ""]
    for r in REFS:
        for m in ("source", "tcshot"):
            S += [f"{m} ({r}); rows = training scene, columns = test scene", "", "| | " + " | ".join(f"H{j + 1}" for j in SC) + " |", "|---" * 5 + "|"]
            for i in SC:
                S.append(f"| H{i + 1} | " + " | ".join("-" if i == j else pct(mean_or_none([E[(m, r, i, j, s)] for s in range(3)])) for j in SC) + " |")
            S.append("")
    for m in ("source", "shot", "tcshot"):
        for r in REFS:
            v = mean_or_none([E[(m, r, i, j, s)] for i, j, s in itertools.product(SC, SC, range(3)) if i != j])
            S.append(f"- mean over the 12 transfers, {m}, {r}: {pct(v)}"); rows.append(dict(part="E", item=f"{m}|{r}", value=v))
    units = [(i, j) for i in SC for j in SC if i != j]
    d = diffs(lambda k, u: E[("tcshot", k[0], u[0], u[1], k[1])], lambda k, u: E[("shot", k[0], u[0], u[1], k[1])],
              [(r, s) for r in REFS for s in range(3)], units)
    if len(d):
        S.append(f"\n**P6 (pre-registered): TC-SHOT - SHOT over the 12 ordered scene pairs: {fmt(d)}, p = {wil(d):.3g} -> {verdict(d, wil(d))}**")
    # ------------------------------------------------------------------------------------------- G
    G = {}
    for m, b, (f, s) in itertools.product(("shot", "tcshot"), BB, PAIRS):
        d0 = f"runs_v9/g_calib/{m}__{b}__o{f}__s{s}"
        G[("source", m, b, f, s)] = acc(d0 + "/source.npz")
        for t in ("1", "2", "5"):
            G[(m, t, b, f, s)] = acc(d0 + f"/T{t}.npz")
    S += ["", "## Part G: calibration with a gesture routine (every gesture for T/8 min; T-DASC models of v8)", "",
          "| backbone | source | SHOT 1 / 2 / 5 min | TC-SHOT 1 / 2 / 5 min |", "|---|---|---|---|"]
    for b in BB:
        src = mean_or_none([G[("source", "tcshot", b, f, s)] for f, s in PAIRS])
        cell = lambda m: " / ".join(pct(mean_or_none([G[(m, t, b, f, s)] for f, s in PAIRS])) for t in ("1", "2", "5"))
        S.append(f"| {b} | {pct(src)} | {cell('shot')} | {cell('tcshot')} |")
    d = diffs(lambda b, u: G[("tcshot", "2", b) + u], lambda b, u: G[("source", "tcshot", b) + u], BB, PAIRS)
    if len(d):
        S.append(f"\n**P8 (pre-registered): TC-SHOT after the 2-min routine - source: {fmt(d)}, p = {wil(d):.3g} -> {verdict(d, wil(d))}**")
    for t in ("1", "2", "5"):
        for m in ("shot", "tcshot"):
            dd = diffs(lambda b, u: G[(m, t, b) + u], lambda b, u: G[("source", m, b) + u], BB, PAIRS)
            if len(dd):
                S.append(f"- secondary: {m} after {t} min routine - source: {100 * dd.mean():+.2f} pp, p = {wil(dd):.3g}")
        dd = diffs(lambda b, u: G[("tcshot", t, b) + u], lambda b, u: G[("shot", t, b) + u], BB, PAIRS)
        if len(dd):
            S.append(f"- secondary: TC-SHOT - SHOT after {t} min routine: {fmt(dd)}, p = {wil(dd):.3g}")
    # ------------------------------------------------------------------------------------------- F
    pm = lambda m, b, f, s: os.path.join(a.pm, f"runs_v9/f_main_src/{b}__median__o{f}__s{s}/test_predictions.npz" if m == "source"
                                         else f"runs_v9/f_main/{m}__{b}__median__o{f}__s{s}/adapt_predictions_inductive.npz")
    P = {}
    pmm = ["source", "adabn", "tent", "shot", "aad", "nrc", "sar", "tcshot"]
    for m, b, (f, s) in itertools.product(pmm, BB, PAIRS):
        if not (m == "adabn" and b != "PCT-4D"):
            P[(m, b, f, s)] = acc(pm(m, b, f, s))
    envs = ["office", "open", "industrial", "restaurant"]
    S += ["", "## Part F: Pantomime (public; leave-one-environment-out; median front end; 21 gestures)", "",
          "| method | PN-GRU | PCT-4D | " + " | ".join(f"{e} (mean of both)" for e in envs) + " |", "|---" * 7 + "|"]
    for m in pmm:
        cells = [pct(mean_or_none([P.get((m, b, f, s)) for f, s in PAIRS])) for b in BB]
        cells += [pct(mean_or_none([P.get((m, b, f, s)) for b in BB for s in range(5)])) for f in SC]
        S.append(f"| {m} | " + " | ".join(cells) + " |")
        rows.append(dict(part="F", item=m, value=mean_or_none([P.get((m, b, f, s)) for b in BB for f, s in PAIRS])))
    gp = lambda m: (lambda b, u: P.get((m, b) + u))
    d = diffs(gp("tcshot"), gp("shot"), BB, PAIRS)
    if len(d):
        S.append(f"\n**P7 (pre-registered): Pantomime TC-SHOT - SHOT: {fmt(d)}, p = {wil(d):.3g} -> {verdict(d, wil(d))}**")
    for m in ("source", "tent", "aad", "nrc", "sar"):
        dd = diffs(gp("tcshot"), gp(m), BB, PAIRS)
        if len(dd):
            S.append(f"- secondary: TC-SHOT - {m}: {fmt(dd)}, p = {wil(dd):.3g}")
    S += ["", f"Missing prediction files: {len(missing)}" + ("" if not missing else " -> " + ", ".join(sorted(missing)[:10]))]
    os.makedirs("results_v9", exist_ok=True)
    open("results_v9/RESULTS_V9.md", "w", encoding="utf-8").write("\n".join(S) + "\n")
    with open("results_v9/tables_v9.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, ["part", "item", "value"]); w.writeheader(); w.writerows(rows)
    print("\n".join(S))


if __name__ == "__main__":
    main()

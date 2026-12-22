"""v12 results -> results_v12/RESULTS_V12.md, per_run_v12.csv, units_v12.json.
Pure numpy / scipy; reuses the v11 / v11b aggregators (unchanged) for loading, smoothing, statistics and ROID paths.
Usage (inside radar_gesture_v4): python -m src.aggregate_v12 --pm ../radar_gesture_pantomime

PRE-REGISTERED (fixed in 00_START_HERE_v12.md before any v12 run). P1-P11 and S11b are NOT changed or replaced.
Sensitivity tests S12 (own data, LOSO, 20 units = (test scene, seed), mean over 2 backbones x 2 references; every
re-tuned method selected on its extended grid, '_ext'; two-sided Wilcoxon; each test keeps the multiplicity correction
of the primary it re-tests; BETTER / WORSE / NO SIGNIFICANT DIFFERENCE by mean sign and (corrected) p < 0.05):
  S12a  TC-SHOT_ext - SHOT_ext                        (re-tests P1; single test, as P1)
  S12b  TC-SHOT_ext - ROID_ext                        (re-tests P11 / S11b; single test; ROID_ext from v11b)
  S12c  TC-SHOT_ext - AaD, - SAR_ext, - NRC           (re-tests P5; Holm over these three, as P5; AaD / NRC grids
                                                       unchanged because their largest learning rate was rarely chosen)
Secondary (uncorrected): each method _ext - its v8/v9 version; TENT_ext; inner validation score per learning rate;
how often each learning rate is chosen; the same comparisons on Pantomime.
"""
import argparse, csv, itertools, json, os
import numpy as np
from .aggregate_v11 import BB, REFS, SC, SEEDS, SCENES, ENVS, own_path, pm_path, collect, units, wil, line, boot
from .aggregate_v11b import opath as roid_opath, ppath as roid_ppath

M = ["shot", "tcshot", "tent", "sar"]
OWN = ["source", "nrc", "aad", "roid_ext"] + [x for m in M for x in (m, m + "_ext")]
PMM = ["source", "nrc", "aad", "roid_ext"] + [x for m in M for x in (m, m + "_ext")]


def verdict(d, p):
    return "BETTER" if p < 0.05 and d.mean() > 0 else "WORSE" if p < 0.05 and d.mean() < 0 else "NO SIGNIFICANT DIFFERENCE"


def holm(ps):
    o = np.argsort(ps); adj = np.empty(len(ps)); run = 0.0
    for i, j in enumerate(o):
        run = max(run, min(1.0, (len(ps) - i) * ps[j])); adj[j] = run
    return adj


def ext_path(sel, base, part, m, b, r, f, s, old_path):
    c = sel[f"{m}|{b}|{r}|{f}"]
    return old_path if c["reuse_old"] else os.path.join(base, f"runs_v12/{part}_main/{m}__{b}__{r}__o{f}__s{s}/adapt_predictions_inductive.npz")


def opath(sel, s11, m, b, r, f, s):
    if m == "roid_ext":
        return roid_opath(s11, m, b, r, f, s)
    if m.endswith("_ext"):
        mm = m[:-4]; return ext_path(sel, "", "r", mm, b, r, f, s, own_path(mm, b, r, f, s))
    if m == "aad":
        return f"runs_v9/d_main/aad__{b}__{r}__o{f}__s{s}/adapt_predictions_inductive.npz"
    return own_path(m, b, r, f, s)


def ppath(sel, s11, pm, m, b, f, s):
    if m == "roid_ext":
        return roid_ppath(s11, pm, m, b, f, s)
    if m.endswith("_ext"):
        mm = m[:-4]; return ext_path(sel, pm, "pm", mm, b, "median", f, s, pm_path(pm, mm, b, f, s))
    return pm_path(pm, m, b, f, s)


def grid_lines(sel, grids, title):
    L = [f"### Selection on the extended grids ({title})", "", "| Method | learning rate | inner score (max over rounds / h, mean over cells) | chosen |", "|---|---|---|---|"]
    for m in M:
        cells = {k: v for k, v in sel.items() if k.startswith(m + "|")}
        lrs = sorted({float(g[g.index("--lr") + 1]) for g in grids[m]})
        for lr in lrs:
            ks = [k for k, g in enumerate(grids[m]) if float(g[g.index("--lr") + 1]) == lr]
            sc = np.mean([max(v["all"][f"c{k}_r{j}"] for k in ks for j in (1, 2, 3)) for v in cells.values()])
            ch = sum(v["rounds"] > 0 and v["config"] in ks for v in cells.values())
            L.append(f"| {m} | {lr:g} | {100 * sc:.2f} | {ch} |")
        L.append(f"| {m} | none | {100 * np.mean([v['all']['none_r0'] for v in cells.values()]):.2f} | {sum(v['rounds'] == 0 for v in cells.values())} |")
        top = max(lrs)
        L.append(f"| {m} | (unchanged from old choice: {sum(v['reuse_old'] for v in cells.values())}/{len(cells)}; largest lr {top:g} chosen in "
                 f"{sum(v['rounds'] > 0 and float(v['args'][v['args'].index('--lr') + 1]) == top for v in cells.values())}) | | |")
    return L + [""]


def table(A, methods, cfgs, cols, colvals):
    L = ["| Method | " + " | ".join(cols) + " | Mean |", "|---" * (len(cols) + 2) + "|"]
    for m in methods:
        L.append(f"| {m} | " + " | ".join(f"{100 * v:.2f}" for v in colvals(m)) + f" | {100 * units(A, m, cfgs, SC).mean():.2f} |")
    return L + [""]


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--pm", required=True); a = ap.parse_args()
    os.makedirs("results_v12", exist_ok=True)
    J0 = json.load(open("results_v12/selection_v12.json")); P0 = json.load(open("results_v12/selection_v12_pm.json"))
    sel, psel = J0["selected"], P0["selected"]
    s11 = json.load(open("results_v11b/selection_roid_ext.json"))["selected"]
    p11 = json.load(open("results_v11b/selection_roid_ext_pm.json"))["selected"]
    L = ["# v12 results: learning-rate sensitivity of TC-SHOT, SHOT, TENT and SAR", "",
         "Unit: inductive window accuracy (%) with causal smoothing k = 5. '_ext' = selected on the extended grid (two larger learning "
         "rates appended), same nested selection rule; plain names = the v8 / v9 (v9b) runs of the paper. roid_ext from v11b.", ""]
    rows, J = [], {}
    cfgs = [(b, r) for b in BB for r in REFS]
    A = collect({(m, b, r, f, s): opath(sel, s11, m, b, r, f, s) for m, b, r, f, s in itertools.product(OWN, BB, REFS, SC, SEEDS)})
    for (m, b, r, f, s), v in A.items():
        rows.append({"set": "own", "method": m, "backbone": b, "ref": r, "scene": f, "seed": s, "acc_k5": v})
    L += ["## Own data, leave-one-scene-out", ""] + grid_lines(sel, J0["grids"], "own data, 16 cells per method")
    L += table(A, OWN, cfgs, [f"{b} {r}" for b, r in cfgs] + SCENES,
               lambda m: [np.mean([A[(m, b, r, f, s)] for f in SC for s in SEEDS]) for b, r in cfgs]
               + [np.mean([A[(m,) + c + (f, s)] for c in cfgs for s in SEEDS]) for f in SC])
    U = {m: units(A, m, cfgs, SC) for m in OWN}
    J["own"] = {m: U[m].tolist() for m in U}
    fam = [("S12a", "TC-SHOT_ext - SHOT_ext", "tcshot_ext", "shot_ext", 0), ("S12b", "TC-SHOT_ext - ROID_ext", "tcshot_ext", "roid_ext", 1),
           ("S12c", "TC-SHOT_ext - AaD", "tcshot_ext", "aad", 2), ("S12c", "TC-SHOT_ext - SAR_ext", "tcshot_ext", "sar_ext", 2),
           ("S12c", "TC-SHOT_ext - NRC", "tcshot_ext", "nrc", 2)]
    D = [U[x] - U[y] for _, _, x, y, _ in fam]; ps = np.array([wil(d) for d in D]); ph = ps.copy()
    grp = np.array([g for *_, g in fam]); ph[grp == 2] = holm(ps[grp == 2])
    L += ["**Pre-registered sensitivity tests S12 (S12a, S12b single tests; S12c Holm over its three tests, as P5):**", ""]
    for (tag, name, _, _, g), d, p, q in zip(fam, D, ps, ph):
        lo, hi = boot(d); pc = f", p_Holm = {q:.3g}" if g == 2 else ""
        L.append(f"- **{tag} {name}: {100 * d.mean():+.2f} pp, 95% bootstrap CI [{100 * lo:+.2f}, {100 * hi:+.2f}], positive in "
                 f"{int((d > 0).sum())}/20, Wilcoxon p = {p:.3g}{pc} -> {verdict(d, q)}**")
    L.append("")
    for m in M:
        L.append("- secondary: " + line(f"{m}_ext - {m}", U[m + "_ext"] - U[m]))
    for name, x, y in (("TC-SHOT_ext - TENT_ext", "tcshot_ext", "tent_ext"), ("TC-SHOT_ext - source", "tcshot_ext", "source"),
                       ("SHOT_ext - source", "shot_ext", "source")):
        L.append("- secondary: " + line(name, U[x] - U[y]))
    # --------------------------------------------------------------------------------------------- Pantomime
    P = collect({(m, b, f, s): ppath(psel, p11, a.pm, m, b, f, s) for m, b, f, s in itertools.product(PMM, BB, SC, SEEDS)})
    for (m, b, f, s), v in P.items():
        rows.append({"set": "pantomime", "method": m, "backbone": b, "ref": "median", "scene": f, "seed": s, "acc_k5": v})
    pc = [(b,) for b in BB]
    L += ["", "## Pantomime, leave-one-environment-out, subject-disjoint (office / open: v9 models; industrial / restaurant: v9b)", ""]
    L += grid_lines(psel, P0["grids"], "Pantomime, 8 cells per method")
    L += table(P, PMM, pc, BB + ENVS, lambda m: [np.mean([P[(m, b, f, s)] for f in SC for s in SEEDS]) for b in BB]
               + [np.mean([P[(m, b, f, s)] for b in BB for s in SEEDS]) for f in SC])
    V = {m: units(P, m, pc, SC) for m in PMM}
    J["pantomime"] = {m: V[m].tolist() for m in V}
    for name, x, y in (("TC-SHOT_ext - SHOT_ext", "tcshot_ext", "shot_ext"), ("TC-SHOT_ext - ROID_ext", "tcshot_ext", "roid_ext"),
                       ("TC-SHOT_ext - SAR_ext", "tcshot_ext", "sar_ext"), ("TC-SHOT_ext - NRC", "tcshot_ext", "nrc"),
                       ("TC-SHOT_ext - AaD", "tcshot_ext", "aad"), ("TC-SHOT_ext - source", "tcshot_ext", "source")) + tuple((f"{m}_ext - {m}", m + "_ext", m) for m in M):
        L.append("- secondary: " + line(name, V[x] - V[y]))
    L.append("")
    open("results_v12/RESULTS_V12.md", "w", encoding="utf-8").write("\n".join(L) + "\n")
    with open("results_v12/per_run_v12.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    json.dump(J, open("results_v12/units_v12.json", "w"), indent=1)
    print("\n".join(L))


if __name__ == "__main__":
    main()

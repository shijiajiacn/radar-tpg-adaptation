"""v11b results -> results_v11b/RESULTS_V11B.md, per_run_v11b.csv, units_v11b.json.
Pure numpy / scipy; reuses the v11 aggregator's loading, smoothing and statistics (src/aggregate_v11.py, unchanged).
Usage (inside radar_gesture_v4): python -m src.aggregate_v11b --pm ../radar_gesture_pantomime

PRE-REGISTERED (fixed in 00_START_HERE_v11b.md before any v11b run). P11 of v11 is NOT changed or replaced.
  S11b (sensitivity of P11, own data, LOSO): TC-SHOT minus ROID selected on the extended grid (roid_ext), 20 units
       (test scene, seed), mean over 2 backbones x 2 references, two-sided Wilcoxon; BETTER / WORSE / NO SIGNIFICANT
       DIFFERENCE with the v11 rule. Reported whatever the outcome; if it is not BETTER the paper states that the
       P11 advantage depends on the learning-rate range.
Secondary (no multiplicity correction): roid_ext - roid (v11), roid_ext - SHOT, roid_ext - source, TC-SHOT - roid_ext
without prior correction, inner validation score per (lr, rounds) averaged over cells, how often each lr is chosen, and
the same on Pantomime.
"""
import argparse, csv, itertools, json, os
import numpy as np
from .aggregate_v11 import (BB, REFS, SC, SEEDS, SCENES, ENVS, own_path, pm_path, roid_file, collect, units, wil, verdict, line)

OWN = ["source", "shot", "nrc", "roid", "roid_ext", "roid_ext_nopc", "tcshot"]
PMM = ["source", "shot", "roid", "roid_ext", "roid_ext_nopc", "tcshot"]
LR = ["2.5e-4", "1e-3", "4e-3", "1e-2"]


def ext_dir(sel, base, tag, b, r, f, s):
    c = sel[f"roid|{b}|{r}|{f}"]
    sub = "main" if c["reuse_v11"] else "main_ext"
    return os.path.join(base, f"runs_v11/{tag}_{sub}/roid__{b}__{r}__o{f}__s{s}")


def opath(sel, m, b, r, f, s):
    if m.startswith("roid_ext"):
        return roid_file(ext_dir(sel, "", "r", b, r, f, s).lstrip("/\\"), m.replace("_ext", ""))
    return own_path(m, b, r, f, s)


def ppath(sel, pm, m, b, f, s):
    if m.startswith("roid_ext"):
        return roid_file(ext_dir(sel, pm, "pm", b, "median", f, s), m.replace("_ext", ""))
    return pm_path(pm, m, b, f, s)


def grid_table(sel, title):
    keys = [f"c{k}_r{j}" for k in range(4) for j in (1, 2, 3)]
    L = [f"Inner validation accuracy (%) per candidate, mean over the {len(sel)} {title} cells (selection criterion):", "",
         "| lr | r1 | r2 | r3 |", "|---|---|---|---|"]
    for k in range(4):
        L.append(f"| {LR[k]} | " + " | ".join(f"{100 * np.mean([v['all'][f'c{k}_r{j}'] for v in sel.values()]):.2f}" for j in (1, 2, 3)) + " |")
    L.append(f"| none | {100 * np.mean([v['all']['none_r0'] for v in sel.values()]):.2f} | | |")
    cnt = {lr: sum(v["rounds"] > 0 and v["args"][1] == lr for v in sel.values()) for lr in LR}
    cnt["none"] = sum(v["rounds"] == 0 for v in sel.values())
    L += ["", "Chosen (extended grid): " + ", ".join(f"{k}: {v}" for k, v in cnt.items())
          + f"; unchanged from v11 in {sum(v['reuse_v11'] for v in sel.values())}/{len(sel)} cells", ""]
    L.append("Cells: " + "; ".join(f"{k.split('|', 1)[1]}: {v['v11_choice']} -> " + (f"lr {v['args'][1]} r{v['rounds']}" if v["rounds"] else "none")
                                 for k, v in sel.items()))
    assert all(k in keys + ["none_r0"] for v in sel.values() for k in v["all"])
    return L + [""]


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--pm", required=True); a = ap.parse_args()
    os.makedirs("results_v11b", exist_ok=True)
    sel = json.load(open("results_v11b/selection_roid_ext.json"))["selected"]
    psel = json.load(open("results_v11b/selection_roid_ext_pm.json"))["selected"]
    L = ["# v11b results: learning-rate sensitivity of the ROID baseline", "",
         "Unit: inductive window accuracy (%) with causal smoothing k = 5. roid = v11 grid {2.5e-4, 1e-3}; roid_ext = extended grid "
         "{2.5e-4, 1e-3, 4e-3, 1e-2}, same nested selection rule.", ""]
    rows, J = [], {}
    cfgs = [(b, r) for b in BB for r in REFS]
    A = collect({(m, b, r, f, s): opath(sel, m, b, r, f, s) for m, b, r, f, s in itertools.product(OWN, BB, REFS, SC, SEEDS)})
    for (m, b, r, f, s), v in A.items():
        rows.append({"set": "own", "method": m, "backbone": b, "ref": r, "scene": f, "seed": s, "acc_k5": v})
    L += ["## Own data, leave-one-scene-out", ""] + grid_table(sel, "own-data")
    L += ["| Method | " + " | ".join(f"{b} {r}" for b, r in cfgs) + " | " + " | ".join(SCENES) + " | Mean |", "|---" * 10 + "|"]
    for m in OWN:
        cc = [100 * np.mean([A[(m, b, r, f, s)] for f in SC for s in SEEDS]) for b, r in cfgs]
        ss = [100 * np.mean([A[(m,) + c + (f, s)] for c in cfgs for s in SEEDS]) for f in SC]
        L.append(f"| {m} | " + " | ".join(f"{v:.2f}" for v in cc + ss) + f" | {100 * units(A, m, cfgs, SC).mean():.2f} |")
    U = {m: units(A, m, cfgs, SC) for m in OWN}
    J["own"] = {m: U[m].tolist() for m in U}
    d = U["tcshot"] - U["roid_ext"]; p = wil(d)
    L += ["", f"**S11b (pre-registered sensitivity of P11): TC-SHOT - ROID (extended grid): {100 * d.mean():+.2f} pp, "
          f"positive in {int((d > 0).sum())}/20, Wilcoxon p = {p:.3g} -> {verdict(d, p)}**", ""]
    for name, x, y in (("TC-SHOT - ROID ext (with CI)", "tcshot", "roid_ext"), ("ROID ext - ROID v11", "roid_ext", "roid"),
                       ("ROID ext - SHOT", "roid_ext", "shot"), ("ROID ext - NRC", "roid_ext", "nrc"), ("ROID ext - source", "roid_ext", "source"),
                       ("TC-SHOT - ROID ext without prior correction", "tcshot", "roid_ext_nopc")):
        L.append("- secondary: " + line(name, U[x] - U[y]))
    P = collect({(m, b, f, s): ppath(psel, a.pm, m, b, f, s) for m, b, f, s in itertools.product(PMM, BB, SC, SEEDS)})
    for (m, b, f, s), v in P.items():
        rows.append({"set": "pantomime", "method": m, "backbone": b, "ref": "median", "scene": f, "seed": s, "acc_k5": v})
    pc = [(b,) for b in BB]
    L += ["", "## Pantomime, leave-one-environment-out (office / open: v9 models; industrial / restaurant: v9b)", ""] + grid_table(psel, "Pantomime")
    L += ["| Method | PN-GRU | PCT-4D | " + " | ".join(ENVS) + " | Mean |", "|---" * 8 + "|"]
    for m in PMM:
        bb = [100 * np.mean([P[(m, b, f, s)] for f in SC for s in SEEDS]) for b in BB]
        ee = [100 * np.mean([P[(m, b, f, s)] for b in BB for s in SEEDS]) for f in SC]
        L.append(f"| {m} | " + " | ".join(f"{v:.2f}" for v in bb + ee) + f" | {100 * units(P, m, pc, SC).mean():.2f} |")
    V = {m: units(P, m, pc, SC) for m in PMM}
    J["pantomime"] = {m: V[m].tolist() for m in V}
    L.append("")
    for name, x, y in (("TC-SHOT - ROID ext", "tcshot", "roid_ext"), ("ROID ext - ROID v11", "roid_ext", "roid"),
                       ("ROID ext - SHOT", "roid_ext", "shot"), ("ROID ext - source", "roid_ext", "source")):
        L.append("- secondary: " + line(name, V[x] - V[y]))
    L.append("")
    open("results_v11b/RESULTS_V11B.md", "w", encoding="utf-8").write("\n".join(L) + "\n")
    with open("results_v11b/per_run_v11b.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    json.dump(J, open("results_v11b/units_v11b.json", "w"), indent=1)
    print("\n".join(L))


if __name__ == "__main__":
    main()

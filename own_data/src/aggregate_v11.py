"""v11 results -> results_v11/RESULTS_V11.md, results_v11/per_run_v11.csv, results_v11/units_v11.json.
Pure numpy / scipy (no torch, no import of other project modules); every number is read from saved prediction files
(np.load with allow_pickle=False). Usage (inside radar_gesture_v4): python -m src.aggregate_v11 --pm ../radar_gesture_pantomime

Metric: inductive window accuracy with causal smoothing k = 5 (mean probability of the current and the 4 previous
windows of the same recording), the unit of the paper.

PRE-REGISTERED PRIMARY COMPARISON (fixed in 00_START_HERE_v11.md before any v11 run):
  P11 (own data, LOSO): TC-SHOT (v8 final runs, runs_v8/a_main_tta) minus ROID (v11, runs_v11/r_main, with prior
      correction), same source models and windows. Unit = (test scene, seed), mean over 2 backbones x 2 references ->
      20 paired values. Two-sided Wilcoxon signed-rank test. BETTER if mean > 0 and p < 0.05; WORSE if mean < 0 and
      p < 0.05; otherwise NO SIGNIFICANT DIFFERENCE.
Everything else is secondary (no multiplicity correction): ROID - source, ROID - SHOT, ROID - SAR, ROID - NRC, TC-SHOT -
ROID without prior correction, per configuration / per scene tables, worst scene, and on Pantomime (4 environments x 5
seeds, mean over 2 backbones; office / open from v9, industrial / restaurant from v9b): TC-SHOT - ROID, ROID - source,
ROID - SHOT.
"""
import argparse, csv, itertools, json, os
import numpy as np
from scipy.stats import wilcoxon

BB, REFS, SC, SEEDS = ["PN-GRU", "PCT-4D"], ["median", "tdasc"], [0, 1, 2, 3], [0, 1, 2, 3, 4]
SCENES, ENVS = ["H1", "H2", "H3", "H4"], ["office", "open", "industrial", "restaurant"]
K = 5
OWN_METHODS = ["source", "shot", "nrc", "sar", "roid", "roid_nopc", "tcshot"]
PM_METHODS = ["source", "shot", "sar", "roid", "roid_nopc", "tcshot"]


def own_path(m, b, r, f, s):
    if m == "source":
        return f"runs_v8/a_main_src/{b}__{r}__o{f}__s{s}/test_predictions.npz"
    if m in ("nrc", "sar"):
        return f"runs_v9/d_main/{m}__{b}__{r}__o{f}__s{s}/adapt_predictions_inductive.npz"
    if m.startswith("roid"):
        return roid_file(f"runs_v11/r_main/roid__{b}__{r}__o{f}__s{s}", m)
    return f"runs_v8/a_main_tta/{m}__{b}__{r}__o{f}__s{s}/adapt_predictions_inductive.npz"


def pm_path(pm, m, b, f, s):
    ver = "v9b" if f in (2, 3) else "v9"
    if m == "source":
        return os.path.join(pm, f"runs_{ver}/f_main_src/{b}__median__o{f}__s{s}/test_predictions.npz")
    if m.startswith("roid"):
        return roid_file(os.path.join(pm, f"runs_v11/pm_main/roid__{b}__median__o{f}__s{s}"), m)
    return os.path.join(pm, f"runs_{ver}/f_main/{m}__{b}__median__o{f}__s{s}/adapt_predictions_inductive.npz")


def roid_file(d, m):
    """With 'no adaptation' selected (rounds 0) the run holds the source predictions only (no prior correction)."""
    nopc = os.path.join(d, "adapt_predictions_inductive_nopc.npz")
    if m == "roid_nopc" and os.path.exists(nopc):
        return nopc
    if m == "roid_nopc":
        r = json.load(open(os.path.join(d, "result.json")))
        assert r.get("no_adaptation_selected"), f"{nopc} missing"
    return os.path.join(d, "adapt_predictions_inductive.npz")


def load(p):
    z = np.load(p, allow_pickle=False)
    return z["prob"].astype(np.float64), z["y"].astype(np.int64), z["rec"].astype(np.int64), z["start"].astype(np.int64)


def smooth_acc(prob, y, rec, start, k=K):
    ok = np.zeros(len(y), bool)
    for r in np.unique(rec):
        i = np.flatnonzero(rec == r); i = i[np.argsort(start[i], kind="stable")]
        c = np.cumsum(prob[i], 0)
        sm = np.empty_like(prob[i])
        for j in range(len(i)):
            lo = max(0, j - k + 1)
            sm[j] = (c[j] - (c[lo - 1] if lo > 0 else 0)) / (j - lo + 1)
        ok[i] = sm.argmax(1) == y[i]
    return float(ok.mean())


def collect(paths):
    """paths: {key: npz}. Checks that runs sharing (config, scene, seed) were evaluated on identical windows."""
    A, ref = {}, {}
    for key, p in paths.items():
        P, y, rec, st = load(p)
        assert np.isfinite(P).all(), p
        u = key[1:]
        if u in ref:
            q = ref[u]
            assert np.array_equal(q[0], y) and np.array_equal(q[1], rec) and np.array_equal(q[2], st), f"windows differ: {p}"
        else:
            ref[u] = (y, rec, st)
        A[key] = smooth_acc(P, y, rec, st)
    return A


def units(A, m, cfgs, scenes):
    return np.array([np.mean([A[(m,) + c + (f, s)] for c in cfgs]) for f in scenes for s in SEEDS])


def wil(d):
    return float(wilcoxon(d).pvalue) if np.any(d != 0) else float("nan")


def boot(d, n=10000, seed=0):
    rng = np.random.RandomState(seed); m = d[rng.randint(0, len(d), (n, len(d)))].mean(1)
    return float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def verdict(d, p):
    if p < 0.05 and d.mean() > 0:
        return "BETTER"
    if p < 0.05 and d.mean() < 0:
        return "WORSE"
    return "NO SIGNIFICANT DIFFERENCE"


def line(name, d):
    lo, hi = boot(d)
    return f"{name}: {100 * d.mean():+.2f} pp, 95% bootstrap CI [{100 * lo:+.2f}, {100 * hi:+.2f}], positive in {int((d > 0).sum())}/{len(d)}, Wilcoxon p = {wil(d):.3g}"


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--pm", required=True); a = ap.parse_args()
    os.makedirs("results_v11", exist_ok=True)
    L = ["# v11 results: ROID (WACV 2024) as an additional baseline", "",
         "Unit: inductive window accuracy (%) with causal smoothing k = 5; paired unit = (test scene or environment, seed).", ""]
    rows, J = [], {}
    # ------------------------------------------------------------------------------------------- own data
    cfgs = [(b, r) for b in BB for r in REFS]
    A = collect({(m, b, r, f, s): own_path(m, b, r, f, s) for m, b, r, f, s in itertools.product(OWN_METHODS, BB, REFS, SC, SEEDS)})
    for (m, b, r, f, s), v in A.items():
        rows.append({"set": "own", "method": m, "backbone": b, "ref": r, "scene": f, "seed": s, "acc_k5": v})
    sel = json.load(open("results_v11/selection_roid.json"))["selected"]
    L += ["## Own data, leave-one-scene-out (80 v8 final source models)", "",
          "| Method | " + " | ".join(f"{b} {r}" for b, r in cfgs) + " | Mean | Worst scene |", "|---" * 7 + "|"]
    for m in OWN_METHODS:
        cells = [100 * np.mean([A[(m, b, r, f, s)] for f in SC for s in SEEDS]) for b, r in cfgs]
        worst = min(100 * np.mean([A[(m,) + c + (f, s)] for c in cfgs for s in SEEDS]) for f in SC)
        L.append(f"| {m} | " + " | ".join(f"{c:.2f}" for c in cells) + f" | {100 * units(A, m, cfgs, SC).mean():.2f} | {worst:.2f} |")
    L += ["", "Per test scene (mean over 4 configurations x 5 seeds):", "", "| Method | " + " | ".join(SCENES) + " |", "|---" * 5 + "|"]
    for m in OWN_METHODS:
        L.append(f"| {m} | " + " | ".join(f"{100 * np.mean([A[(m,) + c + (f, s)] for c in cfgs for s in SEEDS]):.2f}" for f in SC) + " |")
    n0 = sum(v["rounds"] == 0 for v in sel.values())
    L += ["", f"ROID selection (16 cells): 'no adaptation' in {n0}; chosen: "
          + ", ".join(f"{k.split('|', 1)[1]}: lr {v['args'][1]} r{v['rounds']}" if v["rounds"] else f"{k.split('|', 1)[1]}: none" for k, v in sel.items()), ""]
    U = {m: units(A, m, cfgs, SC) for m in OWN_METHODS}
    d = U["tcshot"] - U["roid"]; p = wil(d)
    J["own"] = {m: U[m].tolist() for m in U}
    L.append(f"**P11 (pre-registered): TC-SHOT - ROID: {100 * d.mean():+.2f} pp, positive in {int((d > 0).sum())}/20, Wilcoxon p = {p:.3g} -> {verdict(d, p)}**")
    L.append("")
    for name, x, yv in (("ROID - source", "roid", "source"), ("ROID - SHOT", "roid", "shot"), ("ROID - SAR", "roid", "sar"),
                        ("ROID - NRC", "roid", "nrc"), ("ROID - ROID without prior correction", "roid", "roid_nopc"),
                        ("TC-SHOT - ROID without prior correction", "tcshot", "roid_nopc"), ("TC-SHOT - ROID (repeated with CI)", "tcshot", "roid")):
        L.append("- secondary: " + line(name, U[x] - U[yv]))
    # ------------------------------------------------------------------------------------------- Pantomime
    P = collect({(m, b, f, s): pm_path(a.pm, m, b, f, s) for m, b, f, s in itertools.product(PM_METHODS, BB, SC, SEEDS)})
    for (m, b, f, s), v in P.items():
        rows.append({"set": "pantomime", "method": m, "backbone": b, "ref": "median", "scene": f, "seed": s, "acc_k5": v})
    psel = json.load(open("results_v11/selection_roid_pm.json"))["selected"]
    pc = [(b,) for b in BB]
    L += ["", "## Pantomime, leave-one-environment-out, subject-disjoint (office / open: v9 models; industrial / restaurant: v9b)", "",
          "| Method | PN-GRU | PCT-4D | " + " | ".join(ENVS) + " | Mean |", "|---" * 8 + "|"]
    for m in PM_METHODS:
        bb = [100 * np.mean([P[(m, b, f, s)] for f in SC for s in SEEDS]) for b in BB]
        ee = [100 * np.mean([P[(m, b, f, s)] for b in BB for s in SEEDS]) for f in SC]
        L.append(f"| {m} | " + " | ".join(f"{v:.2f}" for v in bb + ee) + f" | {100 * units(P, m, pc, SC).mean():.2f} |")
    n0 = sum(v["rounds"] == 0 for v in psel.values())
    L += ["", f"ROID selection on Pantomime (8 cells): 'no adaptation' in {n0}", ""]
    V = {m: units(P, m, pc, SC) for m in PM_METHODS}
    J["pantomime"] = {m: V[m].tolist() for m in V}
    for name, x, yv in (("TC-SHOT - ROID", "tcshot", "roid"), ("ROID - source", "roid", "source"), ("ROID - SHOT", "roid", "shot"),
                        ("ROID - SAR", "roid", "sar"), ("ROID - ROID without prior correction", "roid", "roid_nopc")):
        L.append("- secondary: " + line(name, V[x] - V[yv]))
    L.append("")
    open("results_v11/RESULTS_V11.md", "w", encoding="utf-8").write("\n".join(L) + "\n")
    with open("results_v11/per_run_v11.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    json.dump(J, open("results_v11/units_v11.json", "w"), indent=1)
    print("\n".join(L))


if __name__ == "__main__":
    main()

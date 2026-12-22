"""v6 orchestrator: TC-SHOT (temporally consistent SHOT) and its two ablations, on the same finished source models
and with the same nested protocol as v5. Copy the v6 overlay into BOTH packages that already contain v5
(radar_gesture_v4 = own data, radar_gesture_mmfi_b = MM-Fi) and run inside each (see 00_START_HERE_v6.md).
Reads runs/ and runs_v5/ (never modifies them); new runs -> runs_v6/, results -> results_v6/. Resumable.

Stages
  check    required source checkpoints, v5 SHOT / TENT final runs and v4 / B' ACTS runs exist (no GPU)
  smoke    tiny end-to-end check incl. unit checks and SHOT equivalence (runs_v6/smoke, deleted afterwards)
  select   nested selection on the 3 inner validation sessions (unlabelled), same rule as v5 / ACTS
  main     final runs on the 80 final source models (median and T-DASC), transductive + inductive
  analysis results_v6/RESULTS_V6.md (+ csv), incl. the pre-registered primary comparison TC-SHOT vs SHOT
"""
import argparse, itertools, json, os, shutil, subprocess, sys

import run_v5 as R5
from run_v5 import BACKBONES, SESSIONS, SEEDS, TTA_REFS, PY, load, inner_src, main_src, run_jobs, dataset

LRS = (1e-4, 3e-4)
# method -> grid of extra args (all: rounds 1..3 evaluated; 'no adaptation' is also a candidate)
METHODS = {
    "tcshot": [["--method", "tcshot", "--h", str(h), "--filter", "1", "--lr", str(lr)] for h in (1, 2) for lr in LRS],
    "tcshot_nofilter": [["--method", "tcshot_nofilter", "--h", str(h), "--filter", "0", "--lr", str(lr)] for h in (1, 2) for lr in LRS],
    "tcshot_nosmooth": [["--method", "tcshot_nosmooth", "--h", "0", "--filter", "1", "--lr", str(lr)] for lr in LRS],
}
ROUNDS = 3
MODULE = "src.tcshot"


def sel_dir(m, k, b, r, f, g):
    return f"runs_v6/select/{m}__c{k}__{b}__{r}__o{f}__v{g}"


def stage_check(n):
    R5.stage_check(n)                              # source checkpoints + ACTS runs (prints CHECK PASSED for those)
    load("results_v5/selection_tta.json")
    miss = [f"runs_v5/main_tta/{m}__{b}__{r}__o{f}__s{s}/adapt_predictions_inductive.npz"
            for m in ("shot", "tent") for b, r, f, s in itertools.product(BACKBONES, TTA_REFS, SESSIONS, SEEDS)]
    miss = [p for p in miss if not os.path.exists(p)]
    for p in miss[:20]:
        print("  MISSING", p)
    if miss or not os.path.exists("src/tta.py"):
        raise SystemExit("CHECK FAILED: v5 results (runs_v5/main_tta shot/tent) or src/tta.py missing")
    print("CHECK V6 PASSED")


def stage_smoke(n):
    own = dataset() == "own"
    root = "runs_v6/smoke"
    shutil.rmtree(root, ignore_errors=True)
    subprocess.run([PY, "tools/unit_check_v6.py"], check=True)
    base = ["--epochs", "1", "--limit", "12", "--workers", "0", "--v0", "0.15", "--lr", "1e-3", "--horizon", "400" if own else "160"]
    jobs = [(f"{root}/src_{b}_{r}", "src.train_v5", ["--backbone", b, "--ref", r, "--aug", "base", "--outer", "3"] + base)
            for b in BACKBONES for r in TTA_REFS]
    jobs.append((f"{root}/src_inner", "src.train_v5", ["--backbone", "PCT-4D", "--ref", "tdasc", "--aug", "base", "--protocol", "inner",
                                                       "--outer", "0", "--val-group", "3"] + base))
    run_jobs(jobs, n)
    aj = []
    for b, r in itertools.product(BACKBONES, TTA_REFS):
        for m, grid in METHODS.items():
            aj.append((f"{root}/{m}_{b}_{r}", MODULE, ["--src", f"{root}/src_{b}_{r}", "--rounds", "2", "--inductive", "1", "--workers", "0"] + grid[-1]))
    aj.append((f"{root}/inner_tcshot", MODULE, ["--src", f"{root}/src_inner", "--rounds", "1", "--workers", "0"] + METHODS["tcshot"][0]))
    # equivalence: h 0 + no filter must give SHOT's round-1 pseudo-labels (same model, same windows)
    aj.append((f"{root}/equiv_tc", MODULE, ["--src", f"{root}/src_PCT-4D_median", "--rounds", "1", "--workers", "0",
                                            "--method", "tcshot_nofilter", "--h", "0", "--filter", "0"]))
    aj.append((f"{root}/equiv_shot", "src.tta", ["--src", f"{root}/src_PCT-4D_median", "--rounds", "1", "--workers", "0", "--method", "shot"]))
    run_jobs(aj, n)
    for b, r in itertools.product(BACKBONES, TTA_REFS):
        for m in METHODS:
            x = json.load(open(f"{root}/{m}_{b}_{r}/result.json"))
            if len(x["inductive"]) != 2 or len(x["transductive"]) != 2:
                raise SystemExit(f"SMOKE TEST FAILED: {m} {b} {r} rounds")
    a = json.load(open(f"{root}/equiv_tc/result.json"))["transductive"][0]["pseudo_label_precision_all_for_reporting_only"]
    s = json.load(open(f"{root}/equiv_shot/result.json"))["transductive"][0]["pseudo_label_precision_for_reporting_only"]
    print(f"equivalence: TC-SHOT(h0, no filter) pseudo precision {a:.4f} vs SHOT {s:.4f}")
    if abs(a - s) > 0.01:
        raise SystemExit("SMOKE TEST FAILED: TC-SHOT with h=0 and no filter does not reproduce SHOT's pseudo-labels")
    shutil.rmtree(root, ignore_errors=True)
    print("SMOKE TEST V6 PASSED")


def stage_select(n):
    sel = load("results/selection_src.json")["selected"]
    jobs = [(sel_dir(m, k, b, r, f, g), MODULE, ["--src", inner_src(sel, b, r, f, g), "--rounds", str(ROUNDS)] + extra)
            for m, grid in METHODS.items() for b, r, f in itertools.product(BACKBONES, TTA_REFS, SESSIONS)
            for k, extra in enumerate(grid) for g in SESSIONS if g != f]
    run_jobs(jobs, n)
    out = {}
    for m, grid in METHODS.items():
        for b, r, f in itertools.product(BACKBONES, TTA_REFS, SESSIONS):
            sc, src = {}, None
            for k in range(len(grid)):
                rr = [json.load(open(sel_dir(m, k, b, r, f, g) + "/result.json")) for g in SESSIONS if g != f]
                src = sum(x["source_window"]["accuracy"] for x in rr) / 3
                for j in range(ROUNDS):
                    sc[f"c{k}_r{j + 1}"] = sum(x["transductive"][j]["window"]["accuracy"] for x in rr) / 3
            sc["none_r0"] = src
            best = max(sc, key=sc.get)                     # ties: first in insertion order (as v5)
            k, rounds = (0, 0) if best == "none_r0" else (int(best.split("_")[0][1:]), int(best.split("_")[1][1:]))
            out[f"{m}|{b}|{r}|{f}"] = {"config": k, "args": grid[k], "rounds": rounds, "inner_adapted": sc[best], "inner_source": src, "all": sc}
    os.makedirs("results_v6", exist_ok=True)
    json.dump({"selected": out, "rule": "mean transductive accuracy on the 3 inner validation sessions treated as unlabelled targets; "
               "'none' (rounds 0) is a candidate (as v5 / ACTS)"}, open("results_v6/selection.json", "w"), indent=1)
    print(json.dumps({k: (v["config"], v["rounds"], round(v["inner_source"], 4), round(v["inner_adapted"], 4)) for k, v in out.items()}, indent=1))


def stage_main(n):
    import numpy as np
    sel = load("results_v6/selection.json")["selected"]
    jobs, zero = [], []
    for m in METHODS:
        for b, r, f, s in itertools.product(BACKBONES, TTA_REFS, SESSIONS, SEEDS):
            c = sel[f"{m}|{b}|{r}|{f}"]
            j = (f"runs_v6/main/{m}__{b}__{r}__o{f}__s{s}", MODULE,
                 ["--src", main_src(b, r, f, s), "--rounds", str(c["rounds"]), "--inductive", "1"] + c["args"])
            (zero if c["rounds"] == 0 else jobs).append(j)
    run_jobs(jobs, n)
    for out, _, argv in zero:                            # 'no adaptation' selected: record the source predictions
        if os.path.exists(out + "/result.json"):
            continue
        os.makedirs(out, exist_ok=True)
        src = argv[1]
        r = json.load(open(src + "/result.json"))
        d = np.load(src + "/test_predictions.npz")
        for fn in ("adapt_predictions_inductive.npz", "adapt_predictions.npz"):
            np.savez_compressed(f"{out}/{fn}", prob=d["prob"], y=d["y"], rec=d["rec"], start=d["start"])
        z = {"round": 0, "window": r["test_window"], "recording": r["test_recording"]}
        json.dump({"src": src, "method": os.path.basename(out).split("__")[0], "backbone": r["backbone"], "ref": r["ref"],
                   "outer": r["outer"], "seed": r["seed"], "rounds": 0, "no_adaptation_selected": True,
                   "source_window": r["test_window"], "transductive": [z], "inductive": [z]}, open(out + "/result.json", "w"), indent=1)
        print("[no adaptation selected]", out)


def stage_analysis(n):
    subprocess.run([PY, "-m", "src.aggregate_v6"], check=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", required=True, choices=["check", "smoke", "select", "main", "analysis"])
    ap.add_argument("--jobs", type=int, default=3)
    a = ap.parse_args()
    os.chdir(os.path.dirname(os.path.abspath(__file__)))
    globals()[f"stage_{a.stage}"](a.jobs)


if __name__ == "__main__":
    main()

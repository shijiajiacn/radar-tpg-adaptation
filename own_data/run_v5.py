"""v5 orchestrator: baselines and robustness for the T-ITS revision. Copy the v5 overlay into BOTH finished packages
(radar_gesture_v4 = own data, radar_gesture_mmfi_b = MM-Fi) and run this script inside each (see 00_START_HERE_v5.md).
It reuses the finished source models (runs/select_src, runs/main_src: best.pt + run.json) and ACTS runs
(runs/main_acts); new runs go to runs_v5/, new results to results_v5/. Every stage is resumable.

Stages
  check       verify that every checkpoint / selection file the v5 stages need exists (no GPU)
  smoke       tiny end-to-end check of every new code path (runs_v5/smoke, deleted afterwards)
  select_tta  nested selection of the TTA baselines on the inner validation session (unlabelled), same rule as ACTS
  main_tta    baselines on every final source model (median and T-DASC), transductive + inductive
  select_pca  [own data] nested selection (aug) for the PCA-canonicalisation front end
  main_pca    [own data] final PCA models + final median models with strong tilt augmentation (tilt20)
  robust      [own data] mounting-shift grid and ego-motion simulation on the final source models
  latency     [own data] parameters, FLOPs, latency, front-end time, ACTS time
  analysis    tables + results_v5/RESULTS_V5.md
"""
import argparse, itertools, json, os, shutil, subprocess, sys, time

PY = sys.executable
BACKBONES, SESSIONS, SEEDS = ["PN-GRU", "PCT-4D"], [0, 1, 2, 3], [0, 1, 2, 3, 4]
TTA_REFS = ["median", "tdasc"]
# method -> (module, grid of extra args, number of evaluated rounds). PL = ACTS without temporal consistency, class
# balance and anchor gate; ACTS-noreplay = ACTS without source replay (source-free). Grids mirror ACTS where shared.
METHODS = {
    "tent": ("src.tta", [["--method", "tent", "--lr", str(lr)] for lr in (1e-4, 1e-3)], 3),
    "shot": ("src.tta", [["--method", "shot", "--lr", str(lr)] for lr in (1e-4, 3e-4)], 3),
    "adabn": ("src.tta", [["--method", "adabn"]], 1),
    "pl": ("src.adapt_v5", [["--tau", str(t), "--lr", str(lr), "--epochs", "4", "--no-temporal", "--no-balance", "--no-anchor-gate"]
                            for t in (0.6, 0.7, 0.8) for lr in (1e-4, 3e-4)], 3),
    "acts_noreplay": ("src.adapt_v5", [["--tau", str(t), "--lr", str(lr), "--epochs", "4", "--no-replay"]
                                        for t in (0.6, 0.7, 0.8) for lr in (1e-4, 3e-4)], 3),
}
ROUNDS_ARG = {"src.tta": "--rounds", "src.adapt_v5": "--rounds"}


def dataset():
    return "mmfi" if os.path.exists("src/aggregate_mmfi.py") else "own"


def applicable(m, b):
    return not (m == "adabn" and b != "PCT-4D")      # AdaBN needs BatchNorm; PN-GRU uses LayerNorm only


def load(p):
    if not os.path.exists(p):
        raise SystemExit(f"missing {p}: run the previous stage first")
    return json.load(open(p))


def cname(c):
    return f"{c['aug']}_v{c['v0']}"


def inner_src(sel, b, r, f, g, root="runs/select_src"):
    return f"{root}/{b}__{r}__{cname(sel[f'{b}|{r}|{f}'])}__o{f}__v{g}"


def main_src(b, r, f, s):
    return f"runs/main_src/{b}__{r}__o{f}__s{s}"


def run_jobs(jobs, n):
    pend = [j for j in jobs if not os.path.exists(os.path.join(j[0], "result.json"))]
    print(f"{len(jobs)} jobs, {len(jobs) - len(pend)} done, {len(pend)} to run (parallel {n})", flush=True)
    running, failed, t0 = [], [], time.time()
    while pend or running:
        while pend and len(running) < n:
            out, module, argv = pend.pop(0); os.makedirs(out, exist_ok=True)
            log = open(os.path.join(out, "run.log"), "w", encoding="utf-8")
            running.append((out, subprocess.Popen([PY, "-m", module, "--out", out] + argv, stdout=log, stderr=subprocess.STDOUT), log))
        time.sleep(2)
        for it in list(running):
            out, p, log = it
            if p.poll() is not None:
                log.close(); running.remove(it)
                ok = p.returncode == 0 and os.path.exists(os.path.join(out, "result.json"))
                if not ok:
                    failed.append(out)
                print(f"[{'ok' if ok else 'FAILED'}] {out} ({(time.time() - t0) / 60:.1f} min)", flush=True)
    if failed:
        raise RuntimeError("failed runs:\n" + "\n".join(failed))


def tta_dir(kind, m, k, b, r, f, x):
    return f"runs_v5/{kind}/{m}__c{k}__{b}__{r}__o{f}__{x}"


# ----------------------------------------------------------------------------------------------------------- stages
def stage_check(n):
    sel = load("results/selection_src.json")["selected"]
    load("results/selection_acts.json")
    miss = []
    for b, r, f in itertools.product(BACKBONES, TTA_REFS, SESSIONS):
        for g in SESSIONS:
            if g != f and not os.path.exists(inner_src(sel, b, r, f, g) + "/best.pt"):
                miss.append(inner_src(sel, b, r, f, g))
        for s in SEEDS:
            for need in (main_src(b, r, f, s) + "/best.pt", f"runs/main_acts/{b}__{r}__o{f}__s{s}/adapt_predictions_inductive.npz"):
                if not os.path.exists(need):
                    miss.append(need)
    if dataset() == "own":
        for b, f, s in itertools.product(BACKBONES, SESSIONS, SEEDS):
            if not os.path.exists(main_src(b, "anchor", f, s) + "/best.pt"):
                miss.append(main_src(b, "anchor", f, s))
    print(f"dataset: {dataset()}; missing: {len(miss)}")
    for m in miss[:50]:
        print("  MISSING", m)
    if miss:
        raise SystemExit("CHECK FAILED: required checkpoints are missing (see 00_START_HERE_v5.md, section 7)")
    print("CHECK PASSED")


def stage_smoke(n):
    own = dataset() == "own"
    root = "runs_v5/smoke"
    shutil.rmtree(root, ignore_errors=True)
    base = ["--epochs", "1", "--limit", "12", "--workers", "0", "--v0", "0.15", "--lr", "1e-3"]
    hor = ["--horizon", "400" if own else "160"]
    jobs = []
    for b in BACKBONES:
        for r, aug in (("median", "tilt20"), ("tdasc", "base")) + ((("pca", "tilt"), ("anchor", "base")) if own else ()):
            jobs.append((f"{root}/src_{b}_{r}", "src.train_v5", ["--backbone", b, "--ref", r, "--aug", aug, "--outer", "3"] + base + hor))
    jobs.append((f"{root}/src_inner", "src.train_v5", ["--backbone", "PCT-4D", "--ref", "tdasc", "--aug", "base", "--protocol", "inner",
                                                       "--outer", "0", "--val-group", "3"] + base + hor))
    run_jobs(jobs, n)
    aj = []
    for b in BACKBONES:
        for m, (module, grid, _) in METHODS.items():
            if not applicable(m, b):
                continue
            argv = [a if a not in ("0.6", "0.7", "0.8") else "0.0" for a in grid[0]]
            # ACTS-noreplay keeps the anchor gate; on MM-Fi T-DASC has almost no converged anchors, so test it on median
            ref = "median" if m == "acts_noreplay" else "tdasc"
            aj.append((f"{root}/{m}_{b}", module, ["--src", f"{root}/src_{b}_{ref}", "--rounds", "2", "--inductive", "1", "--workers", "0"] + argv))
    aj.append((f"{root}/shot_inner", "src.tta", ["--src", f"{root}/src_inner", "--method", "shot", "--rounds", "1", "--workers", "0"]))
    aj.append((f"{root}/adabn_inner", "src.tta", ["--src", f"{root}/src_inner", "--method", "adabn", "--workers", "0"]))
    if own:
        for b in BACKBONES:
            for r in ("median", "tdasc", "pca", "anchor"):
                for mode in ("mount", "ego"):
                    aj.append((f"{root}/robust_{mode}_{b}_{r}", "src.robust_eval", ["--src", f"{root}/src_{b}_{r}", "--mode", mode, "--workers", "0"]))
    run_jobs(aj, n)
    for m in ("acts_noreplay", "pl"):
        r = json.load(open(f"{root}/{m}_PN-GRU/result.json"))
        if all(s.get("skipped_finetune") for s in r["transductive"]):
            raise SystemExit(f"SMOKE TEST FAILED: {m} never fine-tuned")
    for m in ("tent", "shot"):
        r = json.load(open(f"{root}/{m}_PCT-4D/result.json"))
        if len(r["inductive"]) != 2:
            raise SystemExit(f"SMOKE TEST FAILED: {m} rounds")
    if own:
        r = json.load(open(f"{root}/robust_ego_PN-GRU_tdasc/result.json"))
        if abs(r["acc"]["none|0.0|0.0"] - r["acc"]["comp|1.0|0.0"]) > 0.02:
            raise SystemExit("SMOKE TEST FAILED: exact ego compensation should reproduce the unperturbed accuracy")
        subprocess.run([PY, "-m", "src.latency", "--n", "20", "--out", f"{root}/latency.json"], check=True)
    subprocess.run([PY, "tools/unit_check_v5.py"], check=True)
    shutil.rmtree(root, ignore_errors=True)
    print("SMOKE TEST PASSED")


def stage_select_tta(n):
    sel = load("results/selection_src.json")["selected"]
    jobs = []
    for m, (module, grid, R) in METHODS.items():
        for b, r, f in itertools.product(BACKBONES, TTA_REFS, SESSIONS):
            if not applicable(m, b):
                continue
            for k, extra in enumerate(grid):
                for g in SESSIONS:
                    if g != f:
                        jobs.append((tta_dir("select_tta", m, k, b, r, f, f"v{g}"), module,
                                     ["--src", inner_src(sel, b, r, f, g), ROUNDS_ARG[module], str(R)] + extra))
    run_jobs(jobs, n)
    out = {}
    for m, (module, grid, R) in METHODS.items():
        for b, r, f in itertools.product(BACKBONES, TTA_REFS, SESSIONS):
            if not applicable(m, b):
                continue
            sc, src = {}, None
            for k in range(len(grid)):
                rr = [json.load(open(tta_dir("select_tta", m, k, b, r, f, f"v{g}") + "/result.json")) for g in SESSIONS if g != f]
                src = sum(x["source_window"]["accuracy"] for x in rr) / 3
                for j in range(R):
                    sc[f"c{k}_r{j + 1}"] = sum(x["transductive"][j]["window"]["accuracy"] for x in rr) / 3
            sc["none_r0"] = src
            best = max(sc, key=sc.get)
            k, rounds = (0, 0) if best == "none_r0" else (int(best.split("_")[0][1:]), int(best.split("_")[1][1:]))
            out[f"{m}|{b}|{r}|{f}"] = {"config": k, "args": grid[k], "rounds": rounds, "inner_adapted": sc[best], "inner_source": src, "all": sc}
    os.makedirs("results_v5", exist_ok=True)
    json.dump({"selected": out, "rule": "mean transductive accuracy on the 3 inner validation sessions treated as unlabelled targets; "
               "'none' (rounds 0) is a candidate, exactly as for ACTS"}, open("results_v5/selection_tta.json", "w"), indent=1)
    print(json.dumps({k: (v["config"], v["rounds"], round(v["inner_source"], 4), round(v["inner_adapted"], 4)) for k, v in out.items()}, indent=1))


def stage_main_tta(n):
    sel = load("results_v5/selection_tta.json")["selected"]
    jobs = []
    for m, (module, grid, R) in METHODS.items():
        for b, r, f, s in itertools.product(BACKBONES, TTA_REFS, SESSIONS, SEEDS):
            if not applicable(m, b):
                continue
            c = sel[f"{m}|{b}|{r}|{f}"]
            jobs.append((f"runs_v5/main_tta/{m}__{b}__{r}__o{f}__s{s}", module,
                         ["--src", main_src(b, r, f, s), ROUNDS_ARG[module], str(max(c["rounds"], 0)), "--inductive", "1"] + c["args"]))
    # rounds = 0 means "no adaptation was chosen": both modules then report the source model unchanged
    jobs0 = [j for j in jobs if j[2][3] != "0"]
    zero = [j for j in jobs if j[2][3] == "0"]
    run_jobs(jobs0, n)
    for out, module, argv in zero:                       # write a no-adaptation record from the source predictions
        if os.path.exists(out + "/result.json"):
            continue
        os.makedirs(out, exist_ok=True)
        src = argv[1]
        r = json.load(open(src + "/result.json"))
        import numpy as np
        d = np.load(src + "/test_predictions.npz")
        np.savez_compressed(out + "/adapt_predictions_inductive.npz", prob=d["prob"], y=d["y"], rec=d["rec"], start=d["start"])
        np.savez_compressed(out + "/adapt_predictions.npz", prob=d["prob"], y=d["y"], rec=d["rec"], start=d["start"])
        z = {"round": 0, "window": r["test_window"], "recording": r["test_recording"]}
        json.dump({"src": src, "method": out.split("/")[-1].split("__")[0], "backbone": r["backbone"], "ref": r["ref"],
                   "outer": r["outer"], "seed": r["seed"], "rounds": 0, "no_adaptation_selected": True,
                   "source_window": r["test_window"], "transductive": [z], "inductive": [z]}, open(out + "/result.json", "w"), indent=1)
        print("[no adaptation selected]", out)


def stage_select_pca(n):
    assert dataset() == "own", "own data only"
    jobs = [(f"runs_v5/select_src/{b}__pca__{aug}_v0.15__o{f}__v{g}", "src.train_v5",
             ["--backbone", b, "--ref", "pca", "--aug", aug, "--v0", "0.15", "--horizon", "400", "--lr", "1e-3", "--protocol", "inner",
              "--outer", str(f), "--val-group", str(g), "--epochs", "20", "--n-per-rec", "8"])
            for b in BACKBONES for aug in ("base", "tilt") for f in SESSIONS for g in SESSIONS if g != f]
    run_jobs(jobs, n)
    sel = {}
    for b, f in itertools.product(BACKBONES, SESSIONS):
        sc = {aug: sum(json.load(open(f"runs_v5/select_src/{b}__pca__{aug}_v0.15__o{f}__v{g}/result.json"))["best_val_acc"]
                       for g in SESSIONS if g != f) / 3 for aug in ("base", "tilt")}
        best = max(sc, key=sc.get)
        sel[f"{b}|pca|{f}"] = {"aug": best, "v0": 0.15, "inner_val": sc[best], "all": sc}
    os.makedirs("results_v5", exist_ok=True)
    json.dump({"selected": sel, "rule": "as v4 select_src"}, open("results_v5/selection_pca.json", "w"), indent=1)
    print(json.dumps(sel, indent=1))


def stage_main_pca(n):
    assert dataset() == "own", "own data only"
    sel = load("results_v5/selection_pca.json")["selected"]
    common = ["--v0", "0.15", "--horizon", "400", "--lr", "1e-3", "--epochs", "60", "--tilt-eval", "1"]
    jobs = [(f"runs_v5/main_src/{b}__pca__o{f}__s{s}", "src.train_v5",
             ["--backbone", b, "--ref", "pca", "--aug", sel[f"{b}|pca|{f}"]["aug"], "--outer", str(f), "--seed", str(s)] + common)
            for b, f, s in itertools.product(BACKBONES, SESSIONS, SEEDS)]
    jobs += [(f"runs_v5/main_src/{b}__median-tilt20__o{f}__s{s}", "src.train_v5",
              ["--backbone", b, "--ref", "median", "--aug", "tilt20", "--outer", str(f), "--seed", str(s)] + common)
             for b, f, s in itertools.product(BACKBONES, SESSIONS, SEEDS)]
    run_jobs(jobs, n)


def stage_robust(n):
    assert dataset() == "own", "own data only"
    jobs = []
    for b, f, s in itertools.product(BACKBONES, SESSIONS, SEEDS):
        srcs = {r: main_src(b, r, f, s) for r in ("median", "anchor", "tdasc")}
        srcs["pca"] = f"runs_v5/main_src/{b}__pca__o{f}__s{s}"
        srcs["median-tilt20"] = f"runs_v5/main_src/{b}__median-tilt20__o{f}__s{s}"
        for name, d in srcs.items():
            jobs.append((f"runs_v5/robust/mount__{b}__{name}__o{f}__s{s}", "src.robust_eval", ["--src", d, "--mode", "mount"]))
            if name in ("median", "anchor", "tdasc"):
                jobs.append((f"runs_v5/robust/ego__{b}__{name}__o{f}__s{s}", "src.robust_eval", ["--src", d, "--mode", "ego"]))
    run_jobs(jobs, n)


def stage_latency(n):
    assert dataset() == "own", "own data only"
    subprocess.run([PY, "-m", "src.latency"], check=True)


def stage_analysis(n):
    subprocess.run([PY, "-m", "src.aggregate_v5"], check=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", required=True, choices=["check", "smoke", "select_tta", "main_tta", "select_pca", "main_pca", "robust",
                                                         "latency", "analysis"])
    ap.add_argument("--jobs", type=int, default=3)
    a = ap.parse_args()
    os.chdir(os.path.dirname(os.path.abspath(__file__)))
    globals()[f"stage_{a.stage}"](a.jobs)


if __name__ == "__main__":
    main()

"""v9 orchestrator. Install into the own-data package radar_gesture_v4 (which holds v5-v8 and the finished runs_v8/)
and run there (see 00_START_HERE_v9.md). Own-data runs -> runs_v9/, results -> results_v9/. Pantomime runs live in
../radar_gesture_pantomime/runs_v9/ (created by the pm_setup stage). Every stage is resumable.

Part D  newer source-free adaptation baselines (AaD, NRC, SAR) on the v8 source models: nested selection exactly as
        v8 part A, final runs on runs_v8/a_main_src; compared with v8's TC-SHOT on identical windows.
Part E  single-scene transfer matrix: PN-GRU (median, T-DASC) trained on ONE scene, tested on each other scene
        (12 ordered pairs x 3 seeds), then SHOT / TC-SHOT with the fixed configurations of v8 part B.
Part F  Pantomime (public, 21 gestures, no Doppler -> median front end only): leave-one-environment-out over office,
        open, industrial, restaurant; nested source selection, final models, nested selection of SHOT, TC-SHOT,
        TENT, AdaBN, AaD, NRC, SAR, final runs (as v8 part A).
Part G  calibration with a gesture routine (every gesture for T/8 min, labels never given) instead of a random
        stream prefix (v8 part C); v8 final T-DASC source models.

Stages: check, unit, smoke, d_select, d_main, e_src, e_adapt, g_calib, pm_build, pm_setup, pm_unit, pm_smoke,
        f_select_src, f_main_src, f_select_tta, f_main_tta, analysis, pack
        (all = d_select ... f_main_tta + analysis, in this order; pm_* must have passed before f_*)
"""
import argparse, hashlib, itertools, json, os, shutil, subprocess, sys, time

import run_v8 as V8
from run_v8 import run_jobs, src_args, grid, cname, a_inner_dir, a_main_dir, record_source, BACKBONES, REFS, SESSIONS, SEEDS, \
    ROUNDS, FIXED, EPOCHS, SEL_EPOCHS, SEL_NPR

PY = sys.executable
ROOT = os.path.dirname(os.path.abspath(__file__))
PM = os.path.join(os.path.dirname(ROOT), "radar_gesture_pantomime")
PM_DATA = "data/pantomime_v9.npz"
SFDA = {
    "aad": ("src.sfda_v9", [["--method", "aad", "--lr", str(lr), "--K", str(k)] for lr in (1e-4, 3e-4) for k in (3, 5)]),
    "nrc": ("src.sfda_v9", [["--method", "nrc", "--lr", str(lr), "--K", str(k), "--KK", str(kk)] for lr in (1e-4, 3e-4) for k, kk in ((3, 2), (5, 5))]),
    "sar": ("src.sfda_v9", [["--method", "sar", "--lr", str(lr)] for lr in (2.5e-4, 1e-3)]),
}
TTA_V9 = {m: ("src.tcshot_v9" if mod.endswith("tcshot_v8") else "src.tta_v9", g) for m, (mod, g) in V8.TTA.items()}
PM_METHODS = {m: TTA_V9[m] for m in ("adabn", "tent", "shot", "tcshot")}
PM_METHODS.update(SFDA)
FIXED_V9 = {m: ("src.tcshot_v9" if m == "tcshot" else "src.tta_v9", argv, r) for m, (_, argv, r) in FIXED.items()}
E_REFS, E_SEEDS = ["median", "tdasc"], [0, 1, 2]
G_MINUTES = "1,2,5"


def applicable(m, b):
    return not (m == "adabn" and b != "PCT-4D")


def load(p):
    if not os.path.exists(p):
        raise SystemExit(f"missing {p}: run the previous stage first")
    return json.load(open(p))


class In:
    """Run a block inside another package directory."""
    def __init__(self, d):
        self.d = d

    def __enter__(self):
        self.old = os.getcwd(); os.chdir(self.d)

    def __exit__(self, *a):
        os.chdir(self.old)


# ------------------------------------------------------------------------------------- shared nested TTA selection
def select_tta(methods, refs, src_sel, tag, out_json, rounds=ROUNDS):
    jobs = []
    sel_dir = lambda m, k, b, r, f, v: f"runs_v9/{tag}_select/{m}__c{k}__{b}__{r}__o{f}__v{v}"
    for m, (module, g) in methods.items():
        for b, r, f in itertools.product(BACKBONES, refs, SESSIONS):
            if not applicable(m, b):
                continue
            for k, extra in enumerate(g):
                for v in SESSIONS:
                    if v != f:
                        jobs.append((sel_dir(m, k, b, r, f, v), module, ["--src", src_sel(b, r, f, v), "--rounds", str(1 if m == "adabn" else rounds)] + extra))
    return jobs, sel_dir


def finish_selection(methods, refs, sel_dir, out_json):
    out = {}
    for m, (module, g) in methods.items():
        for b, r, f in itertools.product(BACKBONES, refs, SESSIONS):
            if not applicable(m, b):
                continue
            sc, src = {}, None
            for k in range(len(g)):
                rr = [json.load(open(sel_dir(m, k, b, r, f, v) + "/result.json")) for v in SESSIONS if v != f]
                src = sum(x["source_window"]["accuracy"] for x in rr) / 3
                for j in range(len(rr[0]["transductive"])):
                    sc[f"c{k}_r{j + 1}"] = sum(x["transductive"][j]["window"]["accuracy"] for x in rr) / 3
            sc["none_r0"] = src
            best = max(sc, key=sc.get)                 # ties: first in insertion order (as v5-v8)
            k, rounds = (0, 0) if best == "none_r0" else (int(best.split("_")[0][1:]), int(best.split("_")[1][1:]))
            out[f"{m}|{b}|{r}|{f}"] = {"module": module, "config": k, "args": g[k], "rounds": rounds, "inner_adapted": sc[best], "inner_source": src, "all": sc}
    os.makedirs(os.path.dirname(out_json), exist_ok=True)
    json.dump({"selected": out, "rule": "mean transductive accuracy on the 3 inner validation scenes treated as unlabelled targets; "
               "'none' (rounds 0) is a candidate (as v5-v8)"}, open(out_json, "w"), indent=1)


def main_tta(methods, refs, sel_json, main_src, tag, n):
    sel = load(sel_json)["selected"]
    jobs, zero = [], []
    for m in methods:
        for b, r, f, s in itertools.product(BACKBONES, refs, SESSIONS, SEEDS):
            if not applicable(m, b):
                continue
            c = sel[f"{m}|{b}|{r}|{f}"]
            j = (f"runs_v9/{tag}_main/{m}__{b}__{r}__o{f}__s{s}", c["module"], ["--src", main_src(b, r, f, s), "--rounds", str(c["rounds"]), "--inductive", "1"] + c["args"])
            (zero if c["rounds"] == 0 else jobs).append(j)
    run_jobs(jobs, n)
    for out, _, argv in zero:
        record_source(out, argv[1])


# ------------------------------------------------------------------------------------------------------ stages
def stage_check(n):
    for p in ("src/v8.py", "src/tta.py", "src/tcshot.py", "src/v9.py", "src/sfda_v9.py", "src/calib_v9.py", "run_v8.py",
              "results_v8/selection_src.json", "tools/build_pantomime_v9.py", "tools/setup_pantomime_v9.py"):
        if not os.path.exists(p):
            raise SystemExit(f"CHECK FAILED: {p} missing")
    h = hashlib.sha256(open(V8.DATA, "rb").read()).hexdigest()
    if h != V8.DATA_SHA256:
        raise SystemExit(f"CHECK FAILED: {V8.DATA} sha256 {h}")
    sel = load("results_v8/selection_src.json")["selected"]
    miss = [d for b, r, f, s in itertools.product(BACKBONES, REFS, SESSIONS, SEEDS) for d in [a_main_dir(b, r, f, s)] if not os.path.exists(d + "/best.pt")]
    miss += [d for b, r, f, g in itertools.product(BACKBONES, REFS, SESSIONS, SESSIONS) if g != f
             for d in [a_inner_dir(b, r, sel[f"{b}|{r}|{f}"], f, g)] if not os.path.exists(d + "/best.pt")]
    if miss:
        raise SystemExit(f"CHECK FAILED: {len(miss)} v8 checkpoints missing, e.g. {miss[:3]}")
    if not os.path.isdir("data/external/pantomime/extracted/dataset_5_11_2020"):
        raise SystemExit("CHECK FAILED: Pantomime not found at data/external/pantomime/extracted/dataset_5_11_2020")
    import torch
    print("cuda:", torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else "")
    print("v8 checkpoints: 80 final + 192 inner present")
    print("CHECK V9 PASSED")


def stage_unit(n):
    subprocess.run([PY, "tools/unit_check_v9.py"], check=True)


def stage_smoke(n):
    root = "runs_v9/smoke"
    shutil.rmtree(root, ignore_errors=True)
    base = ["--epochs", "1", "--limit", "12", "--workers", "0"]
    src = f"{root}/src"; inner = f"{root}/inner"; single = f"{root}/single"
    run_jobs([(src, "src.train_v9", src_args("PCT-4D", "tdasc", {"aug": "base", "v0": 0.15}, ["--outer", "1"] + base)),
              (inner, "src.train_v9", src_args("PN-GRU", "tdasc", {"aug": "base", "v0": 0.15}, ["--protocol", "inner", "--outer", "0", "--val-group", "2"] + base)),
              (single, "src.train_v9", src_args("PN-GRU", "median", {"aug": "base", "v0": 0.15}, ["--outer", "3", "--train-scene", "1"] + base))], n)
    r = json.load(open(single + "/result.json"))
    assert r["train_scene"] == 1 and r["outer"] == 3
    jobs = []
    for m, (module, g) in SFDA.items():
        for k, extra in enumerate(g):
            jobs.append((f"{root}/{m}_c{k}", module, ["--src", src, "--rounds", "2", "--inductive", "1", "--workers", "0"] + extra))
        jobs.append((f"{root}/{m}_inner", module, ["--src", inner, "--rounds", "1", "--workers", "0"] + g[0]))
    for m, (module, argv, _) in FIXED_V9.items():
        jobs.append((f"{root}/{m}_single", module, ["--src", single, "--rounds", "1", "--inductive", "1", "--workers", "0"] + argv))
        jobs.append((f"{root}/g_{m}", "src.calib_v9", ["--src", src, "--method", m, "--lr", "3e-4", "--rounds", "1", "--minutes", "1,2",
                                                       "--workers", "0"] + (["--h", "2", "--filter", "1"] if m == "tcshot" else [])))
    run_jobs(jobs, n)
    shutil.rmtree(root, ignore_errors=True)
    print("SMOKE TEST V9 PASSED")


def stage_d_select(n):
    sel = load("results_v8/selection_src.json")["selected"]
    jobs, sd = select_tta(SFDA, REFS, lambda b, r, f, v: a_inner_dir(b, r, sel[f"{b}|{r}|{f}"], f, v), "d", None)
    run_jobs(jobs, n)
    finish_selection(SFDA, REFS, sd, "results_v9/selection_d.json")


def stage_d_main(n):
    main_tta(SFDA, REFS, "results_v9/selection_d.json", a_main_dir, "d", n)


def e_src_dir(r, i, j, s):
    return f"runs_v9/e_src/PN-GRU__{r}__t{i}__o{j}__s{s}"


def stage_e_src(n):
    run_jobs([(e_src_dir(r, i, j, s), "src.train_v9", src_args("PN-GRU", r, {"aug": "base", "v0": 0.15},
                                                               ["--outer", str(j), "--train-scene", str(i), "--seed", str(s), "--epochs", str(EPOCHS)]))
              for r in E_REFS for i in SESSIONS for j in SESSIONS if j != i for s in E_SEEDS], n)


def stage_e_adapt(n):
    run_jobs([(f"runs_v9/e_adapt/{m}__PN-GRU__{r}__t{i}__o{j}__s{s}", module, ["--src", e_src_dir(r, i, j, s), "--rounds", str(rounds), "--inductive", "1"] + argv)
              for m, (module, argv, rounds) in FIXED_V9.items() for r in E_REFS for i in SESSIONS for j in SESSIONS if j != i for s in E_SEEDS], n)


def stage_g_calib(n):
    jobs = []
    for m in FIXED_V9:
        extra = ["--lr", "3e-4", "--rounds", str(FIXED_V9[m][2]), "--minutes", G_MINUTES] + (["--h", "2", "--filter", "1"] if m == "tcshot" else [])
        for b, f, s in itertools.product(BACKBONES, SESSIONS, SEEDS):
            jobs.append((f"runs_v9/g_calib/{m}__{b}__o{f}__s{s}", "src.calib_v9", ["--src", a_main_dir(b, "tdasc", f, s), "--method", m] + extra))
    run_jobs(jobs, n)


def stage_pm_build(n):
    if os.path.exists(PM_DATA):
        print("[skip] exists:", PM_DATA); return
    subprocess.run([PY, "-I", "tools/build_pantomime_v9.py", "--out", PM_DATA], check=True)


def stage_pm_setup(n):
    subprocess.run([PY, "tools/setup_pantomime_v9.py"], check=True)


def stage_pm_unit(n):
    with In(PM):
        subprocess.run([PY, os.path.join(ROOT, "tools/unit_check_v9.py"), "--pantomime"], check=True)


def stage_pm_smoke(n):
    with In(PM):
        root = "runs_v9/smoke"; shutil.rmtree(root, ignore_errors=True)
        base = ["--epochs", "1", "--limit", "12", "--workers", "0"]
        run_jobs([(f"{root}/src_{b}", "src.train_v9", src_args(b, "median", {"aug": "tilt", "v0": 0.15}, ["--outer", "2"] + base, PM_DATA)) for b in BACKBONES]
                 + [(f"{root}/inner", "src.train_v9", src_args("PN-GRU", "median", {"aug": "base", "v0": 0.15}, ["--protocol", "inner", "--outer", "0", "--val-group", "3"] + base, PM_DATA))], n)
        jobs = []
        for b in BACKBONES:
            for m, (module, g) in PM_METHODS.items():
                if applicable(m, b):
                    jobs.append((f"{root}/{m}_{b}", module, ["--src", f"{root}/src_{b}", "--rounds", "1", "--inductive", "1", "--workers", "0"] + g[-1]))
        jobs.append((f"{root}/tcshot_inner", "src.tcshot_v9", ["--src", f"{root}/inner", "--rounds", "1", "--workers", "0"] + PM_METHODS["tcshot"][1][0]))
        run_jobs(jobs, n)
        shutil.rmtree(root, ignore_errors=True)
    print("PANTOMIME SMOKE TEST V9 PASSED")


def pm_inner_dir(b, c, f, g):
    return f"runs_v9/f_select_src/{b}__median__{cname(c)}__o{f}__v{g}"


def pm_main_dir(b, f, s):
    return f"runs_v9/f_main_src/{b}__median__o{f}__s{s}"


def stage_f_select_src(n):
    with In(PM):
        jobs = [(pm_inner_dir(b, c, f, g), "src.train_v9", src_args(b, "median", c, ["--protocol", "inner", "--outer", str(f), "--val-group", str(g),
                                                                                   "--epochs", str(SEL_EPOCHS), "--n-per-rec", str(SEL_NPR)], PM_DATA))
                for b in BACKBONES for c in grid("median") for f in SESSIONS for g in SESSIONS if g != f]
        run_jobs(jobs, n)
        sel = {}
        for b, f in itertools.product(BACKBONES, SESSIONS):
            sc = {cname(c): sum(json.load(open(pm_inner_dir(b, c, f, g) + "/result.json"))["best_val_acc"] for g in SESSIONS if g != f) / 3 for c in grid("median")}
            best = max(sc, key=sc.get)
            sel[f"{b}|median|{f}"] = dict([c for c in grid("median") if cname(c) == best][0], inner_val=sc[best], all=sc)
        os.makedirs("results_v9", exist_ok=True)
        json.dump({"selected": sel, "rule": "mean inner-validation window accuracy over the 3 non-test environments"}, open("results_v9/selection_src.json", "w"), indent=1)


def stage_f_main_src(n):
    with In(PM):
        sel = load("results_v9/selection_src.json")["selected"]
        run_jobs([(pm_main_dir(b, f, s), "src.train_v9", src_args(b, "median", sel[f"{b}|median|{f}"], ["--outer", str(f), "--seed", str(s), "--epochs", str(EPOCHS)], PM_DATA))
                  for b, f, s in itertools.product(BACKBONES, SESSIONS, SEEDS)], n)


def stage_f_select_tta(n):
    with In(PM):
        sel = load("results_v9/selection_src.json")["selected"]
        jobs, sd = select_tta(PM_METHODS, ["median"], lambda b, r, f, v: pm_inner_dir(b, sel[f"{b}|median|{f}"], f, v), "f", None)
        run_jobs(jobs, n)
        finish_selection(PM_METHODS, ["median"], sd, "results_v9/selection_tta.json")


def stage_f_main_tta(n):
    with In(PM):
        main_tta(PM_METHODS, ["median"], "results_v9/selection_tta.json", lambda b, r, f, s: pm_main_dir(b, f, s), "f", n)


def stage_analysis(n):
    subprocess.run([PY, "-m", "src.aggregate_v9", "--pm", PM], check=True)


def stage_pack(n):
    import zipfile
    z = "v9_results.zip"
    keep = ("d_main", "e_src", "e_adapt", "g_calib", "f_main_src", "f_main")
    with zipfile.ZipFile(z, "w", zipfile.ZIP_DEFLATED) as zf:
        for base, arc in ((ROOT, "own"), (PM, "pantomime")):
            for sub in ("runs_v9", "results_v9"):
                for root, _, files in os.walk(os.path.join(base, sub)):
                    for fn in files:
                        p = os.path.join(root, fn); rel = os.path.relpath(p, base).replace(os.sep, "/")
                        part = rel.split("/")[1] if rel.startswith("runs_v9/") else ""
                        if fn in ("result.json", "run.json") or rel.startswith("results_v9/") or (fn.endswith(".npz") and part in keep):
                            zf.write(p, f"{arc}/{rel}")
        for p, arc in ((os.path.join(ROOT, "data/pantomime_v9_summary.json"), "pantomime/data/pantomime_v9_summary.json"),
                       (os.path.join(PM, "SETUP_v9.json"), "pantomime/SETUP_v9.json"), (os.path.join(ROOT, "CHANGES_v9.md"), "CHANGES_v9.md")):
            if os.path.exists(p):
                zf.write(p, arc)
    print(f"packed {z}: {os.path.getsize(z) / 1e6:.1f} MB")


ORDER = ["d_select", "d_main", "e_src", "e_adapt", "g_calib", "f_select_src", "f_main_src", "f_select_tta", "f_main_tta", "analysis"]
STAGES = ["check", "unit", "smoke", "pm_build", "pm_setup", "pm_unit", "pm_smoke"] + ORDER + ["pack"]


def main():
    ap = argparse.ArgumentParser(allow_abbrev=False)
    ap.add_argument("--stage", required=True, choices=STAGES + ["all"])
    ap.add_argument("--jobs", type=int, default=3)
    a = ap.parse_args()
    os.chdir(ROOT)
    for st in (ORDER if a.stage == "all" else [a.stage]):
        t0 = time.time(); print(f"== {st}", flush=True)
        globals()[f"stage_{st}"](a.jobs)
        os.makedirs(os.path.join(ROOT, "results_v9"), exist_ok=True)
        with open(os.path.join(ROOT, "results_v9/stages.log"), "a", encoding="utf-8") as fh:
            fh.write(f"{st}\t{time.strftime('%Y-%m-%dT%H:%M:%S')}\telapsed {time.time() - t0:.1f}s\tjobs {a.jobs}\n")


if __name__ == "__main__":
    main()

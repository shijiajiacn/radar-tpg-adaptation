"""v8 orchestrator: final experiments of the T-ITS paper on the rebuilt dataset recordings_v5.npz.
Copy the v8 overlay into the own-data package (radar_gesture_v4, which already contains the v5 / v6 / v7 overlays)
and run inside it (see 00_START_HERE_v8.md). New runs -> runs_v8/, results -> results_v8/. Every stage is resumable.

Part A  final pipeline on v5 data: nested selection of the source model (median / T-DASC x 2 backbones), final source
        models (4 outer scenes x 5 seeds), nested selection + final runs of the adaptation methods (AdaBN, TENT, SHOT,
        TC-SHOT and its two ablations), transductive + inductive.
Part B  representation study: point cloud (PN-GRU, median / T-DASC) vs range-Doppler vs range-azimuth vs fusion,
        one fixed training recipe for all, then SHOT and TC-SHOT with one fixed (pre-registered) configuration.
Part C  calibration budget: adapt once on the first 1 / 2 / 5 / 10 min of the new scene, evaluate on the rest.

Stages: check, prep_cube, unit, smoke, a_select_src, a_main_src, a_select_tta, a_main_tta, b_src, b_adapt, c_calib,
        analysis, pack   (all = every stage from a_select_src to analysis, in this order)
"""
import argparse, hashlib, itertools, json, os, shutil, subprocess, sys, time

PY = sys.executable
DATA = "data/recordings_v5.npz"
DATA_SHA256 = "c01057a2bd78e840c0d2e0b010f0db035b55e9e85158c206c6019e84ed993ef9"
BACKBONES, REFS, SESSIONS, SEEDS = ["PN-GRU", "PCT-4D"], ["median", "tdasc"], [0, 1, 2, 3], [0, 1, 2, 3, 4]
LR, HORIZON, SEL_EPOCHS, SEL_NPR, EPOCHS = 1e-3, 400, 20, 8, 60
AUGS, V0S = ["base", "tilt"], [0.10, 0.15, 0.25]
ROUNDS = 3
TTA_LRS = (1e-4, 3e-4)
# method -> (module, grid). All rounds 1..3 are evaluated in selection; 'no adaptation' is also a candidate.
TTA = {
    "adabn": ("src.tta_v8", [["--method", "adabn"]]),
    "tent": ("src.tta_v8", [["--method", "tent", "--lr", str(lr)] for lr in (1e-4, 1e-3)]),
    "shot": ("src.tta_v8", [["--method", "shot", "--lr", str(lr)] for lr in TTA_LRS]),
    "tcshot": ("src.tcshot_v8", [["--method", "tcshot", "--h", str(h), "--filter", "1", "--lr", str(lr)] for h in (1, 2) for lr in TTA_LRS]),
    "tcshot_nofilter": ("src.tcshot_v8", [["--method", "tcshot_nofilter", "--h", str(h), "--filter", "0", "--lr", str(lr)] for h in (1, 2) for lr in TTA_LRS]),
    "tcshot_nosmooth": ("src.tcshot_v8", [["--method", "tcshot_nosmooth", "--h", "0", "--filter", "1", "--lr", str(lr)] for lr in TTA_LRS]),
}
# Part B / C fixed configurations = the configurations most often selected for PN-GRU in v5 (SHOT) and v6 (TC-SHOT)
FIXED = {"shot": ("src.tta_v8", ["--method", "shot", "--lr", "3e-4"], 3),
         "tcshot": ("src.tcshot_v8", ["--method", "tcshot", "--h", "2", "--filter", "1", "--lr", "3e-4"], 3)}
REPS = {  # name -> (backbone, ref)
    "pc_median": ("PN-GRU", "median"), "pc_tdasc": ("PN-GRU", "tdasc"),
    "rd": ("RD-GRU", "median"), "ra": ("RA-GRU", "median"), "fuse": ("Fuse-GRU", "tdasc")}
MINUTES = "1,2,5,10"


def applicable(m, b):
    return not (m == "adabn" and b != "PCT-4D")


def load(p):
    if not os.path.exists(p):
        raise SystemExit(f"missing {p}: run the previous stage first")
    return json.load(open(p))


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


def grid(ref):
    return [{"aug": a, "v0": 0.15} for a in AUGS] if ref == "median" else [{"aug": a, "v0": v} for a in AUGS for v in V0S]


def cname(c):
    return f"{c['aug']}_v{c['v0']}"


def src_args(b, r, c, extra, data=DATA):
    return ["--backbone", b, "--ref", r, "--aug", c["aug"], "--v0", str(c["v0"]), "--horizon", str(HORIZON), "--lr", str(LR),
            "--data", data] + extra


def a_inner_dir(b, r, c, f, g):
    return f"runs_v8/a_select_src/{b}__{r}__{cname(c)}__o{f}__v{g}"


def a_main_dir(b, r, f, s):
    return f"runs_v8/a_main_src/{b}__{r}__o{f}__s{s}"


def tta_sel_dir(m, k, b, r, f, g):
    return f"runs_v8/a_select_tta/{m}__c{k}__{b}__{r}__o{f}__v{g}"


# ------------------------------------------------------------------------------------------------------ stages
def stage_check(n):
    for p in ("src/tta.py", "src/tcshot.py", "src/tcshot_core.py", "src/v5.py", "src/aggregate.py", "src/v8.py", "src/calib_v8.py"):
        if not os.path.exists(p):
            raise SystemExit(f"CHECK FAILED: {p} missing (install the v5 / v6 / v8 overlays)")
    if not os.path.exists(DATA):
        raise SystemExit(f"CHECK FAILED: {DATA} missing (copy rebuild_v5_out/recordings_v5.npz)")
    h = hashlib.sha256(open(DATA, "rb").read()).hexdigest()
    if h != DATA_SHA256:
        raise SystemExit(f"CHECK FAILED: {DATA} sha256 {h} != {DATA_SHA256}")
    print("data sha256 ok")
    import torch
    print("cuda:", torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else "")
    print("CHECK V8 PASSED")


def stage_prep_cube(n, cube_src):
    """Pack the per-file cubes of rebuild_v5data into two memory-mapped arrays (float16) + index."""
    import numpy as np
    out = os.environ.get("V8_CUBE", "data/cube_v8")
    if os.path.exists(os.path.join(out, "index.npz")):
        print("[skip] cube already prepared:", out); return
    z = np.load(DATA, allow_pickle=False)
    ids = sorted(set(z["cube_id"].tolist()))
    nfr = {}
    for c in ids:
        with np.load(os.path.join(cube_src, f"{c:04d}.npz"), allow_pickle=False) as q:
            fr = q["frames"]
            if not np.array_equal(fr, np.arange(1, len(fr) + 1)):
                raise SystemExit(f"cube {c}: frames not contiguous from 1")
            nfr[c] = len(fr)
    tot = sum(nfr.values())
    os.makedirs(out + ".tmp", exist_ok=True)
    rd = np.lib.format.open_memmap(os.path.join(out + ".tmp", "rd.npy"), "w+", np.float16, (tot, 24, 96))
    ra = np.lib.format.open_memmap(os.path.join(out + ".tmp", "ra.npy"), "w+", np.float16, (tot, 24, 64))
    off, o = {}, 0
    for k, c in enumerate(ids):
        with np.load(os.path.join(cube_src, f"{c:04d}.npz"), allow_pickle=False) as q:
            n_ = nfr[c]; rd[o:o + n_] = q["rd_db"]; ra[o:o + n_] = q["ra_db"]; off[c] = o; o += n_
        if (k + 1) % 50 == 0:
            print(f"  {k + 1}/{len(ids)}", flush=True)
    rd.flush(); ra.flush(); del rd, ra
    np.savez(os.path.join(out + ".tmp", "index.npz"), cube_id=np.array(ids), offset=np.array([off[c] for c in ids]),
             n_frames=np.array([nfr[c] for c in ids]))
    os.replace(out + ".tmp", out)
    print(f"cube prepared: {len(ids)} recordings, {tot} frames -> {out}")


def stage_unit(n):
    subprocess.run([PY, "tools/unit_check_v8.py"], check=True)


def stage_smoke(n):
    root = "runs_v8/smoke"
    shutil.rmtree(root, ignore_errors=True)
    base = ["--epochs", "1", "--limit", "12", "--workers", "0"]
    jobs = [(f"{root}/src_{b}_{r}", "src.train_v8", src_args(b, r, {"aug": "tilt", "v0": 0.15}, ["--outer", "3"] + base))
            for b, r in itertools.product(BACKBONES, REFS)]
    jobs += [(f"{root}/rep_{k}", "src.train_v8", src_args(b, r, {"aug": "base", "v0": 0.15}, ["--outer", "3"] + base))
             for k, (b, r) in REPS.items()]
    jobs.append((f"{root}/src_inner", "src.train_v8", src_args("PCT-4D", "tdasc", {"aug": "base", "v0": 0.15},
                                                               ["--protocol", "inner", "--outer", "0", "--val-group", "3"] + base)))
    run_jobs(jobs, n)
    aj = []
    for b, r in itertools.product(BACKBONES, REFS):
        for m, (module, g) in TTA.items():
            if applicable(m, b):
                aj.append((f"{root}/{m}_{b}_{r}", module, ["--src", f"{root}/src_{b}_{r}", "--rounds", "2", "--inductive", "1", "--workers", "0"] + g[-1]))
    for k in REPS:
        for m, (module, argv, _) in FIXED.items():
            aj.append((f"{root}/{m}_rep_{k}", module, ["--src", f"{root}/rep_{k}", "--rounds", "1", "--inductive", "1", "--workers", "0"] + argv))
    aj.append((f"{root}/tcshot_inner", "src.tcshot_v8", ["--src", f"{root}/src_inner", "--rounds", "1", "--workers", "0"] + TTA["tcshot"][1][0]))
    for m, (_, argv, _) in FIXED.items():
        aj.append((f"{root}/calib_{m}", "src.calib_v8", ["--src", f"{root}/src_PN-GRU_tdasc", "--method", m, "--lr", "3e-4", "--rounds", "1",
                                                         "--minutes", "1,2", "--workers", "0"] + (["--h", "2", "--filter", "1"] if m == "tcshot" else [])))
    run_jobs(aj, n)
    shutil.rmtree(root, ignore_errors=True)
    print("SMOKE TEST V8 PASSED")


def stage_a_select_src(n):
    jobs = [(a_inner_dir(b, r, c, f, g), "src.train_v8",
             src_args(b, r, c, ["--protocol", "inner", "--outer", str(f), "--val-group", str(g), "--epochs", str(SEL_EPOCHS), "--n-per-rec", str(SEL_NPR)]))
            for b, r in itertools.product(BACKBONES, REFS) for c in grid(r) for f in SESSIONS for g in SESSIONS if g != f]
    run_jobs(jobs, n)
    sel = {}
    for b, r, f in itertools.product(BACKBONES, REFS, SESSIONS):
        sc = {cname(c): sum(json.load(open(a_inner_dir(b, r, c, f, g) + "/result.json"))["best_val_acc"] for g in SESSIONS if g != f) / 3
              for c in grid(r)}
        best = max(sc, key=sc.get)
        sel[f"{b}|{r}|{f}"] = dict([c for c in grid(r) if cname(c) == best][0], inner_val=sc[best], all=sc)
    os.makedirs("results_v8", exist_ok=True)
    json.dump({"selected": sel, "rule": "mean inner-validation window accuracy over the 3 non-test scenes"}, open("results_v8/selection_src.json", "w"), indent=1)


def stage_a_main_src(n):
    sel = load("results_v8/selection_src.json")["selected"]
    run_jobs([(a_main_dir(b, r, f, s), "src.train_v8", src_args(b, r, sel[f"{b}|{r}|{f}"], ["--outer", str(f), "--seed", str(s), "--epochs", str(EPOCHS),
                                                                                           "--early", "1", "--tilt-eval", "1"]))
              for b, r, f, s in itertools.product(BACKBONES, REFS, SESSIONS, SEEDS)], n)


def stage_a_select_tta(n):
    sel = load("results_v8/selection_src.json")["selected"]
    jobs = []
    for m, (module, g) in TTA.items():
        for b, r, f in itertools.product(BACKBONES, REFS, SESSIONS):
            if not applicable(m, b):
                continue
            for k, extra in enumerate(g):
                for v in SESSIONS:
                    if v != f:
                        jobs.append((tta_sel_dir(m, k, b, r, f, v), module,
                                     ["--src", a_inner_dir(b, r, sel[f"{b}|{r}|{f}"], f, v), "--rounds", str(1 if m == "adabn" else ROUNDS)] + extra))
    run_jobs(jobs, n)
    out = {}
    for m, (module, g) in TTA.items():
        for b, r, f in itertools.product(BACKBONES, REFS, SESSIONS):
            if not applicable(m, b):
                continue
            sc, src = {}, None
            for k in range(len(g)):
                rr = [json.load(open(tta_sel_dir(m, k, b, r, f, v) + "/result.json")) for v in SESSIONS if v != f]
                src = sum(x["source_window"]["accuracy"] for x in rr) / 3
                for j in range(len(rr[0]["transductive"])):
                    sc[f"c{k}_r{j + 1}"] = sum(x["transductive"][j]["window"]["accuracy"] for x in rr) / 3
            sc["none_r0"] = src
            best = max(sc, key=sc.get)                 # ties: first in insertion order (as v5 / v6)
            k, rounds = (0, 0) if best == "none_r0" else (int(best.split("_")[0][1:]), int(best.split("_")[1][1:]))
            out[f"{m}|{b}|{r}|{f}"] = {"module": module, "config": k, "args": g[k], "rounds": rounds, "inner_adapted": sc[best], "inner_source": src, "all": sc}
    json.dump({"selected": out, "rule": "mean transductive accuracy on the 3 inner validation scenes treated as unlabelled targets; "
               "'none' (rounds 0) is a candidate (as v5 / v6)"}, open("results_v8/selection_tta.json", "w"), indent=1)


def record_source(out, src):
    """'No adaptation' selected: store the source predictions in the adaptation layout (as v6)."""
    import numpy as np
    if os.path.exists(out + "/result.json"):
        return
    os.makedirs(out, exist_ok=True)
    r = json.load(open(src + "/result.json")); d = np.load(src + "/test_predictions.npz")
    for fn in ("adapt_predictions_inductive.npz", "adapt_predictions.npz"):
        np.savez_compressed(f"{out}/{fn}", prob=d["prob"], y=d["y"], rec=d["rec"], start=d["start"])
    z = {"round": 0, "window": r["test_window"], "recording": r["test_recording"]}
    json.dump({"src": src, "method": os.path.basename(out).split("__")[0], "backbone": r["backbone"], "ref": r["ref"], "outer": r["outer"],
               "seed": r["seed"], "rounds": 0, "no_adaptation_selected": True, "source_window": r["test_window"],
               "transductive": [z], "inductive": [z]}, open(out + "/result.json", "w"), indent=1)
    print("[no adaptation selected]", out)


def stage_a_main_tta(n):
    sel = load("results_v8/selection_tta.json")["selected"]
    jobs, zero = [], []
    for m in TTA:
        for b, r, f, s in itertools.product(BACKBONES, REFS, SESSIONS, SEEDS):
            if not applicable(m, b):
                continue
            c = sel[f"{m}|{b}|{r}|{f}"]
            j = (f"runs_v8/a_main_tta/{m}__{b}__{r}__o{f}__s{s}", c["module"], ["--src", a_main_dir(b, r, f, s), "--rounds", str(c["rounds"]), "--inductive", "1"] + c["args"])
            (zero if c["rounds"] == 0 else jobs).append(j)
    run_jobs(jobs, n)
    for out, _, argv in zero:
        record_source(out, argv[1])


def b_src_dir(k, f, s):
    return f"runs_v8/b_src/{k}__o{f}__s{s}"


def stage_b_src(n):
    run_jobs([(b_src_dir(k, f, s), "src.train_v8", src_args(b, r, {"aug": "base", "v0": 0.15}, ["--outer", str(f), "--seed", str(s), "--epochs", str(EPOCHS)]))
              for k, (b, r) in REPS.items() for f, s in itertools.product(SESSIONS, SEEDS)], n)


def stage_b_adapt(n):
    run_jobs([(f"runs_v8/b_adapt/{m}__{k}__o{f}__s{s}", module, ["--src", b_src_dir(k, f, s), "--rounds", str(rounds), "--inductive", "1"] + argv)
              for m, (module, argv, rounds) in FIXED.items() for k in REPS for f, s in itertools.product(SESSIONS, SEEDS)], n)


def stage_c_calib(n):
    jobs = []
    for m, (_, argv, rounds) in FIXED.items():
        extra = ["--lr", "3e-4", "--rounds", str(rounds), "--minutes", MINUTES] + (["--h", "2", "--filter", "1"] if m == "tcshot" else [])
        for b, f, s in itertools.product(BACKBONES, SESSIONS, SEEDS):
            jobs.append((f"runs_v8/c_calib/{m}__{b}__o{f}__s{s}", "src.calib_v8", ["--src", a_main_dir(b, "tdasc", f, s), "--method", m] + extra))
    run_jobs(jobs, n)


def stage_analysis(n):
    subprocess.run([PY, "-m", "src.aggregate_v8"], check=True)


def stage_pack(n):
    """results_v8/, every result.json / run.json, prediction files of the final runs, CHANGES_v8.md. No checkpoints."""
    import zipfile
    keep_npz = ("a_main_src", "a_main_tta", "b_src", "b_adapt", "c_calib")
    z = "v8_results.zip"
    with zipfile.ZipFile(z, "w", zipfile.ZIP_DEFLATED) as zf:
        for root, _, files in os.walk("runs_v8"):
            for fn in files:
                p = os.path.join(root, fn)
                part = p.replace(os.sep, "/").split("/")[1]
                if fn in ("result.json", "run.json") or (fn.endswith(".npz") and part in keep_npz):
                    zf.write(p)
        for root, _, files in os.walk("results_v8"):
            for fn in files:
                zf.write(os.path.join(root, fn))
        if os.path.exists("CHANGES_v8.md"):
            zf.write("CHANGES_v8.md")
    print(f"packed {z}: {os.path.getsize(z) / 1e6:.1f} MB")


ORDER = ["a_select_src", "a_main_src", "a_select_tta", "a_main_tta", "b_src", "b_adapt", "c_calib", "analysis"]


def main():
    ap = argparse.ArgumentParser(allow_abbrev=False)
    ap.add_argument("--stage", required=True, choices=["check", "prep_cube", "unit", "smoke"] + ORDER + ["all", "pack"])
    ap.add_argument("--jobs", type=int, default=3)
    ap.add_argument("--cube-src", default="../rebuild_v5_out/cube", help="prep_cube: folder with the per-file cubes of rebuild_v5data")
    a = ap.parse_args()
    os.chdir(os.path.dirname(os.path.abspath(__file__)))
    for st in (ORDER if a.stage == "all" else [a.stage]):
        t0 = time.time(); print(f"== {st}", flush=True)
        if st == "prep_cube":
            stage_prep_cube(a.jobs, a.cube_src)
        else:
            globals()[f"stage_{st}"](a.jobs)
        os.makedirs("results_v8", exist_ok=True)
        with open("results_v8/stages.log", "a", encoding="utf-8") as fh:
            fh.write(f"{st}\t{time.strftime('%Y-%m-%dT%H:%M:%S')}\telapsed {time.time() - t0:.1f}s\tjobs {a.jobs}\n")


if __name__ == "__main__":
    main()

"""v13 orchestrator: deployment-oriented supplementary experiments on the unchanged recordings_v5 data (no new recordings).
Install into the own-data package next to run_v8.py (v8 overlay and its runs_v8 / results_v8 must be present) and run there
(see 00_START_HERE_v13.md). New runs -> runs_v13/, results -> results_v13/. Every stage is resumable; old runs are only read.

Part W  2-s windows (50 frames): new source models (PN-GRU / PCT-4D x median / T-DASC, source configuration selected in v8),
        then SHOT and TC-SHOT with the configurations selected in v8 for the same cell (fixed, not re-selected).
Part S  SNR-loss stress test: the v8 final source models, SHOT and TC-SHOT (v8-selected configurations) on target data from
        which every detection weaker than (minimum SNR + D) dB is removed, D = 2, 4, 6 (D = 0: the v8 runs themselves).
Part B  baseline backbones mmTPG-R and Tesla-R (src/models_v13.py) x median / T-DASC, trained with the PN-GRU / PCT-4D recipe
        (augmentation 'base', v0 = 0.15), then SHOT and TC-SHOT with the fixed configurations of Parts B / C of v8.

Stages: check, prep, unit, smoke, w_src, w_adapt, s_src, s_adapt, b_src, b_adapt, analysis, pack
        (all = w_src ... analysis, in this order)
"""
import argparse, hashlib, itertools, json, os, shutil, subprocess, sys, time

import run_v8 as V8

PY = sys.executable
BACKBONES, REFS, SESSIONS, SEEDS = V8.BACKBONES, V8.REFS, V8.SESSIONS, V8.SEEDS
WIN = 50
DROPS = (2, 4, 6)
BASE = ["mmTPG-R", "Tesla-R"]
METHODS = ("shot", "tcshot")
MODULE = {"src.tta_v8": "src.tta_v13", "src.tcshot_v8": "src.tcshot_v13"}
FIXED = {"shot": ("src.tta_v13", ["--method", "shot", "--lr", "3e-4"], 3),
         "tcshot": ("src.tcshot_v13", ["--method", "tcshot", "--h", "2", "--filter", "1", "--lr", "3e-4"], 3)}
FILES = ["src/v13.py", "src/models_v13.py", "src/train_v13.py", "src/tta_v13.py", "src/tcshot_v13.py", "src/srcpred_v13.py",
         "src/aggregate_v13.py", "tools/unit_check_v13.py"]


def w_src_dir(b, r, f, s):
    return f"runs_v13/w_src/{b}__{r}__o{f}__s{s}"


def s_src_dir(d, b, r, f, s):
    return f"runs_v13/s_src/d{d}/{b}__{r}__o{f}__s{s}"


def b_src_dir(b, r, f, s):
    return f"runs_v13/b_src/{b}__{r}__o{f}__s{s}"


def sel_tta():
    return V8.load("results_v8/selection_tta.json")["selected"]


def record(out, pred_npz, src, note):
    """'No adaptation' selected in v8 for this cell: store the source predictions in the adaptation layout (as v8)."""
    import numpy as np
    if os.path.exists(out + "/result.json"):
        return
    os.makedirs(out, exist_ok=True)
    d = np.load(pred_npz, allow_pickle=False)
    for fn in ("adapt_predictions_inductive.npz", "adapt_predictions.npz"):
        np.savez_compressed(f"{out}/{fn}", prob=d["prob"], y=d["y"], rec=d["rec"], start=d["start"])
    json.dump({"src": src, "rounds": 0, "no_adaptation_selected": True, "note": note}, open(out + "/result.json", "w"), indent=1)
    print("[no adaptation selected]", out)


# ------------------------------------------------------------------------------------------------------ stages
def stage_check(n):
    for p in FILES + ["run_v8.py", "src/v8.py", "src/tta.py", "src/tcshot.py", "src/train.py", "results_v8/selection_src.json",
                      "results_v8/selection_tta.json"]:
        if not os.path.exists(p):
            raise SystemExit(f"CHECK FAILED: {p} missing")
    miss = [V8.a_main_dir(b, r, f, s) for b, r, f, s in itertools.product(BACKBONES, REFS, SESSIONS, SEEDS)
            if not os.path.exists(V8.a_main_dir(b, r, f, s) + "/best.pt")]
    miss += [f"runs_v8/a_main_tta/{m}__{b}__{r}__o{f}__s{s}" for m, b, r, f, s in itertools.product(METHODS, BACKBONES, REFS, SESSIONS, SEEDS)
             if not os.path.exists(f"runs_v8/a_main_tta/{m}__{b}__{r}__o{f}__s{s}/adapt_predictions_inductive.npz")]
    if miss:
        raise SystemExit("CHECK FAILED: missing v8 runs:\n" + "\n".join(miss[:10]))
    h = hashlib.sha256(open(V8.DATA, "rb").read()).hexdigest()
    if h != V8.DATA_SHA256:
        raise SystemExit(f"CHECK FAILED: {V8.DATA} sha256 {h}")
    for p in FILES:
        print(p, hashlib.md5(open(p, "rb").read()).hexdigest())
    import torch, torchvision
    print("torch", torch.__version__, "torchvision", torchvision.__version__, "cuda:", torch.cuda.is_available())
    print("CHECK V13 PASSED")


def stage_prep(n):
    """data/recordings_v5_snr{D}.npz: detections with SNR < min SNR + D dB removed; original first / last frame kept."""
    import numpy as np
    z = np.load(V8.DATA, allow_pickle=False)
    P, ptr, snr = z["points"], z["rec_ptr"], z["point_snr_db"]
    lo = np.array([int(P[ptr[r]:ptr[r + 1], 4].min()) for r in range(len(ptr) - 1)])
    hi = np.array([int(P[ptr[r]:ptr[r + 1], 4].max()) for r in range(len(ptr) - 1)])
    base = float(snr.min())
    info = {"min_snr_db": base}
    for d in DROPS:
        out = f"data/recordings_v5_snr{d}.npz"
        keep = snr >= base + d
        cnt = np.array([int(keep[ptr[r]:ptr[r + 1]].sum()) for r in range(len(ptr) - 1)])
        new_ptr = np.concatenate([[0], np.cumsum(cnt)]).astype(ptr.dtype)
        fields = {k: z[k] for k in z.files}
        for k in ("points", "point_snr_db", "point_amp_db", "point_range_bin"):
            fields[k] = z[k][keep]
        fields["rec_ptr"] = new_ptr; fields["v13_lo"] = lo; fields["v13_hi"] = hi
        fields["v13_note"] = np.array(f"SNR loss {d} dB: detections with snr < {base + d:.4f} dB removed from recordings_v5.npz")
        if not os.path.exists(out):
            np.savez(out + ".tmp.npz", **fields); os.replace(out + ".tmp.npz", out)
        info[str(d)] = {"file": out, "kept_fraction": float(keep.mean()), "min_points_per_recording": int(cnt.min()),
                        "sha256": hashlib.sha256(open(out, "rb").read()).hexdigest()}
        print(f"SNR loss {d} dB: kept {100 * keep.mean():.1f}% of detections, min {cnt.min()} per recording -> {out}")
    os.makedirs("results_v13", exist_ok=True)
    json.dump(info, open("results_v13/prep.json", "w"), indent=1)


def stage_unit(n):
    subprocess.run([PY, "tools/unit_check_v13.py"], check=True)


def stage_smoke(n):
    import numpy as np
    root = "runs_v13/smoke"
    shutil.rmtree(root, ignore_errors=True)
    base = ["--epochs", "1", "--limit", "12", "--workers", "0", "--outer", "3"]
    cfg = {"aug": "base", "v0": 0.15}
    jobs = [(f"{root}/w_{b}", "src.train_v13", V8.src_args(b, "tdasc", cfg, base) + ["--win", str(WIN)]) for b in BACKBONES]
    jobs += [(f"{root}/b_{b}", "src.train_v13", V8.src_args(b, "median", cfg, base)) for b in BASE]
    V8.run_jobs(jobs, n)
    aj = []
    for k in [f"w_{b}" for b in BACKBONES] + [f"b_{b}" for b in BASE]:
        for m, (module, argv, _) in FIXED.items():
            aj.append((f"{root}/{m}_{k}", module, ["--src", f"{root}/{k}", "--rounds", "1", "--inductive", "1", "--workers", "0"] + argv))
    real = V8.a_main_dir("PN-GRU", "tdasc", 3, 0)
    aj.append((f"{root}/s_src", "src.srcpred_v13", ["--src", real, "--snr-drop", "4", "--workers", "0"]))
    aj.append((f"{root}/s_tcshot", "src.tcshot_v13", ["--src", real, "--snr-drop", "4", "--rounds", "1", "--inductive", "1", "--workers", "0"]
               + FIXED["tcshot"][1]))
    V8.run_jobs(aj, n)
    for b in BACKBONES:
        assert json.load(open(f"{root}/w_{b}/v13.json"))["win"] == WIN
        assert json.load(open(f"{root}/tcshot_w_{b}/v13.json"))["win"] == WIN
        st = np.load(f"{root}/tcshot_w_{b}/adapt_predictions_inductive.npz")["start"]
        print(f"w_{b}: {len(st)} adaptation windows with W = {WIN}")
    ref = np.load(real + "/test_predictions.npz"); new = np.load(f"{root}/s_src/test_predictions.npz")
    assert np.array_equal(ref["rec"], new["rec"]) and np.array_equal(ref["start"], new["start"]), "SNR-loss windows differ from v8"
    print(f"s_src: windows identical to v8 ({len(new['start'])}); source acc v8 {(ref['prob'].argmax(1) == ref['y']).mean():.4f} "
          f"-> 4 dB {(new['prob'].argmax(1) == new['y']).mean():.4f}")
    for f in sorted(os.listdir(root)):
        if os.path.exists(f"{root}/{f}/adapt_predictions_inductive.npz"):
            p = np.load(f"{root}/{f}/adapt_predictions_inductive.npz")["prob"]
            assert np.all(np.isfinite(p)), f
    shutil.rmtree(root, ignore_errors=True)
    print("SMOKE TEST V13 PASSED")


def stage_w_src(n):
    sel = V8.load("results_v8/selection_src.json")["selected"]
    V8.run_jobs([(w_src_dir(b, r, f, s), "src.train_v13",
                  V8.src_args(b, r, sel[f"{b}|{r}|{f}"], ["--outer", str(f), "--seed", str(s), "--epochs", str(V8.EPOCHS), "--early", "1"]) + ["--win", str(WIN)])
                 for b, r, f, s in itertools.product(BACKBONES, REFS, SESSIONS, SEEDS)], n)


def stage_w_adapt(n):
    sel = sel_tta(); jobs, zero = [], []
    for m, b, r, f, s in itertools.product(METHODS, BACKBONES, REFS, SESSIONS, SEEDS):
        c = sel[f"{m}|{b}|{r}|{f}"]; out = f"runs_v13/w_adapt/{m}__{b}__{r}__o{f}__s{s}"; src = w_src_dir(b, r, f, s)
        if c["rounds"] == 0:
            zero.append((out, src + "/test_predictions.npz", src))
        else:
            jobs.append((out, MODULE[c["module"]], ["--src", src, "--rounds", str(c["rounds"]), "--inductive", "1"] + c["args"]))
    V8.run_jobs(jobs, n)
    for out, npz, src in zero:
        record(out, npz, src, "v8 selection chose no adaptation for this cell")


def stage_s_src(n):
    V8.run_jobs([(s_src_dir(d, b, r, f, s), "src.srcpred_v13", ["--src", V8.a_main_dir(b, r, f, s), "--snr-drop", str(d)])
                 for d, b, r, f, s in itertools.product(DROPS, BACKBONES, REFS, SESSIONS, SEEDS)], n)


def stage_s_adapt(n):
    sel = sel_tta(); jobs, zero = [], []
    for d, m, b, r, f, s in itertools.product(DROPS, METHODS, BACKBONES, REFS, SESSIONS, SEEDS):
        c = sel[f"{m}|{b}|{r}|{f}"]; out = f"runs_v13/s_adapt/d{d}/{m}__{b}__{r}__o{f}__s{s}"
        if c["rounds"] == 0:
            zero.append((out, s_src_dir(d, b, r, f, s) + "/test_predictions.npz", V8.a_main_dir(b, r, f, s)))
        else:
            jobs.append((out, MODULE[c["module"]], ["--src", V8.a_main_dir(b, r, f, s), "--snr-drop", str(d), "--rounds", str(c["rounds"]),
                                                     "--inductive", "1"] + c["args"]))
    V8.run_jobs(jobs, n)
    for out, npz, src in zero:
        record(out, npz, src, "v8 selection chose no adaptation for this cell")


def stage_b_src(n):
    V8.run_jobs([(b_src_dir(b, r, f, s), "src.train_v13", V8.src_args(b, r, {"aug": "base", "v0": 0.15},
                                                                       ["--outer", str(f), "--seed", str(s), "--epochs", str(V8.EPOCHS)]))
                 for b, r, f, s in itertools.product(BASE, REFS, SESSIONS, SEEDS)], n)


def stage_b_adapt(n):
    V8.run_jobs([(f"runs_v13/b_adapt/{m}__{b}__{r}__o{f}__s{s}", module, ["--src", b_src_dir(b, r, f, s), "--rounds", str(rounds), "--inductive", "1"] + argv)
                 for m, (module, argv, rounds) in FIXED.items() for b, r, f, s in itertools.product(BASE, REFS, SESSIONS, SEEDS)], n)


def stage_analysis(n):
    subprocess.run([PY, "-m", "src.aggregate_v13"], check=True)


def stage_pack(n):
    """results_v13/, every result.json / run.json / v13.json / prediction file of runs_v13, CHANGES_v13.md. No checkpoints."""
    import zipfile
    z = "v13_results.zip"
    with zipfile.ZipFile(z, "w", zipfile.ZIP_DEFLATED) as zf:
        for root, _, files in os.walk("runs_v13"):
            for fn in files:
                if fn in ("result.json", "run.json", "v13.json") or fn.endswith(".npz"):
                    zf.write(os.path.join(root, fn))
        for root, _, files in os.walk("results_v13"):
            for fn in files:
                zf.write(os.path.join(root, fn))
        if os.path.exists("CHANGES_v13.md"):
            zf.write("CHANGES_v13.md")
    print(f"packed {z}: {os.path.getsize(z) / 1e6:.1f} MB")


ORDER = ["w_src", "w_adapt", "s_src", "s_adapt", "b_src", "b_adapt", "analysis"]


def main():
    ap = argparse.ArgumentParser(allow_abbrev=False)
    ap.add_argument("--stage", required=True, choices=["check", "prep", "unit", "smoke"] + ORDER + ["all", "pack"])
    ap.add_argument("--jobs", type=int, default=3)
    a = ap.parse_args()
    os.chdir(os.path.dirname(os.path.abspath(__file__)))
    for st in (ORDER if a.stage == "all" else [a.stage]):
        t0 = time.time(); print(f"== {st}", flush=True)
        globals()[f"stage_{st}"](a.jobs)
        os.makedirs("results_v13", exist_ok=True)
        with open("results_v13/stages.log", "a", encoding="utf-8") as fh:
            fh.write(f"{st}\t{time.strftime('%Y-%m-%dT%H:%M:%S')}\telapsed {time.time() - t0:.1f}s\tjobs {a.jobs}\n")


if __name__ == "__main__":
    main()

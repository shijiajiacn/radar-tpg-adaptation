"""v14 orchestrator: confirmation on recordings never used in development (TCG-Radar-v1.0 additions, GR 48 + ZHJ 99).
Install into the own-data package next to run_v8.py (v8 overlay and its runs_v8 / results_v8 must be present) and run
there (see 00_START_HERE_v14.md). No training: the 80 v8 final source models are reused unchanged. New runs -> runs_v14/,
results -> results_v14/. Every stage is resumable; old runs and the TCG-Radar-v1.0 folder are only read.

Part N  target sets gr_h2 / gr_h3 / gr_h4 / zhj_h4 (data/recordings_v14_<set>.npz, built by --stage prep). Each set is
        adapted from the v8 source model whose held-out (outer) scene is the set's scene, so both the scene and the
        recordings are unseen. Source predictions, SHOT and TC-SHOT with the configurations selected in v8 for that cell
        (not re-selected), inductive halves, as in v8.

Stages: check, prep, unit, smoke, n_src, n_adapt, analysis, pack     (all = n_src, n_adapt, analysis)
"""
import argparse, hashlib, itertools, json, os, shutil, subprocess, sys, time

import run_v8 as V8

PY = sys.executable
BACKBONES, REFS, SEEDS = V8.BACKBONES, V8.REFS, V8.SEEDS
SETS = {"gr_h2": ("GR", 1), "gr_h3": ("GR", 2), "gr_h4": ("GR", 3), "zhj_h4": ("ZHJ", 3)}
EXPECTED_N = {"gr_h2": 16, "gr_h3": 16, "gr_h4": 16, "zhj_h4": 99}
TCG_DEFAULT = "/mnt/f/Ours/TCG-Radar-v1.0/05_Benchmarks/Extended_670/recordings_670.npz"
TCG_SHA256 = "4ed17d6595c16af196c73d8151d7c2cea648c703661d2aaab36343e74a9d8d3c"
METHODS = ("shot", "tcshot")
MODULE = {"src.tta_v8": "src.tta_v14", "src.tcshot_v8": "src.tcshot_v14"}
FILES = ["src/v14.py", "src/tta_v14.py", "src/tcshot_v14.py", "src/srcpred_v14.py", "src/aggregate_v14.py",
         "tools/unit_check_v14.py"]


def n_src_dir(t, b, r, s):
    return f"runs_v14/n_src/{t}/{b}__{r}__s{s}"


def n_adapt_dir(t, m, b, r, s):
    return f"runs_v14/n_adapt/{t}/{m}__{b}__{r}__s{s}"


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
def stage_check(n, a):
    for p in FILES + ["run_v8.py", "src/v8.py", "src/tta.py", "src/tcshot.py", "src/train.py", "results_v8/selection_tta.json"]:
        if not os.path.exists(p):
            raise SystemExit(f"CHECK FAILED: {p} missing")
    miss = [V8.a_main_dir(b, r, f, s) for b, r, f, s in itertools.product(BACKBONES, REFS, (1, 2, 3), SEEDS)
            if not os.path.exists(V8.a_main_dir(b, r, f, s) + "/best.pt")]
    if miss:
        raise SystemExit("CHECK FAILED: missing v8 source models:\n" + "\n".join(miss[:10]))
    h = hashlib.sha256(open(V8.DATA, "rb").read()).hexdigest()
    if h != V8.DATA_SHA256:
        raise SystemExit(f"CHECK FAILED: {V8.DATA} sha256 {h}")
    if not os.path.exists(a.tcg):
        raise SystemExit(f"CHECK FAILED: {a.tcg} missing (pass --tcg <path to recordings_670.npz>)")
    for p in FILES:
        print(p, hashlib.md5(open(p, "rb").read()).hexdigest())
    import torch
    print("torch", torch.__version__, "cuda:", torch.cuda.is_available())
    print("CHECK V14 PASSED")


def stage_prep(n, a):
    """data/recordings_v14_<set>.npz from recordings_670.npz; verifies that its first 523 rows are recordings_v5.npz."""
    import numpy as np
    h = hashlib.sha256(open(a.tcg, "rb").read()).hexdigest()
    if h != TCG_SHA256:
        raise SystemExit(f"PREP FAILED: {a.tcg} sha256 {h}, expected {TCG_SHA256} (handoff of 2026-12-21)")
    z, v = np.load(a.tcg, allow_pickle=False), np.load(V8.DATA, allow_pickle=False)
    P, ptr, P5, ptr5 = z["points"], z["rec_ptr"], v["points"], v["rec_ptr"]
    n5 = len(v["label"])
    if not (list(map(str, z["classes"])) == list(map(str, v["classes"]))):
        raise SystemExit("PREP FAILED: class dictionaries differ")
    if not (np.array_equal(z["label"][:n5], v["label"]) and np.array_equal(z["group"][:n5], v["group"])):
        raise SystemExit("PREP FAILED: labels / scenes of the first 523 rows differ from recordings_v5.npz")
    for r in range(n5):
        if not np.array_equal(P[ptr[r]:ptr[r + 1]], P5[ptr5[r]:ptr5[r + 1]]):
            raise SystemExit(f"PREP FAILED: points of row {r} differ from recordings_v5.npz")
    src = np.array([str(x) for x in z["source_group"]])
    if set(src[:n5]) != {"Main"} or set(src[n5:]) != {"GR", "ZHJ"}:
        raise SystemExit(f"PREP FAILED: unexpected source_group values {sorted(set(src))}")
    os.makedirs("data", exist_ok=True)
    info = {"tcg": a.tcg, "tcg_sha256": h, "main_rows_identical_to_v5": True, "sets": {}}
    per_rec = ("label", "group", "rec_id", "sha256", "quality", "full_frames")
    for t, (sg, g) in SETS.items():
        idx = np.where((src == sg) & (z["group"] == g))[0]
        if len(idx) != EXPECTED_N[t] or idx.min() < n5:
            raise SystemExit(f"PREP FAILED: {t}: {len(idx)} recordings (expected {EXPECTED_N[t]})")
        segs = [slice(ptr[r], ptr[r + 1]) for r in idx]
        cnt = np.array([s.stop - s.start for s in segs])
        f = {"points": np.concatenate([P[s] for s in segs]),
             "rec_ptr": np.concatenate([[0], np.cumsum(cnt)]).astype(ptr.dtype),
             "point_snr_db": np.concatenate([z["point_snr_db"][s] for s in segs]),
             "point_amp_db": np.concatenate([z["point_amp_db"][s] for s in segs]),
             "point_range_bin": np.concatenate([z["point_range_bin"][s] for s in segs]),
             "classes": z["classes"], "index_670": idx.astype(np.int64),
             "v14_note": np.array(f"v14 target set {t}: source_group {sg}, scene H{g + 1}; rows {idx.min()}-{idx.max()} of recordings_670.npz")}
        for k in per_rec:
            if k in z.files:
                f[k] = z[k][idx]
        out = f"data/recordings_v14_{t}.npz"
        if not os.path.exists(out):
            np.savez(out + ".tmp.npz", **f); os.replace(out + ".tmp.npz", out)
        lab = np.bincount(f["label"], minlength=8).tolist()
        q = {str(k): int(c) for k, c in zip(*np.unique(np.array([str(x) for x in f.get("quality", np.array([]))]), return_counts=True))}
        info["sets"][t] = {"file": out, "n": int(len(idx)), "scene": f"H{g + 1}", "outer": g, "class_counts": lab,
                           "quality": q, "points": int(cnt.sum()), "min_points_per_recording": int(cnt.min()),
                           "sha256": hashlib.sha256(open(out, "rb").read()).hexdigest()}
        print(f"{t}: {len(idx)} recordings, classes {lab}, quality {q}, {cnt.sum()} points -> {out}")
    os.makedirs("results_v14", exist_ok=True)
    json.dump(info, open("results_v14/prep.json", "w"), indent=1)
    print("PREP V14 PASSED")


def stage_unit(n, a):
    subprocess.run([PY, "tools/unit_check_v14.py"], check=True)


def stage_smoke(n, a):
    import numpy as np
    root = "runs_v14/smoke"
    shutil.rmtree(root, ignore_errors=True)
    src = V8.a_main_dir("PN-GRU", "tdasc", 1, 0)
    jobs = [(f"{root}/src", "src.srcpred_v14", ["--src", src, "--target", "gr_h2", "--workers", "0"])]
    for m in METHODS:
        module, argv, _ = V8.FIXED[m]
        jobs.append((f"{root}/{m}", MODULE[module], ["--src", src, "--target", "gr_h2", "--rounds", "1", "--inductive", "1",
                                                     "--workers", "0"] + argv))
    V8.run_jobs(jobs, n)
    for k in ("src", "shot", "tcshot"):
        assert json.load(open(f"{root}/{k}/v14.json"))["target"] == "gr_h2", k
        fn = "test_predictions.npz" if k == "src" else "adapt_predictions_inductive.npz"
        d = np.load(f"{root}/{k}/{fn}", allow_pickle=False)
        assert np.all(np.isfinite(d["prob"])) and len(np.unique(d["rec"])) == EXPECTED_N["gr_h2"], k
        print(f"{k}: {len(d['rec'])} windows from {len(np.unique(d['rec']))} recordings, acc {(d['prob'].argmax(1) == d['y']).mean():.4f}")
    try:                                                           # a scene mismatch must be refused
        subprocess.run([PY, "-m", "src.srcpred_v14", "--src", src, "--target", "zhj_h4", "--out", f"{root}/bad", "--workers", "0"],
                       check=True, capture_output=True)
        raise SystemExit("SMOKE FAILED: scene mismatch was not refused")
    except subprocess.CalledProcessError:
        print("scene mismatch refused (expected)")
    shutil.rmtree(root, ignore_errors=True)
    print("SMOKE TEST V14 PASSED")


def stage_n_src(n, a):
    V8.run_jobs([(n_src_dir(t, b, r, s), "src.srcpred_v14", ["--src", V8.a_main_dir(b, r, g, s), "--target", t])
                 for (t, (_, g)), b, r, s in itertools.product(SETS.items(), BACKBONES, REFS, SEEDS)], n)


def stage_n_adapt(n, a):
    sel = V8.load("results_v8/selection_tta.json")["selected"]; jobs, zero = [], []
    for (t, (_, g)), m, b, r, s in itertools.product(SETS.items(), METHODS, BACKBONES, REFS, SEEDS):
        c = sel[f"{m}|{b}|{r}|{g}"]; out = n_adapt_dir(t, m, b, r, s)
        if c["rounds"] == 0:
            zero.append((out, n_src_dir(t, b, r, s) + "/test_predictions.npz", V8.a_main_dir(b, r, g, s)))
        else:
            jobs.append((out, MODULE[c["module"]], ["--src", V8.a_main_dir(b, r, g, s), "--target", t, "--rounds", str(c["rounds"]),
                                                     "--inductive", "1"] + c["args"]))
    V8.run_jobs(jobs, n)
    for out, npz, src in zero:
        record(out, npz, src, "v8 selection chose no adaptation for this cell")


def stage_analysis(n, a):
    subprocess.run([PY, "-m", "src.aggregate_v14"], check=True)


def stage_pack(n, a):
    """results_v14/, every result.json / run.json / v14.json / prediction file of runs_v14, CHANGES_v14.md. No data, no checkpoints."""
    import zipfile
    z = "v14_results.zip"
    with zipfile.ZipFile(z, "w", zipfile.ZIP_DEFLATED) as zf:
        for root, _, files in os.walk("runs_v14"):
            for fn in files:
                if fn in ("result.json", "run.json", "v14.json") or fn.endswith(".npz"):
                    zf.write(os.path.join(root, fn))
        for root, _, files in os.walk("results_v14"):
            for fn in files:
                zf.write(os.path.join(root, fn))
        if os.path.exists("CHANGES_v14.md"):
            zf.write("CHANGES_v14.md")
    print(f"packed {z}: {os.path.getsize(z) / 1e6:.1f} MB")


ORDER = ["n_src", "n_adapt", "analysis"]


def main():
    ap = argparse.ArgumentParser(allow_abbrev=False)
    ap.add_argument("--stage", required=True, choices=["check", "prep", "unit", "smoke"] + ORDER + ["all", "pack"])
    ap.add_argument("--jobs", type=int, default=3)
    ap.add_argument("--tcg", default=TCG_DEFAULT, help="path of TCG-Radar-v1.0 05_Benchmarks/Extended_670/recordings_670.npz")
    a = ap.parse_args()
    a.tcg = os.path.abspath(a.tcg)
    os.chdir(os.path.dirname(os.path.abspath(__file__)))
    for st in (ORDER if a.stage == "all" else [a.stage]):
        t0 = time.time(); print(f"== {st}", flush=True)
        globals()[f"stage_{st}"](a.jobs, a)
        os.makedirs("results_v14", exist_ok=True)
        with open("results_v14/stages.log", "a", encoding="utf-8") as fh:
            fh.write(f"{st}\t{time.strftime('%Y-%m-%dT%H:%M:%S')}\telapsed {time.time() - t0:.1f}s\tjobs {a.jobs}\n")


if __name__ == "__main__":
    main()

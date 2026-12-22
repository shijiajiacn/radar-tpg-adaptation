"""v10 orchestrator: the v8 LOSO pipeline on multi-gesture streams (see 00_START_HERE_v10.md and src/streams_v10.py).

No training. For every final v8 source model (runs_v8/a_main_src: 2 backbones x 2 references x 4 test scenes x
5 seeds) and both stream regimes (short: 8-16 s segments; long: whole recordings), v10 stores the source predictions
on the streams of the test scene and reruns SHOT, TC-SHOT (results_v8/selection_tta.json) and NRC
(results_v9/selection_d.json) with exactly the configurations selected in v8 / v9, transductive + inductive.
Install into the own-data package radar_gesture_v4 (next to run_v8.py / run_v9.py). Runs -> runs_v10/, results ->
results_v10/. Every stage is resumable.
Stages: check, unit, smoke, src, tta, analysis, pack   (all = src, tta, analysis)
"""
import argparse, hashlib, itertools, json, os, shutil, subprocess, sys, time

from run_v8 import run_jobs, DATA, DATA_SHA256

PY = sys.executable
ROOT = os.path.dirname(os.path.abspath(__file__))
BACKBONES, REFS, SCENES, SEEDS = ["PN-GRU", "PCT-4D"], ["median", "tdasc"], [0, 1, 2, 3], [0, 1, 2, 3, 4]
REGIMES = ["short", "long"]
STREAMS = {r: f"data/streams_v10_{r}.npz" for r in REGIMES}
# array-content digests (src/streams_v10.content_digest) of the streams built from recordings_v5.npz, computed before
# any v10 run; the check stage refuses to continue if the server's build differs.
DIGEST = {"long": "9649c0ab8581363e8b75ca7d12743dc1935523586b6f229582ad9ea9caaf4f42",
          "short": "2b9d9b04f26f667e0e87f2344fdd0d7b5201f6f1523d8606f0c31d1bb0da3894"}
SEL = {"shot": "results_v8/selection_tta.json", "tcshot": "results_v8/selection_tta.json", "nrc": "results_v9/selection_d.json"}
MODULE = {"src.tta_v8": "src.tta_v10", "src.tcshot_v8": "src.tcshot_v10", "src.sfda_v9": "src.sfda_v10"}
V10_FILES = ["v10.py", "streams_v10.py", "tta_v10.py", "tcshot_v10.py", "sfda_v10.py", "srcpred_v10.py", "aggregate_v10.py"]


def src_run(b, r, f, s):
    return f"runs_v8/a_main_src/{b}__{r}__o{f}__s{s}"


def out_dir(regime, m, b, r, f, s):
    return f"runs_v10/{regime}/{m}/{b}__{r}__o{f}__s{s}"


def selected(m, b, r, f):
    c = json.load(open(SEL[m]))["selected"][f"{m}|{b}|{r}|{f}"]
    return MODULE[c["module"]], c["args"], c["rounds"]


def stage_check(n):
    for p in ["src/" + f for f in V10_FILES] + ["run_v8.py", "tools/build_streams_v10.py", "tools/unit_check_v10.py",
                                                  "src/tta.py", "src/tcshot.py", "src/sfda_v9.py", "src/v8.py", "src/v9.py"] + list(SEL.values()):
        if not os.path.exists(p):
            raise SystemExit(f"CHECK FAILED: {p} missing")
    h = hashlib.sha256(open(DATA, "rb").read()).hexdigest()
    if h != DATA_SHA256:
        raise SystemExit(f"CHECK FAILED: {DATA} sha256 {h}")
    miss = [src_run(*k) for k in itertools.product(BACKBONES, REFS, SCENES, SEEDS)
            if not all(os.path.exists(os.path.join(src_run(*k), x)) for x in ("best.pt", "run.json", "result.json"))]
    if miss:
        raise SystemExit(f"CHECK FAILED: v8 source runs missing, e.g. {miss[:3]}")
    for m in SEL:
        for b, r, f in itertools.product(BACKBONES, REFS, SCENES):
            selected(m, b, r, f)
    if not all(os.path.exists(p) for p in STREAMS.values()):
        subprocess.run([PY, "-I", "tools/build_streams_v10.py", "--data", DATA, "--out-dir", "data"], check=True)
    sys.path.insert(0, os.path.join(ROOT, "src"))
    import streams_v10 as SV
    got = {r: SV.content_digest(STREAMS[r]) for r in REGIMES}
    os.makedirs("results_v10", exist_ok=True)
    json.dump({"content_digest": got, "expected": DIGEST,
               "sha256": {r: hashlib.sha256(open(STREAMS[r], "rb").read()).hexdigest() for r in REGIMES}},
              open("results_v10/streams_digest.json", "w"), indent=1)
    for r in REGIMES:
        if got[r] != DIGEST[r]:
            raise SystemExit(f"CHECK FAILED: {STREAMS[r]} content digest {got[r]} != {DIGEST[r]} (do not edit the builder)")
    for f in V10_FILES:
        print(f, hashlib.md5(open("src/" + f, "rb").read()).hexdigest())
    print("CHECK V10 PASSED")


def stage_unit(n):
    subprocess.run([PY, "tools/unit_check_v10.py"], check=True)


def stage_smoke(n):
    root = "runs_v10/smoke"; shutil.rmtree(root, ignore_errors=True)
    b, r, f, s = "PN-GRU", "tdasc", 0, 0
    jobs = [(f"{root}/source", "src.srcpred_v10", ["--src", src_run(b, r, f, s), "--streams", STREAMS["short"], "--workers", "0"])]
    for m in SEL:
        module, args, _ = selected(m, b, r, f)
        jobs.append((f"{root}/{m}", module, ["--src", src_run(b, r, f, s), "--streams", STREAMS["short"], "--rounds", "1",
                                              "--inductive", "1", "--workers", "0"] + args))
    run_jobs(jobs, n)
    sys.path.insert(0, os.path.join(ROOT, "src"))
    import numpy as np
    import streams_v10 as SV
    S = SV.Streams(STREAMS["short"])
    want = set(np.flatnonzero(S.group == f).tolist())
    for out, _, _ in jobs:
        lg = open(out + "/run.log", encoding="utf-8").read()
        if "[v10] target = streams of" not in lg or not os.path.exists(out + "/v10.json"):
            raise SystemExit(f"SMOKE FAILED: streams not used in {out}")
        fn = "test_predictions.npz" if out.endswith("source") else "adapt_predictions_inductive.npz"
        z = np.load(f"{out}/{fn}", allow_pickle=False)
        if set(z["rec"].tolist()) != want or not np.allclose(z["prob"].sum(1), 1, atol=1e-3):
            raise SystemExit(f"SMOKE FAILED: wrong target streams or probabilities in {out}")
        print(out, "windows", len(z["rec"]), "streams", len(set(z["rec"].tolist())))
    shutil.rmtree(root, ignore_errors=True)
    print("SMOKE TEST V10 PASSED")


def stage_src(n):
    run_jobs([(out_dir(g, "source", b, r, f, s), "src.srcpred_v10", ["--src", src_run(b, r, f, s), "--streams", STREAMS[g]])
              for g, b, r, f, s in itertools.product(REGIMES, BACKBONES, REFS, SCENES, SEEDS)], n)


def record_none(out, src_out):
    """'No adaptation' selected in v8 / v9: the source predictions on the streams, stored in the adaptation layout."""
    import numpy as np
    if os.path.exists(out + "/result.json"):
        return
    os.makedirs(out, exist_ok=True)
    d = np.load(src_out + "/test_predictions.npz", allow_pickle=False)
    for fn in ("adapt_predictions_inductive.npz", "adapt_predictions.npz"):
        np.savez_compressed(f"{out}/{fn}", prob=d["prob"], y=d["y"], rec=d["rec"], start=d["start"])
    json.dump({"src": src_out, "rounds": 0, "no_adaptation_selected": True}, open(out + "/result.json", "w"), indent=1)


def stage_tta(n):
    jobs, zero = [], []
    for g, m, b, r, f, s in itertools.product(REGIMES, SEL, BACKBONES, REFS, SCENES, SEEDS):
        module, args, rounds = selected(m, b, r, f)
        out = out_dir(g, m, b, r, f, s)
        if rounds == 0:
            zero.append((out, out_dir(g, "source", b, r, f, s))); continue
        jobs.append((out, module, ["--src", src_run(b, r, f, s), "--streams", STREAMS[g], "--rounds", str(rounds), "--inductive", "1"] + args))
    run_jobs(jobs, n)
    for out, so in zero:
        record_none(out, so)
    print(f"{len(jobs)} adapted, {len(zero)} 'no adaptation' (selected in v8 / v9) copied from the source predictions")


def stage_analysis(n):
    subprocess.run([PY, "-m", "src.aggregate_v10"], check=True)


def stage_pack(n):
    import zipfile
    z = "v10_results.zip"
    with zipfile.ZipFile(z, "w", zipfile.ZIP_DEFLATED) as zf:
        for sub in ("runs_v10", "results_v10"):
            for root, _, files in os.walk(sub):
                for fn in files:
                    p = os.path.join(root, fn); rel = p.replace(os.sep, "/")
                    if "/smoke/" in rel:
                        continue
                    if sub == "results_v10" or fn in ("result.json", "v10.json", "run.log") or fn.endswith(".npz"):
                        zf.write(p, rel)
        if os.path.exists("CHANGES_v10.md"):
            zf.write("CHANGES_v10.md", "CHANGES_v10.md")
    print(f"packed {z}: {os.path.getsize(z) / 1e6:.1f} MB")


ORDER = ["src", "tta", "analysis"]
STAGES = ["check", "unit", "smoke"] + ORDER + ["pack"]


def main():
    ap = argparse.ArgumentParser(allow_abbrev=False)
    ap.add_argument("--stage", required=True, choices=STAGES + ["all"])
    ap.add_argument("--jobs", type=int, default=3)
    a = ap.parse_args()
    os.chdir(ROOT)
    for st in (ORDER if a.stage == "all" else [a.stage]):
        t0 = time.time(); print(f"== {st}", flush=True)
        globals()[f"stage_{st}"](a.jobs)
        os.makedirs("results_v10", exist_ok=True)
        with open("results_v10/stages.log", "a", encoding="utf-8") as fh:
            fh.write(f"{st}\t{time.strftime('%Y-%m-%dT%H:%M:%S')}\telapsed {time.time() - t0:.1f}s\tjobs {a.jobs}\n")


if __name__ == "__main__":
    main()

"""v11 orchestrator: ROID (WACV 2024) as an additional, recent test-time adaptation baseline. Install into the own-data
package radar_gesture_v4 (which holds v5-v10, runs_v8/, runs_v9/ and the Pantomime package next to it) and run there
(see 00_START_HERE_v11.md). Own-data runs -> runs_v11/, Pantomime runs -> ../radar_gesture_pantomime/runs_v11/,
results -> results_v11/. Every stage is resumable.

Own data  nested selection of ROID exactly as v8 part A / v9 part D (inner LOSO on the 3 training scenes, the v8 inner
          source models, mean transductive accuracy, 'no adaptation' is a candidate), final runs on the 80 v8 final
          source models (runs_v8/a_main_src), inductive. Compared with v8's TC-SHOT on identical windows.
Pantomime nested selection with the v9 inner source models; final runs on the v9 final source models (office, open)
          and the v9b subject-disjoint ones (industrial, restaurant), as Table "Pantomime" of the paper.

Stages: check, unit, smoke, r_select, r_main, pm_select, pm_main, analysis, pack
        (all = r_select, r_main, pm_select, pm_main, analysis)
"""
import argparse, hashlib, itertools, json, os, shutil, subprocess, sys, time

import run_v8 as V8
from run_v8 import run_jobs, a_inner_dir, a_main_dir, record_source, BACKBONES, REFS, SESSIONS, SEEDS, ROUNDS
from run_v9 import In, PM, PM_DATA, pm_inner_dir, pm_main_dir

PY = sys.executable
ROOT = os.path.dirname(os.path.abspath(__file__))
V11_FILES = ["roid_core_v11.py", "roid_v11.py", "roid_v11b.py"]
PM_DATA_SHA256 = "7e2c36071cb4854c4a4a2e3a9fb1215d7fe8012e02c4e11f72093658dbd52f83"
GRID = [["--lr", "2.5e-4"], ["--lr", "1e-3"]]          # Adam; rounds 1-3 and 'no adaptation' are selected as well
PM_FOLDS_V9B = (2, 3)
RES = os.path.join(ROOT, "results_v11")


def load(p):
    if not os.path.exists(p):
        raise SystemExit(f"missing {p}: run the previous stage first")
    return json.load(open(p))


def pm_src(b, f, s):
    """Pantomime final source model and entry module: v9 for office (0) / open (1), v9b (subject-disjoint) for 2 / 3."""
    if f in PM_FOLDS_V9B:
        return f"runs_v9b/f_main_src/{b}__median__o{f}__s{s}", "src.roid_v11b"
    return pm_main_dir(b, f, s), "src.roid_v11"


# ------------------------------------------------------------------------------------------- selection helpers
def sel_dir(tag, k, b, r, f, v):
    return f"runs_v11/{tag}_select/roid__c{k}__{b}__{r}__o{f}__v{v}"


def select_jobs(tag, refs, inner_src):
    return [(sel_dir(tag, k, b, r, f, v), "src.roid_v11", ["--src", inner_src(b, r, f, v), "--rounds", str(ROUNDS)] + g)
            for b, r, f in itertools.product(BACKBONES, refs, SESSIONS) for k, g in enumerate(GRID) for v in SESSIONS if v != f]


def finish_selection(tag, refs, out_json):
    """Mean transductive accuracy over the 3 inner validation scenes; 'none' (rounds 0) is a candidate; ties: first in
    insertion order (c0_r1, c0_r2, c0_r3, c1_r1, ..., none_r0), as v5-v9."""
    out = {}
    for b, r, f in itertools.product(BACKBONES, refs, SESSIONS):
        sc, src = {}, None
        for k in range(len(GRID)):
            rr = [json.load(open(sel_dir(tag, k, b, r, f, v) + "/result.json")) for v in SESSIONS if v != f]
            src = sum(x["source_window"]["accuracy"] for x in rr) / 3
            for j in range(len(rr[0]["transductive"])):
                sc[f"c{k}_r{j + 1}"] = sum(x["transductive"][j]["window"]["accuracy"] for x in rr) / 3
        sc["none_r0"] = src
        best = max(sc, key=sc.get)
        k, rounds = (0, 0) if best == "none_r0" else (int(best.split("_")[0][1:]), int(best.split("_")[1][1:]))
        out[f"roid|{b}|{r}|{f}"] = {"config": k, "args": GRID[k], "rounds": rounds, "inner_adapted": sc[best], "inner_source": src, "all": sc}
    os.makedirs(RES, exist_ok=True)
    json.dump({"selected": out, "grid": GRID, "rule": "mean transductive accuracy (with prior correction) on the 3 inner validation "
               "scenes treated as unlabelled targets; 'none' (rounds 0) is a candidate (as v5-v9)"}, open(out_json, "w"), indent=1)
    n0 = sum(v["rounds"] == 0 for v in out.values())
    print(f"selection written to {out_json}: {len(out)} cells, 'no adaptation' in {n0}")


def main_jobs(sel_json, refs, final_src, tag):
    sel = load(sel_json)["selected"]
    jobs, zero = [], []
    for b, r, f, s in itertools.product(BACKBONES, refs, SESSIONS, SEEDS):
        c = sel[f"roid|{b}|{r}|{f}"]
        src, module = final_src(b, r, f, s)
        j = (f"runs_v11/{tag}_main/roid__{b}__{r}__o{f}__s{s}", module, ["--src", src, "--rounds", str(c["rounds"]), "--inductive", "1"] + c["args"])
        (zero if c["rounds"] == 0 else jobs).append(j)
    return jobs, zero


# ------------------------------------------------------------------------------------------------------ stages
def stage_check(n):
    for p in ["src/" + f for f in V11_FILES] + ["src/v8.py", "src/v9.py", "src/v9b.py", "src/tta.py", "src/aggregate_v11.py",
                                                  "tools/unit_check_v11.py", "run_v8.py", "run_v9.py", "results_v8/selection_src.json"]:
        if not os.path.exists(p):
            raise SystemExit(f"CHECK FAILED: {p} missing")
    h = hashlib.sha256(open(V8.DATA, "rb").read()).hexdigest()
    if h != V8.DATA_SHA256:
        raise SystemExit(f"CHECK FAILED: {V8.DATA} sha256 {h}")
    sel = load("results_v8/selection_src.json")["selected"]
    miss = [d + "/best.pt" for b, r, f, s in itertools.product(BACKBONES, REFS, SESSIONS, SEEDS) for d in [a_main_dir(b, r, f, s)]]
    miss += [d + "/best.pt" for b, r, f, g in itertools.product(BACKBONES, REFS, SESSIONS, SESSIONS) if g != f
             for d in [a_inner_dir(b, r, sel[f"{b}|{r}|{f}"], f, g)]]
    miss += [f"runs_v8/a_main_tta/{m}__{b}__{r}__o{f}__s{s}/adapt_predictions_inductive.npz"
             for m in ("shot", "tcshot") for b, r, f, s in itertools.product(BACKBONES, REFS, SESSIONS, SEEDS)]
    miss += [f"runs_v9/d_main/{m}__{b}__{r}__o{f}__s{s}/adapt_predictions_inductive.npz"
             for m in ("nrc", "sar") for b, r, f, s in itertools.product(BACKBONES, REFS, SESSIONS, SEEDS)]
    miss = [p for p in miss if not os.path.exists(p)]
    if miss:
        raise SystemExit(f"CHECK FAILED: {len(miss)} own-data files missing, e.g. {miss[:3]}")
    with In(PM):
        h = hashlib.sha256(open(PM_DATA, "rb").read()).hexdigest()
        if h != PM_DATA_SHA256:
            raise SystemExit(f"CHECK FAILED: {PM}/{PM_DATA} sha256 {h}")
        psel = load("results_v9/selection_src.json")["selected"]
        pm = [d + "/best.pt" for b, f, g in itertools.product(BACKBONES, SESSIONS, SESSIONS) if g != f
              for d in [pm_inner_dir(b, psel[f"{b}|median|{f}"], f, g)]]
        pm += [pm_src(b, f, s)[0] + "/best.pt" for b, f, s in itertools.product(BACKBONES, SESSIONS, SEEDS)]
        for m in ("source", "shot", "tcshot", "sar"):
            for b, f, s in itertools.product(BACKBONES, SESSIONS, SEEDS):
                ver = "v9b" if f in PM_FOLDS_V9B else "v9"
                pm.append(f"runs_{ver}/f_main_src/{b}__median__o{f}__s{s}/test_predictions.npz" if m == "source"
                          else f"runs_{ver}/f_main/{m}__{b}__median__o{f}__s{s}/adapt_predictions_inductive.npz")
        pm = [p for p in pm if not os.path.exists(p)]
        if pm:
            raise SystemExit(f"CHECK FAILED: {len(pm)} Pantomime files missing, e.g. {pm[:3]}")
        for p in ("src/v8.py", "src/v9.py", "src/v9b.py", "src/tta.py"):
            if not os.path.exists(p):
                raise SystemExit(f"CHECK FAILED: {PM}/{p} missing")
    for f in V11_FILES:                                   # the Pantomime package gets the same v11 files
        shutil.copy2(os.path.join(ROOT, "src", f), os.path.join(PM, "src", f))
    for f in V11_FILES + ["aggregate_v11.py"]:
        print(f, hashlib.md5(open(os.path.join(ROOT, "src", f), "rb").read()).hexdigest())
    import torch
    print("cuda:", torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else "")
    print("CHECK V11 PASSED")


def stage_unit(n):
    subprocess.run([PY, "tools/unit_check_v11.py"], check=True)
    with In(PM):
        subprocess.run([PY, os.path.join(ROOT, "tools/unit_check_v11.py"), "--pantomime"], check=True)


def smoke_verify(out, ref_npz):
    import numpy as np
    r = json.load(open(out + "/result.json"))
    files = ["adapt_predictions.npz", "adapt_predictions_nopc.npz", "adapt_predictions_inductive.npz", "adapt_predictions_inductive_nopc.npz"]
    Z = {f: np.load(f"{out}/{f}", allow_pickle=False) for f in files}
    q = np.load(ref_npz, allow_pickle=False)
    for f, z in Z.items():
        assert np.isfinite(z["prob"]).all() and np.allclose(z["prob"].sum(1), 1, atol=1e-3), f"{out}/{f}: bad probabilities"
        for k in ("y", "rec", "start"):
            assert np.array_equal(z[k], q[k]), f"{out}/{f}: windows differ from {ref_npz}"
    assert not np.allclose(Z["adapt_predictions_inductive.npz"]["prob"], Z["adapt_predictions_inductive_nopc.npz"]["prob"]), "prior correction had no effect"
    assert all(s["n_kept"] > 0 for s in r["transductive"]), "no sample kept"
    print(f"{out}: windows {len(q['y'])} identical to the reference, source {r['source_window']['accuracy']:.4f}, "
          f"transductive {r['transductive'][-1]['window']['accuracy']:.4f} (no PC {r['transductive'][-1]['window_nopc']['accuracy']:.4f}), "
          f"inductive {r['inductive'][-1]['window']['accuracy']:.4f}, kept {r['transductive'][-1]['n_kept']}/{r['transductive'][-1]['n_target']}")


def stage_smoke(n):
    root = "runs_v11/smoke"; shutil.rmtree(root, ignore_errors=True)
    cases = [("PN-GRU", "tdasc", 0), ("PCT-4D", "median", 1)]
    run_jobs([(f"{root}/{b}_{r}", "src.roid_v11", ["--src", a_main_dir(b, r, f, 0), "--rounds", "1", "--inductive", "1", "--workers", "0", "--lr", "1e-3"])
              for b, r, f in cases], n)
    for b, r, f in cases:
        smoke_verify(f"{root}/{b}_{r}", f"runs_v8/a_main_tta/tcshot__{b}__{r}__o{f}__s0/adapt_predictions_inductive.npz")
    with In(PM):
        run_jobs([(f"{root}/pm_{b}", pm_src(b, 3, 0)[1], ["--src", pm_src(b, 3, 0)[0], "--rounds", "1", "--inductive", "1", "--workers", "0", "--lr", "1e-3"])
                  for b in BACKBONES], n)
        for b in BACKBONES:
            lg = open(f"{root}/pm_{b}/run.log", encoding="utf-8").read()
            smoke_verify(f"{root}/pm_{b}", f"runs_v9b/f_main/tcshot__{b}__median__o3__s0/adapt_predictions_inductive.npz")
            assert "Traceback" not in lg
    print("SMOKE TEST V11 PASSED")


def stage_r_select(n):
    sel = load("results_v8/selection_src.json")["selected"]
    run_jobs(select_jobs("r", REFS, lambda b, r, f, v: a_inner_dir(b, r, sel[f"{b}|{r}|{f}"], f, v)), n)
    finish_selection("r", REFS, os.path.join(RES, "selection_roid.json"))


def stage_r_main(n):
    jobs, zero = main_jobs(os.path.join(RES, "selection_roid.json"), REFS, lambda b, r, f, s: (a_main_dir(b, r, f, s), "src.roid_v11"), "r")
    run_jobs(jobs, n)
    for out, _, argv in zero:
        record_source(out, argv[1])
    print(f"{len(jobs)} adapted, {len(zero)} 'no adaptation' recorded from the source runs")


def stage_pm_select(n):
    with In(PM):
        sel = load("results_v9/selection_src.json")["selected"]
        run_jobs(select_jobs("pm", ["median"], lambda b, r, f, v: pm_inner_dir(b, sel[f"{b}|median|{f}"], f, v)), n)
        finish_selection("pm", ["median"], os.path.join(RES, "selection_roid_pm.json"))


def stage_pm_main(n):
    with In(PM):
        jobs, zero = main_jobs(os.path.join(RES, "selection_roid_pm.json"), ["median"], lambda b, r, f, s: pm_src(b, f, s), "pm")
        run_jobs(jobs, n)
        for out, _, argv in zero:
            record_source(out, argv[1])
        print(f"{len(jobs)} adapted, {len(zero)} 'no adaptation' recorded from the source runs")


def stage_analysis(n):
    subprocess.run([PY, "-m", "src.aggregate_v11", "--pm", PM], check=True)


def stage_pack(n):
    import zipfile
    z = "v11_results.zip"
    with zipfile.ZipFile(z, "w", zipfile.ZIP_DEFLATED) as zf:
        for base, arc in ((ROOT, "own"), (PM, "pantomime")):
            for root, _, files in os.walk(os.path.join(base, "runs_v11")):
                for fn in files:
                    p = os.path.join(root, fn); rel = os.path.relpath(p, base).replace(os.sep, "/")
                    if "/smoke/" in rel:
                        continue
                    if fn in ("result.json", "run.log") or (fn.endswith(".npz") and "_main/" in rel):
                        zf.write(p, f"{arc}/{rel}")
        for root, _, files in os.walk(RES):
            for fn in files:
                p = os.path.join(root, fn); zf.write(p, os.path.relpath(p, ROOT).replace(os.sep, "/"))
        if os.path.exists(os.path.join(ROOT, "CHANGES_v11.md")):
            zf.write(os.path.join(ROOT, "CHANGES_v11.md"), "CHANGES_v11.md")
    print(f"packed {z}: {os.path.getsize(z) / 1e6:.1f} MB")


ORDER = ["r_select", "r_main", "pm_select", "pm_main", "analysis"]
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
        os.makedirs(RES, exist_ok=True)
        with open(os.path.join(RES, "stages.log"), "a", encoding="utf-8") as fh:
            fh.write(f"{st}\t{time.strftime('%Y-%m-%dT%H:%M:%S')}\telapsed {time.time() - t0:.1f}s\tjobs {a.jobs}\n")


if __name__ == "__main__":
    main()

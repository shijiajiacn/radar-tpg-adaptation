"""v12 orchestrator: learning-rate sensitivity of TC-SHOT, SHOT, TENT and SAR (symmetric to v11b for ROID).
Install into radar_gesture_v4 (which holds v8-v11b and their runs) and run there (see 00_START_HERE_v12.md).
Nothing existing is changed or re-run; v12 only ADDS runs under runs_v12/ (own) and ../radar_gesture_pantomime/runs_v12/.

Why: the largest learning rate of the fixed grids was often selected, not only for ROID (v11) but also for TC-SHOT
(14/16 own-data LOSO cells), SHOT (6/16), TENT (10/13 adapted cells) and SAR (6/8). v11b extended the grid of ROID only.
v12 appends two larger learning rates to the grid of each of these four methods and repeats the identical nested
selection over the union grid (old configurations keep their indices c0..; new ones are appended, so ties still go to
the old ones; 'no adaptation' stays a candidate). Old selection runs are reused (runs_v8/a_select_tta,
runs_v9/d_select; Pantomime runs_v9/f_select) and must reproduce the old selection files exactly.
Final runs: a cell whose union-grid choice equals its old choice reuses the old final runs; otherwise its seeds are run
into runs_v12/{r,pm}_main/. Engines, source models, windows, smoothing and evaluation are unchanged.

Stages: check, smoke, r_select, r_main, pm_select, pm_main, analysis, pack   (all = r_select ... analysis)
"""
import argparse, hashlib, itertools, json, os, shutil, subprocess, sys, time

import run_v8 as V8
from run_v8 import run_jobs, a_inner_dir, a_main_dir, record_source, BACKBONES, REFS, SESSIONS, SEEDS, ROUNDS
from run_v9 import In, PM, SFDA, TTA_V9, pm_inner_dir, pm_main_dir
from run_v9b import MODULE as V9B_MODULE, src_dir as v9b_src_dir

PY = sys.executable
ROOT = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(ROOT, "results_v12")
METHODS = ["shot", "tcshot", "tent", "sar"]
PM_FOLDS_V9B = (2, 3)


def new_configs(m):
    """Two larger learning rates per method, appended after the old grid."""
    if m == "shot":
        return [["--method", "shot", "--lr", lr] for lr in ("0.001", "0.003")]
    if m == "tcshot":
        return [["--method", "tcshot", "--h", str(h), "--filter", "1", "--lr", lr] for h in (1, 2) for lr in ("0.001", "0.003")]
    if m == "tent":
        return [["--method", "tent", "--lr", lr] for lr in ("0.003", "0.01")]
    if m == "sar":
        return [["--method", "sar", "--lr", lr] for lr in ("0.004", "0.01")]
    raise KeyError(m)


def spec(part, m):
    """part 'r' = own data (v8 TTA / v9 part D), 'pm' = Pantomime (v9 part F, v9b for folds 2 / 3)."""
    if part == "r":
        if m == "sar":
            module, old = SFDA["sar"]
            return dict(module=module, old=old, refs=REFS, old_json="results_v9/selection_d.json",
                        old_sel=lambda k, b, r, f, v: f"runs_v9/d_select/sar__c{k}__{b}__{r}__o{f}__v{v}",
                        old_main=lambda b, r, f, s: f"runs_v9/d_main/sar__{b}__{r}__o{f}__s{s}")
        module, old = V8.TTA[m]
        return dict(module=module, old=old, refs=REFS, old_json="results_v8/selection_tta.json",
                    old_sel=lambda k, b, r, f, v: V8.tta_sel_dir(m, k, b, r, f, v),
                    old_main=lambda b, r, f, s: f"runs_v8/a_main_tta/{m}__{b}__{r}__o{f}__s{s}")
    module, old = (SFDA["sar"] if m == "sar" else TTA_V9[m])
    return dict(module=module, old=old, refs=["median"], old_json="results_v9/selection_tta.json",
                old_sel=lambda k, b, r, f, v: f"runs_v9/f_select/{m}__c{k}__{b}__{r}__o{f}__v{v}",
                old_main=lambda b, r, f, s: f"runs_{'v9b' if f in PM_FOLDS_V9B else 'v9'}/f_main/{m}__{b}__{r}__o{f}__s{s}")


def sel_dir(part, m, k, b, r, f, v):
    S = spec(part, m); n_old = len(S["old"])
    return S["old_sel"](k, b, r, f, v) if k < n_old else f"runs_v12/{part}_select/{m}__c{k}__{b}__{r}__o{f}__v{v}"


def grid(part, m):
    return spec(part, m)["old"] + new_configs(m)


def select_jobs(part, inner_src):
    jobs = []
    for m in METHODS:
        S = spec(part, m)
        for b, r, f in itertools.product(BACKBONES, S["refs"], SESSIONS):
            for k in range(len(S["old"]), len(grid(part, m))):
                for v in SESSIONS:
                    if v != f:
                        jobs.append((sel_dir(part, m, k, b, r, f, v), S["module"], ["--src", inner_src(b, r, f, v), "--rounds", str(ROUNDS)] + grid(part, m)[k]))
    return jobs


def lr_of(args):
    return float(args[args.index("--lr") + 1])


def finish_selection(part, out_json):
    out = {}
    for m in METHODS:
        S = spec(part, m); G = grid(part, m)
        old = json.load(open(S["old_json"]))["selected"]
        for b, r, f in itertools.product(BACKBONES, S["refs"], SESSIONS):
            sc, src = {}, None
            for k in range(len(G)):
                rr = [json.load(open(sel_dir(part, m, k, b, r, f, v) + "/result.json")) for v in SESSIONS if v != f]
                assert all(abs(x["lr"] - lr_of(G[k])) < 1e-12 and x["rounds"] == ROUNDS for x in rr), (part, m, k, b, r, f)
                src = sum(x["source_window"]["accuracy"] for x in rr) / 3
                for j in range(len(rr[0]["transductive"])):
                    sc[f"c{k}_r{j + 1}"] = sum(x["transductive"][j]["window"]["accuracy"] for x in rr) / 3
            sc["none_r0"] = src
            best = max(sc, key=sc.get)                       # ties: first in insertion order (old configurations first)
            k, rounds = (0, 0) if best == "none_r0" else (int(best.split("_")[0][1:]), int(best.split("_")[1][1:]))
            o = old[f"{m}|{b}|{r}|{f}"]
            for key, val in o["all"].items():                # old candidates must be reproduced from the same files
                assert abs(val - sc[key]) < 1e-12, (part, m, b, r, f, key)
            same = (rounds == 0 and o["rounds"] == 0) or (rounds > 0 and rounds == o["rounds"] and G[k] == o["args"])
            out[f"{m}|{b}|{r}|{f}"] = {"module": S["module"], "config": k, "args": G[k], "rounds": rounds, "inner_adapted": sc[best],
                                       "inner_source": src, "reuse_old": bool(same), "new_config": k >= len(S["old"]),
                                       "old_choice": "none" if o["rounds"] == 0 else f"{' '.join(o['args'][2:])} r{o['rounds']}", "all": sc}
    os.makedirs(os.path.dirname(out_json), exist_ok=True)
    json.dump({"selected": out, "grids": {m: grid(part, m) for m in METHODS},
               "rule": "as v8/v9: mean transductive accuracy on the 3 inner validation scenes; 'none' (rounds 0) is a candidate; "
                       "ties: first in order (old configurations first, then the appended ones, none_r0 last)"}, open(out_json, "w"), indent=1)
    for m in METHODS:
        v = [x for kk, x in out.items() if kk.startswith(m + "|")]
        print(f"{part} {m}: {len(v)} cells, new configuration chosen in {sum(x['new_config'] and x['rounds'] > 0 for x in v)}, "
              f"'no adaptation' in {sum(x['rounds'] == 0 for x in v)}, unchanged in {sum(x['reuse_old'] for x in v)}")


def main_jobs(part, sel_json, final_src):
    sel = json.load(open(sel_json))["selected"]
    jobs, zero = [], []
    for m in METHODS:
        for b, r, f, s in itertools.product(BACKBONES, spec(part, m)["refs"], SESSIONS, SEEDS):
            c = sel[f"{m}|{b}|{r}|{f}"]
            if c["reuse_old"]:
                continue
            src, module = final_src(c["module"], b, r, f, s)
            j = (f"runs_v12/{part}_main/{m}__{b}__{r}__o{f}__s{s}", module, ["--src", src, "--rounds", str(c["rounds"]), "--inductive", "1"] + c["args"])
            (zero if c["rounds"] == 0 else jobs).append(j)
    return jobs, zero


def own_final(module, b, r, f, s):
    return a_main_dir(b, r, f, s), module


def pm_final(module, b, r, f, s):
    if f in PM_FOLDS_V9B:
        return v9b_src_dir(b, f, s), V9B_MODULE[module]
    return pm_main_dir(b, f, s), module


def md5(p):
    return hashlib.md5(open(p, "rb").read()).hexdigest()


# ------------------------------------------------------------------------------------------------------ stages
def check_part(part):
    miss = []
    for m in METHODS:
        S = spec(part, m)
        if not os.path.exists(S["old_json"]):
            raise SystemExit(f"CHECK FAILED: {os.getcwd()}/{S['old_json']} missing")
        for b, r, f in itertools.product(BACKBONES, S["refs"], SESSIONS):
            miss += [S["old_sel"](k, b, r, f, v) + "/result.json" for k in range(len(S["old"])) for v in SESSIONS if v != f]
            miss += [S["old_main"](b, r, f, s) + "/adapt_predictions_inductive.npz" for s in SEEDS]
    return [os.path.join(os.getcwd(), p) for p in miss if not os.path.exists(p)]


def stage_check(n):
    for p in ["src/aggregate_v12.py", "src/aggregate_v11.py", "src/aggregate_v11b.py", "results_v11b/selection_roid_ext.json",
              "results_v11b/selection_roid_ext_pm.json", "results_v8/selection_src.json", "run_v9b.py"]:
        if not os.path.exists(p):
            raise SystemExit(f"CHECK FAILED: {p} missing")
    miss = check_part("r")
    with In(PM):
        if not os.path.exists("results_v9/selection_src.json"):
            raise SystemExit("CHECK FAILED: Pantomime results_v9/selection_src.json missing")
        miss += check_part("pm")
        pm_md5 = {p: md5(p) for p in ("src/tta_v9.py", "src/tcshot_v9.py", "src/sfda_v9.py", "src/tta_v9b.py", "src/tcshot_v9b.py", "src/sfda_v9b.py")}
    if miss:
        raise SystemExit(f"CHECK FAILED: {len(miss)} files missing, e.g. {miss[:3]}")
    for p in ("src/tta_v8.py", "src/tcshot_v8.py", "src/sfda_v9.py", "src/aggregate_v12.py"):
        print(p, md5(p))
    for p, h in pm_md5.items():
        print("pantomime/" + p, h)
    import torch
    print("cuda:", torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else "")
    print("CHECK V12 PASSED")


def smoke_verify(out, ref_npz):
    import numpy as np
    r = json.load(open(out + "/result.json"))
    q = np.load(ref_npz, allow_pickle=False)
    for fn in ("adapt_predictions.npz", "adapt_predictions_inductive.npz"):
        z = np.load(f"{out}/{fn}", allow_pickle=False)
        assert np.isfinite(z["prob"]).all() and np.allclose(z["prob"].sum(1), 1, atol=1e-3), f"{out}/{fn}: bad probabilities"
        for k in ("y", "rec", "start"):
            assert np.array_equal(z[k], q[k]), f"{out}/{fn}: windows differ from {ref_npz}"
    print(f"{out}: windows {len(q['y'])} identical to the reference, source {r['source_window']['accuracy']:.4f}, "
          f"transductive {r['transductive'][-1]['window']['accuracy']:.4f}, inductive {r['inductive'][-1]['window']['accuracy']:.4f}")


def stage_smoke(n):
    """The largest new learning rate of every method, 3 rounds, on one own-data and one Pantomime (v9b fold) cell."""
    root = "runs_v12/smoke"; shutil.rmtree(root, ignore_errors=True)
    jobs = []
    for i, m in enumerate(METHODS):
        b, r, f = (BACKBONES[i % 2], REFS[i // 2 % 2], i % 4)
        S = spec("r", m)
        jobs.append((f"{root}/{m}_{b}_{r}", S["module"], ["--src", a_main_dir(b, r, f, 0), "--rounds", "3", "--inductive", "1", "--workers", "0"] + new_configs(m)[-1]))
    run_jobs(jobs, n)
    for i, m in enumerate(METHODS):
        b, r, f = (BACKBONES[i % 2], REFS[i // 2 % 2], i % 4)
        smoke_verify(f"{root}/{m}_{b}_{r}", f"runs_v8/a_main_tta/tcshot__{b}__{r}__o{f}__s0/adapt_predictions_inductive.npz")
    with In(PM):
        jobs = []
        for i, m in enumerate(METHODS):
            b = BACKBONES[i % 2]; src, module = pm_final(spec("pm", m)["module"], b, "median", 3, 0)
            jobs.append((f"{root}/pm_{m}_{b}", module, ["--src", src, "--rounds", "3", "--inductive", "1", "--workers", "0"] + new_configs(m)[-1]))
        run_jobs(jobs, n)
        for i, m in enumerate(METHODS):
            b = BACKBONES[i % 2]
            smoke_verify(f"{root}/pm_{m}_{b}", f"runs_v9b/f_main/tcshot__{b}__median__o3__s0/adapt_predictions_inductive.npz")
    print("SMOKE TEST V12 PASSED")


def stage_r_select(n):
    sel = json.load(open("results_v8/selection_src.json"))["selected"]
    run_jobs(select_jobs("r", lambda b, r, f, v: a_inner_dir(b, r, sel[f"{b}|{r}|{f}"], f, v)), n)
    finish_selection("r", os.path.join(RES, "selection_v12.json"))


def stage_r_main(n):
    jobs, zero = main_jobs("r", os.path.join(RES, "selection_v12.json"), own_final)
    run_jobs(jobs, n)
    for out, _, argv in zero:
        record_source(out, argv[1])
    print(f"{len(jobs)} adapted, {len(zero)} 'no adaptation' recorded; other cells reuse the v8 / v9 final runs")


def stage_pm_select(n):
    with In(PM):
        sel = json.load(open("results_v9/selection_src.json"))["selected"]
        run_jobs(select_jobs("pm", lambda b, r, f, v: pm_inner_dir(b, sel[f"{b}|median|{f}"], f, v)), n)
        finish_selection("pm", os.path.join(RES, "selection_v12_pm.json"))


def stage_pm_main(n):
    with In(PM):
        jobs, zero = main_jobs("pm", os.path.join(RES, "selection_v12_pm.json"), pm_final)
        run_jobs(jobs, n)
        for out, _, argv in zero:
            record_source(out, argv[1])
        print(f"{len(jobs)} adapted, {len(zero)} 'no adaptation' recorded; other cells reuse the v9 / v9b final runs")


def stage_analysis(n):
    subprocess.run([PY, "-m", "src.aggregate_v12", "--pm", PM], check=True)


def stage_pack(n):
    import zipfile
    z = "v12_results.zip"
    with zipfile.ZipFile(z, "w", zipfile.ZIP_DEFLATED) as zf:
        for base, arc in ((ROOT, "own"), (PM, "pantomime")):
            for root, _, files in os.walk(os.path.join(base, "runs_v12")):
                for fn in files:
                    p = os.path.join(root, fn); rel = os.path.relpath(p, base).replace(os.sep, "/")
                    if "/smoke/" in rel:
                        continue
                    if fn in ("result.json", "run.log") or (fn.endswith(".npz") and "_main/" in rel):
                        zf.write(p, f"{arc}/{rel}")
        for root, _, files in os.walk(RES):
            for fn in files:
                p = os.path.join(root, fn); zf.write(p, os.path.relpath(p, ROOT).replace(os.sep, "/"))
        if os.path.exists(os.path.join(ROOT, "CHANGES_v12.md")):
            zf.write(os.path.join(ROOT, "CHANGES_v12.md"), "CHANGES_v12.md")
    print(f"packed {z}: {os.path.getsize(z) / 1e6:.1f} MB")


ORDER = ["r_select", "r_main", "pm_select", "pm_main", "analysis"]
STAGES = ["check", "smoke"] + ORDER + ["pack"]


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

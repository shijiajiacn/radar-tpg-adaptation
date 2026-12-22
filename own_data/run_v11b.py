"""v11b orchestrator: learning-rate sensitivity of the ROID baseline (v11). Install into radar_gesture_v4 next to the
v11 files and run there (see 00_START_HERE_v11b.md). Nothing of v11 is changed or re-run; v11b only ADDS runs.

Why: in v11 the largest learning rate of the grid (1e-3) was selected in 13 of the 14 adapted own-data cells and the
inner validation accuracy rose with the learning rate, so ROID may have been under-tuned. v11b adds lr 4e-3 (c2) and
1e-2 (c3), rounds 1-3, and repeats the identical nested selection over the UNION grid
{2.5e-4, 1e-3, 4e-3, 1e-2} x rounds {1, 2, 3} + 'no adaptation' (ties: first in order c0_r1 ... c3_r3, none_r0).
c0 / c1 selection runs are taken from v11 (runs_v11/{r,pm}_select, same files, not re-run).
Final runs: a cell whose union-grid choice equals its v11 choice reuses the v11 final runs (same source models, same
arguments); otherwise its 5 seeds are run into runs_v11/{r,pm}_main_ext/.

Stages: check, smoke, r_select, r_main, pm_select, pm_main, analysis, pack
        (all = r_select, r_main, pm_select, pm_main, analysis)
"""
import argparse, hashlib, itertools, json, os, shutil, subprocess, sys, time

import run_v11 as V11
from run_v11 import load, pm_src, sel_dir, smoke_verify
from run_v8 import run_jobs, a_inner_dir, a_main_dir, record_source, BACKBONES, REFS, SESSIONS, SEEDS, ROUNDS
from run_v9 import In, PM, pm_inner_dir

PY = sys.executable
ROOT = os.path.dirname(os.path.abspath(__file__))
GRID = [["--lr", "2.5e-4"], ["--lr", "1e-3"], ["--lr", "4e-3"], ["--lr", "1e-2"]]   # c0, c1 from v11; c2, c3 new
NEW = (2, 3)
RES = os.path.join(ROOT, "results_v11b")
V11_MD5 = {"src/roid_core_v11.py": "3af0a05989a39f7eeeccb63e9ffc1ab4",
           "src/roid_v11.py": "ea94f6f8613e9f8562fbf986f7bb1cbf",      # v11 file incl. the cuDNN fix recorded in CHANGES_v11.md
           "src/roid_v11b.py": "f77bbf569127538584f98c274f341d76",
           "src/aggregate_v11.py": "f8f6576309fe3b08d96d5ba67df11367"}


def md5(p):
    return hashlib.md5(open(p, "rb").read()).hexdigest()


def select_jobs(tag, refs, inner_src):
    return [(sel_dir(tag, k, b, r, f, v), "src.roid_v11", ["--src", inner_src(b, r, f, v), "--rounds", str(ROUNDS)] + GRID[k])
            for b, r, f in itertools.product(BACKBONES, refs, SESSIONS) for k in NEW for v in SESSIONS if v != f]


def finish_selection(tag, refs, v11_json, out_json):
    """Identical rule to v11 (run_v11.finish_selection), over the union grid."""
    old = load(v11_json)["selected"]
    out = {}
    for b, r, f in itertools.product(BACKBONES, refs, SESSIONS):
        sc, src = {}, None
        for k in range(len(GRID)):
            rr = [json.load(open(sel_dir(tag, k, b, r, f, v) + "/result.json")) for v in SESSIONS if v != f]
            assert all(x["lr"] == float(GRID[k][1]) and x["rounds"] == ROUNDS for x in rr), (tag, k, b, r, f)
            src = sum(x["source_window"]["accuracy"] for x in rr) / 3
            for j in range(len(rr[0]["transductive"])):
                sc[f"c{k}_r{j + 1}"] = sum(x["transductive"][j]["window"]["accuracy"] for x in rr) / 3
        sc["none_r0"] = src
        best = max(sc, key=sc.get)
        k, rounds = (0, 0) if best == "none_r0" else (int(best.split("_")[0][1:]), int(best.split("_")[1][1:]))
        o = old[f"roid|{b}|{r}|{f}"]
        same = (rounds == 0 and o["rounds"] == 0) or (rounds > 0 and rounds == o["rounds"] and GRID[k] == o["args"])
        for key in o["all"]:                       # the v11 candidates must be reproduced exactly from the same files
            assert abs(o["all"][key] - sc[key]) < 1e-12, (b, r, f, key)
        out[f"roid|{b}|{r}|{f}"] = {"config": k, "args": GRID[k], "rounds": rounds, "inner_adapted": sc[best], "inner_source": src,
                                    "reuse_v11": bool(same), "v11_choice": "none" if o["rounds"] == 0 else f"lr {o['args'][1]} r{o['rounds']}",
                                    "all": sc}
    os.makedirs(RES, exist_ok=True)
    json.dump({"selected": out, "grid": GRID, "rule": "as v11: mean transductive accuracy (with prior correction) on the 3 inner "
               "validation scenes; 'none' (rounds 0) is a candidate; ties: first in order c0_r1..c3_r3, none_r0"}, open(out_json, "w"), indent=1)
    n0 = sum(v["rounds"] == 0 for v in out.values()); nr = sum(v["reuse_v11"] for v in out.values())
    print(f"selection written to {out_json}: {len(out)} cells, 'no adaptation' in {n0}, unchanged from v11 in {nr}")


def main_jobs(sel_json, refs, final_src, tag):
    sel = load(sel_json)["selected"]
    jobs, zero = [], []
    for b, r, f, s in itertools.product(BACKBONES, refs, SESSIONS, SEEDS):
        c = sel[f"roid|{b}|{r}|{f}"]
        if c["reuse_v11"]:
            continue
        src, module = final_src(b, r, f, s)
        j = (f"runs_v11/{tag}_main_ext/roid__{b}__{r}__o{f}__s{s}", module, ["--src", src, "--rounds", str(c["rounds"]), "--inductive", "1"] + c["args"])
        (zero if c["rounds"] == 0 else jobs).append(j)
    return jobs, zero


# ------------------------------------------------------------------------------------------------------ stages
def stage_check(n):
    for p in ["run_v11.py", "src/aggregate_v11b.py", "results_v11/selection_roid.json", "results_v11/selection_roid_pm.json"]:
        if not os.path.exists(p):
            raise SystemExit(f"CHECK FAILED: {p} missing")
    for p, h in V11_MD5.items():
        if md5(p) != h:
            raise SystemExit(f"CHECK FAILED: {p} md5 {md5(p)} != {h} (v11 files must be the ones that produced v11)")
    sel = load("results_v11/selection_roid.json")["selected"]
    miss = [sel_dir("r", k, b, r, f, v) + "/result.json" for b, r, f in itertools.product(BACKBONES, REFS, SESSIONS)
            for k in (0, 1) for v in SESSIONS if v != f]
    miss += [f"runs_v11/r_main/roid__{b}__{r}__o{f}__s{s}/result.json" for b, r, f, s in itertools.product(BACKBONES, REFS, SESSIONS, SEEDS)]
    with In(PM):
        miss += [os.path.join(PM, sel_dir("pm", k, b, "median", f, v) + "/result.json") for b, f in itertools.product(BACKBONES, SESSIONS)
                 for k in (0, 1) for v in SESSIONS if v != f]
        miss += [os.path.join(PM, f"runs_v11/pm_main/roid__{b}__median__o{f}__s{s}/result.json") for b, f, s in itertools.product(BACKBONES, SESSIONS, SEEDS)]
        for p in V11_MD5:
            if p != "src/aggregate_v11.py" and md5(p) != V11_MD5[p]:
                raise SystemExit(f"CHECK FAILED: {PM}/{p} md5 {md5(p)}")
    miss = [p for p in miss if not os.path.exists(p)]
    if miss:
        raise SystemExit(f"CHECK FAILED: {len(miss)} v11 files missing, e.g. {miss[:3]}")
    print("aggregate_v11b.py", md5("src/aggregate_v11b.py"))
    import torch
    print("cuda:", torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else "")
    print("CHECK V11B PASSED")


def stage_smoke(n):
    """The largest new learning rate on both backbones (PN-GRU runs the cuDNN-off path), own data and Pantomime."""
    root = "runs_v11/smoke_v11b"; shutil.rmtree(root, ignore_errors=True)
    cases = [("PN-GRU", "tdasc", 0), ("PCT-4D", "median", 1)]
    run_jobs([(f"{root}/{b}_{r}", "src.roid_v11", ["--src", a_main_dir(b, r, f, 0), "--rounds", "3", "--inductive", "1", "--workers", "0", "--lr", "1e-2"])
              for b, r, f in cases], n)
    for b, r, f in cases:
        smoke_verify(f"{root}/{b}_{r}", f"runs_v8/a_main_tta/tcshot__{b}__{r}__o{f}__s0/adapt_predictions_inductive.npz")
    with In(PM):
        run_jobs([(f"{root}/pm_{b}", pm_src(b, 3, 0)[1], ["--src", pm_src(b, 3, 0)[0], "--rounds", "3", "--inductive", "1", "--workers", "0", "--lr", "1e-2"])
                  for b in BACKBONES], n)
        for b in BACKBONES:
            smoke_verify(f"{root}/pm_{b}", f"runs_v9b/f_main/tcshot__{b}__median__o3__s0/adapt_predictions_inductive.npz")
    print("SMOKE TEST V11B PASSED")


def stage_r_select(n):
    sel = load("results_v8/selection_src.json")["selected"]
    run_jobs(select_jobs("r", REFS, lambda b, r, f, v: a_inner_dir(b, r, sel[f"{b}|{r}|{f}"], f, v)), n)
    finish_selection("r", REFS, "results_v11/selection_roid.json", os.path.join(RES, "selection_roid_ext.json"))


def stage_r_main(n):
    jobs, zero = main_jobs(os.path.join(RES, "selection_roid_ext.json"), REFS, lambda b, r, f, s: (a_main_dir(b, r, f, s), "src.roid_v11"), "r")
    run_jobs(jobs, n)
    for out, _, argv in zero:
        record_source(out, argv[1])
    print(f"{len(jobs)} adapted, {len(zero)} 'no adaptation' recorded; other cells reuse runs_v11/r_main")


def stage_pm_select(n):
    with In(PM):
        sel = load("results_v9/selection_src.json")["selected"]
        run_jobs(select_jobs("pm", ["median"], lambda b, r, f, v: pm_inner_dir(b, sel[f"{b}|median|{f}"], f, v)), n)
        finish_selection("pm", ["median"], os.path.join(V11.RES, "selection_roid_pm.json"), os.path.join(RES, "selection_roid_ext_pm.json"))


def stage_pm_main(n):
    with In(PM):
        jobs, zero = main_jobs(os.path.join(RES, "selection_roid_ext_pm.json"), ["median"], lambda b, r, f, s: pm_src(b, f, s), "pm")
        run_jobs(jobs, n)
        for out, _, argv in zero:
            record_source(out, argv[1])
        print(f"{len(jobs)} adapted, {len(zero)} 'no adaptation' recorded; other cells reuse runs_v11/pm_main")


def stage_analysis(n):
    subprocess.run([PY, "-m", "src.aggregate_v11b", "--pm", PM], check=True)


def stage_pack(n):
    import zipfile
    z = "v11b_results.zip"
    with zipfile.ZipFile(z, "w", zipfile.ZIP_DEFLATED) as zf:
        for base, arc in ((ROOT, "own"), (PM, "pantomime")):
            for root, _, files in os.walk(os.path.join(base, "runs_v11")):
                for fn in files:
                    p = os.path.join(root, fn); rel = os.path.relpath(p, base).replace(os.sep, "/")
                    new_sel = "_select/" in rel and any(f"/roid__c{k}__" in rel for k in NEW)
                    if not (new_sel or "_main_ext/" in rel):
                        continue
                    if fn in ("result.json", "run.log") or (fn.endswith(".npz") and "_main_ext/" in rel):
                        zf.write(p, f"{arc}/{rel}")
        for root, _, files in os.walk(RES):
            for fn in files:
                p = os.path.join(root, fn); zf.write(p, os.path.relpath(p, ROOT).replace(os.sep, "/"))
        if os.path.exists(os.path.join(ROOT, "CHANGES_v11b.md")):
            zf.write(os.path.join(ROOT, "CHANGES_v11b.md"), "CHANGES_v11b.md")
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

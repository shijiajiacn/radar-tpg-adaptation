"""v9b orchestrator: subject-disjoint re-run of the two Pantomime folds whose test users also appear in training.

In v9 (part F), users 1002 and 1009 recorded in both supp_exp/industrial and supp_exp/restaurant, so with
industrial (or restaurant) held out the source model had trained on the same two people in the other environment.
v9b retrains the final source models for outer = industrial (2) and restaurant (3) without any recording of a user who
appears in the test environment (--disjoint-users 1; test sets unchanged), then reruns every adaptation method on them
with the configurations already selected in v9 (results_v9/selection_tta.json; the nested selection splits for these
two folds are subject-disjoint, which the unit stage verifies). Folds office (0) and open (1) are already subject-
disjoint and are taken unchanged from v9.

Install into the own-data package radar_gesture_v4 (next to run_v9.py); Pantomime runs go to
../radar_gesture_pantomime/runs_v9b/, results to results_v9b/ (own package). Every stage is resumable.
Stages: check, unit, smoke, src, tta, analysis, pack   (all = src, tta, analysis)
"""
import argparse, hashlib, itertools, json, os, shutil, subprocess, sys, time

import run_v9 as V9
from run_v8 import run_jobs, src_args, record_source, BACKBONES, SEEDS, EPOCHS
from run_v9 import In, PM, PM_DATA, PM_METHODS, applicable, load

PY = sys.executable
ROOT = os.path.dirname(os.path.abspath(__file__))
FOLDS = [2, 3]
PM_DATA_SHA256 = "7e2c36071cb4854c4a4a2e3a9fb1215d7fe8012e02c4e11f72093658dbd52f83"
V9B_FILES = ["v9b.py", "train_v9b.py", "tta_v9b.py", "tcshot_v9b.py", "sfda_v9b.py"]
MODULE = {"src.tta_v9": "src.tta_v9b", "src.tcshot_v9": "src.tcshot_v9b", "src.sfda_v9": "src.sfda_v9b"}


def src_dir(b, f, s):
    return f"runs_v9b/f_main_src/{b}__median__o{f}__s{s}"


def stage_check(n):
    for p in ["src/" + f for f in V9B_FILES] + ["run_v9.py", "src/aggregate_v9b.py", "tools/unit_check_v9b.py"]:
        if not os.path.exists(p):
            raise SystemExit(f"CHECK FAILED: {p} missing")
    with In(PM):
        for p in ("results_v9/selection_src.json", "results_v9/selection_tta.json", "src/sfda_v9.py", "src/v9.py", "src/train_v9.py"):
            if not os.path.exists(p):
                raise SystemExit(f"CHECK FAILED: {PM}/{p} missing")
        h = hashlib.sha256(open(PM_DATA, "rb").read()).hexdigest()
        if h != PM_DATA_SHA256:
            raise SystemExit(f"CHECK FAILED: {PM_DATA} sha256 {h}")
        miss = [d for b, f, s in itertools.product(BACKBONES, range(4), SEEDS) for d in [V9.pm_main_dir(b, f, s)] if not os.path.exists(d + "/result.json")]
        if miss:
            raise SystemExit(f"CHECK FAILED: v9 Pantomime source runs missing, e.g. {miss[:3]}")
    for f in V9B_FILES:                                   # the Pantomime package gets the same v9b files
        shutil.copy2(os.path.join(ROOT, "src", f), os.path.join(PM, "src", f))
        print(f, hashlib.md5(open(os.path.join(PM, "src", f), "rb").read()).hexdigest())
    print("CHECK V9B PASSED")


def stage_unit(n):
    with In(PM):
        subprocess.run([PY, os.path.join(ROOT, "tools/unit_check_v9b.py")], check=True)


def stage_smoke(n):
    with In(PM):
        root = "runs_v9b/smoke"; shutil.rmtree(root, ignore_errors=True)
        sel = load("results_v9/selection_src.json")["selected"]
        base = ["--epochs", "1", "--limit", "40", "--workers", "0", "--disjoint-users", "1"]
        run_jobs([(f"{root}/src_{b}", "src.train_v9b", src_args(b, "median", sel[f"{b}|median|3"], ["--outer", "3"] + base, PM_DATA)) for b in BACKBONES], n)
        for b in BACKBONES:
            lg = open(f"{root}/src_{b}/run.log", encoding="utf-8").read()
            if "[v9b] disjoint users: removed" not in lg:
                raise SystemExit(f"SMOKE FAILED: v9b split not applied in {root}/src_{b}")
        jobs = []
        for b in BACKBONES:
            for m, (module, g) in PM_METHODS.items():
                if applicable(m, b):
                    jobs.append((f"{root}/{m}_{b}", MODULE[module], ["--src", f"{root}/src_{b}", "--rounds", "1", "--inductive", "1", "--workers", "0"] + g[-1]))
        run_jobs(jobs, n)
        shutil.rmtree(root, ignore_errors=True)
    print("SMOKE TEST V9B PASSED")


def stage_src(n):
    with In(PM):
        sel = load("results_v9/selection_src.json")["selected"]
        run_jobs([(src_dir(b, f, s), "src.train_v9b", src_args(b, "median", sel[f"{b}|median|{f}"],
                   ["--outer", str(f), "--seed", str(s), "--epochs", str(EPOCHS), "--disjoint-users", "1"], PM_DATA))
                  for b, f, s in itertools.product(BACKBONES, FOLDS, SEEDS)], n)
        for b, f, s in itertools.product(BACKBONES, FOLDS, SEEDS):
            if "[v9b] disjoint users: removed" not in open(src_dir(b, f, s) + "/run.log", encoding="utf-8").read():
                raise SystemExit(f"v9b split not applied in {src_dir(b, f, s)}")


def stage_tta(n):
    with In(PM):
        sel = load("results_v9/selection_tta.json")["selected"]
        jobs, zero = [], []
        for m in PM_METHODS:
            for b, f, s in itertools.product(BACKBONES, FOLDS, SEEDS):
                if not applicable(m, b):
                    continue
                c = sel[f"{m}|{b}|median|{f}"]
                j = (f"runs_v9b/f_main/{m}__{b}__median__o{f}__s{s}", MODULE[c["module"]],
                     ["--src", src_dir(b, f, s), "--rounds", str(c["rounds"]), "--inductive", "1"] + c["args"])
                (zero if c["rounds"] == 0 else jobs).append(j)
        run_jobs(jobs, n)
        for out, _, argv in zero:
            record_source(out, argv[1])
        print(f"{len(jobs)} adapted, {len(zero)} 'no adaptation' (selected in v9) recorded from the source runs")


def stage_analysis(n):
    subprocess.run([PY, "-m", "src.aggregate_v9b", "--pm", PM], check=True)


def stage_pack(n):
    import zipfile
    z = "v9b_results.zip"
    with zipfile.ZipFile(z, "w", zipfile.ZIP_DEFLATED) as zf:
        for root, _, files in os.walk(os.path.join(PM, "runs_v9b")):
            for fn in files:
                p = os.path.join(root, fn); rel = os.path.relpath(p, PM).replace(os.sep, "/")
                if fn in ("result.json", "run.json", "run.log") or (fn.endswith(".npz") and "/smoke/" not in rel):
                    zf.write(p, f"pantomime/{rel}")
        for root, _, files in os.walk(os.path.join(ROOT, "results_v9b")):
            for fn in files:
                p = os.path.join(root, fn); zf.write(p, os.path.relpath(p, ROOT).replace(os.sep, "/"))
        if os.path.exists(os.path.join(ROOT, "CHANGES_v9b.md")):
            zf.write(os.path.join(ROOT, "CHANGES_v9b.md"), "CHANGES_v9b.md")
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
        os.makedirs(os.path.join(ROOT, "results_v9b"), exist_ok=True)
        with open(os.path.join(ROOT, "results_v9b/stages.log"), "a", encoding="utf-8") as fh:
            fh.write(f"{st}\t{time.strftime('%Y-%m-%dT%H:%M:%S')}\telapsed {time.time() - t0:.1f}s\tjobs {a.jobs}\n")


if __name__ == "__main__":
    main()

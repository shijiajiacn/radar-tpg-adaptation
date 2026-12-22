"""v7 orchestrator: the three reviewer questions for TC-SHOT, without new data. Copy the v7 overlay into BOTH packages
that already contain v5 and v6 and run inside each (see 00_START_HERE_v7.md). Reads runs/, runs_v5/, runs_v6/ (never
modifies them); new runs -> runs_v7/, results -> results_v7/. Every stage is resumable.

Stages
  check      everything v7 needs exists (no GPU)
  smoke      unit checks + tiny end-to-end runs of every v7 path + equivalence checks (runs_v7/smoke, deleted after)
  e1_select  [own] E1 continuous streams: nested selection of TC-SHOT / TC-SHOT w/o filter with stitched streams
  e1_main    [own] E1 final runs (stitching 'rec' and 'seg8')
  e2         [both] E2 online / prequential adaptation on one continuous stream (source, SHOT, TC-SHOT)
  e3         [own] E3 shift severity: SHOT and TC-SHOT under additional mounting rotations
  analysis   results_v7/RESULTS_V7.md (+ csv), incl. the three pre-registered primary comparisons
"""
import argparse, itertools, json, os, shutil, subprocess

import run_v5 as R5
import run_v6 as R6
from run_v5 import BACKBONES, SESSIONS, SEEDS, TTA_REFS, PY, load, inner_src, main_src, run_jobs, dataset

STITCH = ["rec", "seg8"]
E1_METHODS = ["tcshot", "tcshot_nofilter"]                     # grids = run_v6.METHODS (unchanged)
E3_CONDS = [(10, 0), (20, 0), (20, 15)]                        # (elevation, azimuth) deg; (0, 0) = existing v5 / v6 runs
E3_SEEDS = [0, 1]
ROUNDS = 3


def own():
    return dataset() == "own"


def v5sel():
    return load("results_v5/selection_tta.json")["selected"]


def v6sel():
    return load("results_v6/selection.json")["selected"]


def stage_check(n):
    R6.stage_check(n)                                          # v4/B' checkpoints, ACTS, v5 SHOT/TENT, src/tta.py
    v6sel()
    miss = [f"runs_v6/main/tcshot__{b}__{r}__o{f}__s{s}/adapt_predictions_inductive.npz"
            for b, r, f, s in itertools.product(BACKBONES, TTA_REFS, SESSIONS, SEEDS)]
    miss = [p for p in miss if not os.path.exists(p)]
    for f in ("src/tcshot.py", "src/tcshot_core.py", "src/tta.py", "run_v6.py"):
        if not os.path.exists(f):
            miss.append(f)
    for p in miss[:20]:
        print("  MISSING", p)
    if miss:
        raise SystemExit("CHECK FAILED: v6 results or code missing")
    print("CHECK V7 PASSED")


def tc_args(sel, b, r, f):
    c = sel[f"tcshot|{b}|{r}|{f}"]
    return c, c["args"]


def stage_smoke(n):
    root = "runs_v7/smoke"
    shutil.rmtree(root, ignore_errors=True)
    subprocess.run([PY, "tools/unit_check_v7.py"], check=True)
    base = ["--epochs", "1", "--limit", "12", "--workers", "0", "--v0", "0.15", "--lr", "1e-3", "--horizon", "400" if own() else "160"]
    run_jobs([(f"{root}/src_{b}_{r}", "src.train_v5", ["--backbone", b, "--ref", r, "--aug", "base", "--outer", "3"] + base)
              for b in BACKBONES for r in TTA_REFS], n)
    tc = ["--method", "tcshot", "--h", "2", "--filter", "1", "--lr", "3e-4"]
    aj = []
    for b, r in itertools.product(BACKBONES, TTA_REFS):
        s = f"{root}/src_{b}_{r}"
        for m in ("source", "shot", "tcshot"):
            aj.append((f"{root}/e2_{m}_{b}_{r}", "src.online", ["--src", s, "--method", m, "--lr", "3e-4", "--h", "2",
                                                               "--chunk", "20", "--buffer", "60", "--workers", "0"]))
        if own():
            for st in STITCH:
                aj.append((f"{root}/e1_{st}_{b}_{r}", "src.v7run", ["--engine", "tcshot", "--stitch", st, "--src", s, "--rounds", "2",
                                                                   "--inductive", "1", "--workers", "0"] + tc))
            aj.append((f"{root}/e3_tc_{b}_{r}", "src.v7run", ["--engine", "tcshot", "--mount", "20,15", "--src", s, "--rounds", "2",
                                                             "--inductive", "1", "--workers", "0"] + tc))
            aj.append((f"{root}/e3_shot_{b}_{r}", "src.v7run", ["--engine", "tta", "--mount", "20,15", "--src", s, "--rounds", "2",
                                                               "--inductive", "1", "--workers", "0", "--method", "shot", "--lr", "3e-4"]))
            aj.append((f"{root}/robust_{b}_{r}", "src.robust_eval", ["--src", s, "--mode", "mount", "--workers", "0"]))
    run_jobs(aj, n)
    for b, r in itertools.product(BACKBONES, TTA_REFS):
        s = f"{root}/src_{b}_{r}"
        src_acc = json.load(open(f"{s}/result.json"))["test_window"]["accuracy"]
        on = json.load(open(f"{root}/e2_source_{b}_{r}/result.json"))
        print(f"E2 {b} {r}: online source acc {on['window']['accuracy']:.4f} vs stored source acc {src_acc:.4f}")
        if abs(on["window"]["accuracy"] - src_acc) > 0.01:
            raise SystemExit("SMOKE TEST FAILED: online 'source' must reproduce the source model's accuracy")
        for m in ("shot", "tcshot"):
            if json.load(open(f"{root}/e2_{m}_{b}_{r}/result.json"))["n_updates"] < 1:
                raise SystemExit(f"SMOKE TEST FAILED: online {m} never adapted")
        if own():
            rob = json.load(open(f"{root}/robust_{b}_{r}/result.json"))["acc"]["20|15"]
            e3 = json.load(open(f"{root}/e3_tc_{b}_{r}/result.json"))["source_window"]["accuracy"]
            print(f"E3 {b} {r}: source acc under 20/15 deg: v7 patch {e3:.4f} vs v5 robust_eval {rob:.4f}")
            if abs(e3 - rob) > 0.01:
                raise SystemExit("SMOKE TEST FAILED: v7 mounting patch differs from v5 robust_eval")
            for st in STITCH:
                x = json.load(open(f"{root}/e1_{st}_{b}_{r}/result.json"))
                if len(x["inductive"]) != 2:
                    raise SystemExit("SMOKE TEST FAILED: E1 rounds")
    shutil.rmtree(root, ignore_errors=True)
    print("SMOKE TEST V7 PASSED")


def e1_dir(kind, st, m, k, b, r, f, x):
    return f"runs_v7/{kind}/{st}__{m}__c{k}__{b}__{r}__o{f}__{x}" if kind == "e1_select" else f"runs_v7/{kind}/{st}__{m}__{b}__{r}__o{f}__{x}"


def stage_e1_select(n):
    assert own(), "own data only"
    sel = load("results/selection_src.json")["selected"]
    jobs = [(e1_dir("e1_select", st, m, k, b, r, f, f"v{g}"), "src.v7run",
             ["--engine", "tcshot", "--stitch", st, "--src", inner_src(sel, b, r, f, g), "--rounds", str(ROUNDS)] + extra)
            for st in STITCH for m in E1_METHODS for b, r, f in itertools.product(BACKBONES, TTA_REFS, SESSIONS)
            for k, extra in enumerate(R6.METHODS[m]) for g in SESSIONS if g != f]
    run_jobs(jobs, n)
    out = {}
    for st in STITCH:
        for m in E1_METHODS:
            for b, r, f in itertools.product(BACKBONES, TTA_REFS, SESSIONS):
                sc, src = {}, None
                for k in range(len(R6.METHODS[m])):
                    rr = [json.load(open(e1_dir("e1_select", st, m, k, b, r, f, f"v{g}") + "/result.json")) for g in SESSIONS if g != f]
                    src = sum(x["source_window"]["accuracy"] for x in rr) / 3
                    for j in range(ROUNDS):
                        sc[f"c{k}_r{j + 1}"] = sum(x["transductive"][j]["window"]["accuracy"] for x in rr) / 3
                sc["none_r0"] = src
                best = max(sc, key=sc.get)
                k, rounds = (0, 0) if best == "none_r0" else (int(best.split("_")[0][1:]), int(best.split("_")[1][1:]))
                out[f"{st}|{m}|{b}|{r}|{f}"] = {"config": k, "args": R6.METHODS[m][k], "rounds": rounds, "inner_adapted": sc[best],
                                                "inner_source": src, "all": sc}
    os.makedirs("results_v7", exist_ok=True)
    json.dump({"selected": out, "rule": "as v6, with the stitched stream used by TC-SHOT's pseudo-labelling"},
              open("results_v7/e1_selection.json", "w"), indent=1)


def stage_e1_main(n):
    assert own(), "own data only"
    sel = load("results_v7/e1_selection.json")["selected"]
    jobs = []
    for st, m in itertools.product(STITCH, E1_METHODS):
        for b, r, f, s in itertools.product(BACKBONES, TTA_REFS, SESSIONS, SEEDS):
            c = sel[f"{st}|{m}|{b}|{r}|{f}"]
            if c["rounds"] == 0:
                raise SystemExit(f"'no adaptation' selected for {st}|{m}|{b}|{r}|{f}: report this to the user and stop")
            jobs.append((e1_dir("e1_main", st, m, 0, b, r, f, f"s{s}"), "src.v7run",
                         ["--engine", "tcshot", "--stitch", st, "--src", main_src(b, r, f, s), "--rounds", str(c["rounds"]),
                          "--inductive", "1"] + c["args"]))
    run_jobs(jobs, n)


def stage_e2(n):
    s5, s6 = v5sel(), v6sel()
    jobs = []
    for m in ("source", "shot", "tcshot"):
        for b, r, f, s in itertools.product(BACKBONES, TTA_REFS, SESSIONS, SEEDS):
            args = ["--src", main_src(b, r, f, s), "--method", m]
            if m == "shot":
                c = s5[f"shot|{b}|{r}|{f}"]
                args += ["--lr", c["args"][c["args"].index("--lr") + 1]]
            elif m == "tcshot":
                c = s6[f"tcshot|{b}|{r}|{f}"]
                args += ["--lr", c["args"][c["args"].index("--lr") + 1], "--h", c["args"][c["args"].index("--h") + 1]]
            if m != "source" and c["rounds"] == 0:
                args[args.index("--method") + 1] = "source"          # nested selection chose no adaptation
            jobs.append((f"runs_v7/e2/{m}__{b}__{r}__o{f}__s{s}", "src.online", args))
    run_jobs(jobs, n)


def stage_e3(n):
    assert own(), "own data only"
    s5, s6 = v5sel(), v6sel()
    jobs = []
    for (el, az), b, r, f, s in itertools.product(E3_CONDS, BACKBONES, TTA_REFS, SESSIONS, E3_SEEDS):
        c5, c6 = s5[f"shot|{b}|{r}|{f}"], s6[f"tcshot|{b}|{r}|{f}"]
        for m, c, eng in (("shot", c5, "tta"), ("tcshot", c6, "tcshot")):
            if c["rounds"] == 0:
                raise SystemExit(f"'no adaptation' selected for {m}|{b}|{r}|{f}: report this to the user and stop")
            jobs.append((f"runs_v7/e3/{m}__{el}_{az}__{b}__{r}__o{f}__s{s}", "src.v7run",
                         ["--engine", eng, "--mount", f"{el},{az}", "--src", main_src(b, r, f, s), "--rounds", str(c["rounds"]),
                          "--inductive", "1"] + c["args"]))
    run_jobs(jobs, n)


def stage_analysis(n):
    subprocess.run([PY, "-m", "src.aggregate_v7"], check=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", required=True, choices=["check", "smoke", "e1_select", "e1_main", "e2", "e3", "analysis"])
    ap.add_argument("--jobs", type=int, default=3)
    a = ap.parse_args()
    os.chdir(os.path.dirname(os.path.abspath(__file__)))
    globals()[f"stage_{a.stage}"](a.jobs)


if __name__ == "__main__":
    main()

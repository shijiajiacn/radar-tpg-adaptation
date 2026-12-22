"""v4 pipeline study orchestrator. Every stage is resumable (finished runs, i.e. folders with result.json, are skipped).

Stages (run in this order; see 00_START_HERE.md):
  smoke        tiny end-to-end check of every code path
  e0           CPU data analyses (session shift, static-anchor table, anchor variants, self-training feasibility)
  pantomime    download + format inspection of the public Pantomime dataset (no training)
  select_src   nested selection of the source model per backbone x front end (336 short runs; outer session unseen)
  select_acts  nested selection of ACTS (tau, lr, rounds, or no adaptation) on the inner validation session used as an UNLABELLED target
  gate         decision gate G1 (written to results/gate.json)
  main_src     final source models: 2 backbones x 3 front ends x 4 outer folds x 5 seeds (120 runs)
  main_acts    ACTS on every final median / T-DASC source model (transductive + inductive) (80 runs)
  ablation     PN-GRU: T-DASC horizon {100, 200, -1} (+ACTS) and ACTS components (no-temporal / no-anchor-gate / no-balance)
  analysis     tables, figures, statistics -> results/RESULTS_SUMMARY.md
"""
import argparse, itertools, json, os, subprocess, sys, time

PY = sys.executable
BACKBONES = ["PN-GRU", "PCT-4D"]
REFS = ["median", "anchor", "tdasc"]
SESSIONS, SEEDS = [0, 1, 2, 3], [0, 1, 2, 3, 4]
LR = 1e-3
AUGS, V0S = ["base", "tilt"], [0.10, 0.15, 0.25]
HORIZON = 400                      # T-DASC pool horizon (frames, 16 s); ablation: 100, 200, -1
TAUS, ACTS_LRS, ROUNDS, ACTS_EPOCHS = [0.6, 0.7, 0.8], [1e-4, 3e-4], 3, 4
ACTS_REFS = ["median", "tdasc"]    # ACTS is applied to the v2 baseline front end and to T-DASC (v3 anchor: source only)
SEL_EPOCHS, SEL_NPR, EPOCHS = 20, 8, 60
G1_MARGIN_PP = 2.0


def grid(ref):
    return [{"aug": a, "v0": 0.15} for a in AUGS] if ref == "median" else [{"aug": a, "v0": v} for a in AUGS for v in V0S]


def cname(c):
    return f"{c['aug']}_v{c['v0']}"


def run_jobs(jobs, n, module="src.train"):
    pend = [j for j in jobs if not os.path.exists(os.path.join(j[0], "result.json"))]
    print(f"{len(jobs)} jobs, {len(jobs) - len(pend)} done, {len(pend)} to run (parallel {n})", flush=True)
    running, failed, t0 = [], [], time.time()
    while pend or running:
        while pend and len(running) < n:
            out, argv = pend.pop(0); os.makedirs(out, exist_ok=True)
            log = open(os.path.join(out, "run.log"), "w", encoding="utf-8")
            running.append((out, subprocess.Popen([PY, "-m", module, "--out", out] + argv, stdout=log, stderr=subprocess.STDOUT), log))
        time.sleep(3)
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


def src_args(b, r, c, extra):
    return ["--backbone", b, "--ref", r, "--aug", c["aug"], "--v0", str(c["v0"]), "--horizon", str(HORIZON), "--lr", str(LR)] + extra


def inner_dir(b, r, c, f, g):
    return f"runs/select_src/{b}__{r}__{cname(c)}__o{f}__v{g}"


# ----------------------------------------------------------------------------- stages
def stage_smoke(n):
    jobs = []
    for b, r in itertools.product(BACKBONES, REFS):
        jobs.append((f"runs/smoke/src_{b}_{r}", src_args(b, r, {"aug": "tilt", "v0": 0.15},
                     ["--outer", "3", "--epochs", "1", "--limit", "12", "--workers", "0", "--early", "1", "--tilt-eval", "1"])))
    jobs.append(("runs/smoke/src_inner", src_args("PN-GRU", "tdasc", {"aug": "base", "v0": 0.15},
                 ["--protocol", "inner", "--outer", "0", "--val-group", "3", "--epochs", "1", "--limit", "12", "--workers", "0"])))
    run_jobs(jobs, n)
    # tau 0.0 so that the fine-tuning path is really exercised (1-epoch models are never confident)
    aj = [(f"runs/smoke/acts_{b}_{r}", ["--src", f"runs/smoke/src_{b}_{r}", "--rounds", "2", "--epochs", "1", "--inductive", "1",
                                        "--workers", "0", "--tau", "0.0"]) for b, r in itertools.product(BACKBONES, REFS)]
    aj.append(("runs/smoke/acts_inner", ["--src", "runs/smoke/src_inner", "--rounds", "1", "--epochs", "1", "--workers", "0", "--tau", "0.0",
                                         "--no-temporal", "--no-anchor-gate", "--no-balance"]))
    run_jobs(aj, n, "src.adapt")
    tuned = [s for d, _ in aj for s in json.load(open(f"{d}/result.json"))["transductive"] if not s.get("skipped_finetune")]
    if not tuned:
        raise SystemExit("SMOKE TEST FAILED: ACTS never fine-tuned")
    print(f"ACTS fine-tuning exercised in {len(tuned)} rounds")
    print("SMOKE TEST PASSED")


def stage_e0(n):
    os.makedirs("results/e0", exist_ok=True)
    for name, args in [("session_shift", []), ("torso_anchor", ["0.15"]), ("anchor_variants", ["0.15"]), ("tta_feasibility", [])]:
        with open(f"results/e0/{name}.txt", "w", encoding="utf-8") as f:
            subprocess.run([PY, f"tools/{name}.py", "data/recordings.npz"] + args, stdout=f, stderr=subprocess.STDOUT, check=True)
        print(open(f"results/e0/{name}.txt", encoding="utf-8").read(), flush=True)


def stage_pantomime(n):
    subprocess.run([PY, "tools/pantomime_inspect.py"], check=True)


def stage_select_src(n):
    jobs = [(inner_dir(b, r, c, f, g), src_args(b, r, c, ["--protocol", "inner", "--outer", str(f), "--val-group", str(g),
                                                         "--epochs", str(SEL_EPOCHS), "--n-per-rec", str(SEL_NPR)]))
            for b, r in itertools.product(BACKBONES, REFS) for c in grid(r) for f in SESSIONS for g in SESSIONS if g != f]
    run_jobs(jobs, n)
    sel = {}
    for b, r, f in itertools.product(BACKBONES, REFS, SESSIONS):
        sc = {cname(c): sum(json.load(open(f"{inner_dir(b, r, c, f, g)}/result.json"))["best_val_acc"] for g in SESSIONS if g != f) / 3
              for c in grid(r)}
        best = max(sc, key=sc.get)
        sel[f"{b}|{r}|{f}"] = dict([c for c in grid(r) if cname(c) == best][0], inner_val=sc[best], all=sc)
    os.makedirs("results", exist_ok=True)
    json.dump({"selected": sel, "rule": "mean inner-validation window accuracy over the 3 non-test sessions"}, open("results/selection_src.json", "w"), indent=1)
    print(json.dumps({k: (v["aug"], v["v0"], round(v["inner_val"], 4)) for k, v in sel.items()}, indent=1))


def load(p):
    if not os.path.exists(p):
        raise SystemExit(f"missing {p}: run the previous stage first")
    return json.load(open(p))


def stage_select_acts(n):
    sel = load("results/selection_src.json")["selected"]; jobs = []
    for b, r, f in itertools.product(BACKBONES, ACTS_REFS, SESSIONS):
        c = sel[f"{b}|{r}|{f}"]
        for g in SESSIONS:
            if g == f:
                continue
            for tau, lr in itertools.product(TAUS, ACTS_LRS):
                jobs.append((f"runs/select_acts/{b}__{r}__o{f}__v{g}__tau{tau}__lr{lr}",
                             ["--src", inner_dir(b, r, c, f, g), "--tau", str(tau), "--lr", str(lr), "--rounds", str(ROUNDS),
                              "--epochs", str(ACTS_EPOCHS)]))
    run_jobs(jobs, n, "src.adapt")
    acts = {}
    for b, r, f in itertools.product(BACKBONES, ACTS_REFS, SESSIONS):
        sc = {}
        for tau, lr in itertools.product(TAUS, ACTS_LRS):
            for k in range(ROUNDS):
                v = [json.load(open(f"runs/select_acts/{b}__{r}__o{f}__v{g}__tau{tau}__lr{lr}/result.json"))["transductive"][k]["window"]["accuracy"]
                     for g in SESSIONS if g != f]
                sc[f"tau{tau}_lr{lr}_r{k + 1}"] = sum(v) / 3
        src = [json.load(open(f"runs/select_acts/{b}__{r}__o{f}__v{g}__tau{TAUS[0]}__lr{ACTS_LRS[0]}/result.json"))["source_window"]["accuracy"]
               for g in SESSIONS if g != f]
        sc["none_r0"] = sum(src) / 3                # "no adaptation" is a candidate: ACTS is used only if it helps on validation
        best = max(sc, key=sc.get)
        if best == "none_r0":
            tau, lr, rounds = TAUS[0], ACTS_LRS[0], 0
        else:
            t, l, rr = best.split("_")
            tau, lr, rounds = float(t[3:]), float(l[2:]), int(rr[1:])
        acts[f"{b}|{r}|{f}"] = {"tau": tau, "lr": lr, "rounds": rounds, "inner_adapted": sc[best], "inner_source": sum(src) / 3, "all": sc}
    json.dump({"selected": acts, "rule": "mean adapted accuracy on the 3 inner validation sessions treated as unlabelled targets"},
              open("results/selection_acts.json", "w"), indent=1)
    print(json.dumps({k: (v["tau"], v["rounds"], round(v["inner_source"], 4), round(v["inner_adapted"], 4)) for k, v in acts.items()}, indent=1))


def stage_gate(n):
    acts = load("results/selection_acts.json")["selected"]
    out = {}
    for b in BACKBONES:
        med = sum(acts[f"{b}|median|{f}"]["inner_source"] for f in SESSIONS) / 4
        full = sum(acts[f"{b}|tdasc|{f}"]["inner_adapted"] for f in SESSIONS) / 4
        out[b] = {"median_source_inner": med, "tdasc_acts_inner": full, "gain_pp": 100 * (full - med), "passes": 100 * (full - med) >= G1_MARGIN_PP}
    passed = any(v["passes"] for v in out.values())
    json.dump({"G1_passed": passed, "criterion": f"T-DASC + ACTS beats median source by >= {G1_MARGIN_PP} pp on nested validation "
               "for at least one backbone", "per_backbone": out}, open("results/gate.json", "w"), indent=1)
    print(json.dumps(out, indent=1)); print("GATE G1", "PASSED" if passed else "FAILED -> stop, run analysis, report")


def gate_ok(ignore):
    g = load("results/gate.json")
    if not g["G1_passed"] and not ignore:
        raise SystemExit("Gate G1 failed: do not run the final stages. Run `--stage analysis`, package and report.")


def main_dir(b, r, f, s):
    return f"runs/main_src/{b}__{r}__o{f}__s{s}"


def stage_main_src(n, ignore=False):
    gate_ok(ignore); sel = load("results/selection_src.json")["selected"]
    run_jobs([(main_dir(b, r, f, s), src_args(b, r, sel[f"{b}|{r}|{f}"], ["--outer", str(f), "--seed", str(s), "--epochs", str(EPOCHS),
                                                                           "--early", "1", "--tilt-eval", "1"]))
              for b, r, f, s in itertools.product(BACKBONES, REFS, SESSIONS, SEEDS)], n)


def stage_main_acts(n, ignore=False):
    gate_ok(ignore); acts = load("results/selection_acts.json")["selected"]
    run_jobs([(f"runs/main_acts/{b}__{r}__o{f}__s{s}", ["--src", main_dir(b, r, f, s), "--tau", str(acts[f"{b}|{r}|{f}"]["tau"]),
                                                        "--lr", str(acts[f"{b}|{r}|{f}"]["lr"]), "--rounds", str(acts[f"{b}|{r}|{f}"]["rounds"]),
                                                        "--epochs", str(ACTS_EPOCHS), "--inductive", "1"])
              for b, r, f, s in itertools.product(BACKBONES, ACTS_REFS, SESSIONS, SEEDS)], n, "src.adapt")


def stage_ablation(n, ignore=False):
    gate_ok(ignore); sel = load("results/selection_src.json")["selected"]; acts = load("results/selection_acts.json")["selected"]
    b, r = "PN-GRU", "tdasc"; src_jobs, ad_jobs = [], []
    for f, s in itertools.product(SESSIONS, SEEDS[:3]):
        c, ac = sel[f"{b}|{r}|{f}"], acts[f"{b}|{r}|{f}"]
        for h in (100, 200, -1):
            d = f"runs/ablation_src/horizon{h}__o{f}__s{s}"
            args = src_args(b, r, c, ["--outer", str(f), "--seed", str(s), "--epochs", str(EPOCHS)])
            args[args.index("--horizon") + 1] = str(h)
            src_jobs.append((d, args))
            ad_jobs.append((f"runs/ablation_acts/horizon{h}__o{f}__s{s}", ["--src", d, "--tau", str(ac["tau"]), "--lr", str(ac["lr"]),
                                                                           "--rounds", str(ac["rounds"]), "--epochs", str(ACTS_EPOCHS)]))
        for flag in ("no-temporal", "no-anchor-gate", "no-balance"):
            ad_jobs.append((f"runs/ablation_acts/{flag}__o{f}__s{s}", ["--src", main_dir(b, r, f, s), "--tau", str(ac["tau"]), "--lr", str(ac["lr"]),
                                                                       "--rounds", str(max(ac["rounds"], 1)), "--epochs", str(ACTS_EPOCHS), f"--{flag}"]))
    run_jobs(src_jobs, n); run_jobs(ad_jobs, n, "src.adapt")


def stage_analysis(n):
    subprocess.run([PY, "-m", "src.aggregate"], check=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", required=True, choices=["smoke", "e0", "pantomime", "select_src", "select_acts", "gate", "main_src",
                                                         "main_acts", "ablation", "analysis"])
    ap.add_argument("--jobs", type=int, default=3)
    ap.add_argument("--ignore-gate", action="store_true", help="never use unless the user explicitly asks")
    a = ap.parse_args()
    os.chdir(os.path.dirname(os.path.abspath(__file__)))
    fn = globals()[f"stage_{a.stage}"]
    fn(a.jobs, a.ignore_gate) if a.stage in ("main_src", "main_acts", "ablation") else fn(a.jobs)


if __name__ == "__main__":
    main()

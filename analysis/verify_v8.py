"""Independent check of v8 (v8res/): file counts, npz vs result.json, data path, isolation, source and TTA selection
re-derived, run args vs selections, Part C eval set identity, labels vs recordings_v5, primaries recomputed with an
independent causal smoother."""
import glob, json, os, re, itertools
import numpy as np
from scipy.stats import wilcoxon
R = "v8res/runs_v8"; S = "v8res/results_v8"
B, RF, SESS, PAIRS = ("PN-GRU", "PCT-4D"), ("median", "tdasc"), range(4), [(f, s) for f in range(4) for s in range(5)]
issues = []
V5 = np.load("data_v5/recordings_v5.npz", allow_pickle=False); LAB, GRP = V5["label"], V5["group"]
J = lambda p: json.load(open(p))

def sm_acc(p, k):
    z = np.load(p); P, y, rec, st = z["prob"].astype(float), z["y"], z["rec"], z["start"]
    out = np.empty(len(y), int)
    for r in np.unique(rec):
        i = np.where(rec == r)[0]; i = i[np.lexsort((np.arange(len(i)), st[i]))]
        for j in range(len(i)):
            out[i[j]] = P[i[max(0, j - k + 1):j + 1]].mean(0).argmax()
    return (out == y).mean()

def chk_npz(p, outer):
    z = np.load(p)
    if not np.array_equal(LAB[z["rec"]], z["y"]): issues.append(f"labels {p}")
    if not np.all(GRP[z["rec"]] == outer): issues.append(f"test scene {p}")
    return z

# counts
for d, n in (("a_select_src", 192), ("a_main_src", 80), ("a_select_tta", 696), ("a_main_tta", 440), ("b_src", 100), ("b_adapt", 200), ("c_calib", 80)):
    m = len(glob.glob(f"{R}/{d}/*/result.json"))
    if m != n: issues.append(f"{d}: {m} != {n}")
# source selection
sel = J(f"{S}/selection_src.json")["selected"]
for b, r, f in itertools.product(B, RF, SESS):
    runs = {}
    for p in glob.glob(f"{R}/a_select_src/{b}__{r}__*__o{f}__v*/result.json"):
        x = J(p); c = os.path.basename(os.path.dirname(p)).split("__")[2]
        if x["val_group"] == x["outer"] or x["outer"] != f or x["protocol"] != "inner": issues.append(f"isolation {p}")
        if x["data"] != "data/recordings_v5.npz": issues.append(f"data {p}")
        runs.setdefault(c, []).append(x["best_val_acc"])
    sc = {c: np.mean(v) for c, v in runs.items() if len(v) == 3}
    best = max(sc.values()); s = sel[f"{b}|{r}|{f}"]
    if abs(sc[f"{s['aug']}_v{s['v0']}"] - best) > 1e-12: issues.append(f"src selection {b} {r} {f}")
# main source
acc = {}
for b, r, f, s in itertools.product(B, RF, SESS, range(5)):
    d = f"{R}/a_main_src/{b}__{r}__o{f}__s{s}"; x = J(d + "/result.json"); c = sel[f"{b}|{r}|{f}"]
    if (x["aug"], x["v0"], x["outer"], x["seed"], x["epochs"], x["data"]) != (c["aug"], c["v0"], f, s, 60, "data/recordings_v5.npz"): issues.append(f"src args {d}")
    z = chk_npz(d + "/test_predictions.npz", f)
    if abs((z["prob"].argmax(1) == z["y"]).mean() - x["test_window"]["accuracy"]) > 1e-9: issues.append(f"npz {d}")
    acc[("source", b, r, f, s)] = sm_acc(d + "/test_predictions.npz", 5)
# tta selection
st = J(f"{S}/selection_tta.json")["selected"]
for key, c in st.items():
    m, b, r, f = key.split("|"); sc = {}
    for k in range(10):
        rr = [p for p in glob.glob(f"{R}/a_select_tta/{m}__c{k}__{b}__{r}__o{f}__v*/result.json")]
        if not rr: continue
        xs = [J(p) for p in rr]
        if len(xs) != 3 or any(x["val_group"] == int(f) for x in xs): issues.append(f"tta sel isolation {key}")
        src = np.mean([x["source_window"]["accuracy"] for x in xs])
        for j in range(len(xs[0]["transductive"])):
            sc[(k, j + 1)] = np.mean([x["transductive"][j]["window"]["accuracy"] for x in xs])
    sc[(0, 0)] = src; best = max(sc.values())
    if abs(sc[(c["config"], c["rounds"])] - best) > 1e-12: issues.append(f"tta selection {key}")
nzero = 0
for p in glob.glob(f"{R}/a_main_tta/*/result.json"):
    d = os.path.dirname(p); m, b, r, f, s = re.match(r"(\w+?)__(.+?)__(\w+)__o(\d)__s(\d)", os.path.basename(d)).groups(); f, s = int(f), int(s)
    x = J(p); c = st[f"{m}|{b}|{r}|{f}"]
    if x["rounds"] != c["rounds"]: issues.append(f"rounds {d}")
    if c["rounds"] == 0: nzero += 1
    else:
        a = c["args"]
        if "--lr" in a and abs(x["lr"] - float(a[a.index("--lr") + 1])) > 1e-12: issues.append(f"lr {d}")
        if "--h" in a and x["h"] != int(a[a.index("--h") + 1]): issues.append(f"h {d}")
        if not x["src"].endswith(f"a_main_src/{b}__{r}__o{f}__s{s}"): issues.append(f"src {d}")
    z = chk_npz(d + "/adapt_predictions_inductive.npz", f)
    if abs((z["prob"].argmax(1) == z["y"]).mean() - x["inductive"][-1]["window"]["accuracy"]) > 1e-9: issues.append(f"npz {d}")
    acc[(m, b, r, f, s)] = sm_acc(d + "/adapt_predictions_inductive.npz", 5)
print("no-adaptation selected in", nzero, "main TTA runs;", {k: (v["rounds"], v["args"]) for k, v in st.items() if k.startswith("tcshot|")})
def pool(a, b_, keys):
    return np.array([np.mean([acc[(a,) + k + (f, s)] - acc[(b_,) + k + (f, s)] for k in keys]) for f, s in PAIRS])
show = lambda n, d: print(f"{n}: {100*d.mean():+.2f} pp, better {(d>0).sum()}/20, p = {wilcoxon(d).pvalue:.3g}")
show("P1 TC-SHOT - SHOT", pool("tcshot", "shot", list(itertools.product(B, RF))))
for b, r in itertools.product(B, RF):
    show(f"  per cell {b} {r}", pool("tcshot", "shot", [(b, r)]))
# Part B
REPS = ["pc_median", "pc_tdasc", "rd", "ra", "fuse"]; bb = {}
for k, f, s in itertools.product(REPS, SESS, range(5)):
    d = f"{R}/b_src/{k}__o{f}__s{s}"; x = J(d + "/result.json")
    if (x["aug"], x["lr"], x["epochs"], x["outer"], x["seed"]) != ("base", 1e-3, 60, f, s): issues.append(f"b args {d}")
    chk_npz(d + "/test_predictions.npz", f); bb[("source", k, f, s)] = sm_acc(d + "/test_predictions.npz", 5)
    for m in ("shot", "tcshot"):
        d2 = f"{R}/b_adapt/{m}__{k}__o{f}__s{s}"; x = J(d2 + "/result.json")
        if x["lr"] != 3e-4 or x["rounds"] != 3 or (m == "tcshot" and (x["h"], x["filter"]) != (2, 1)): issues.append(f"b adapt args {d2}")
        chk_npz(d2 + "/adapt_predictions_inductive.npz", f); bb[(m, k, f, s)] = sm_acc(d2 + "/adapt_predictions_inductive.npz", 5)
for k in REPS:
    print(f"B {k}: " + ", ".join(f"{m} {100*np.mean([bb[(m, k, f, s)] for f, s in PAIRS]):.2f}" for m in ("source", "shot", "tcshot")),
          "| per scene TC-SHOT", [round(100*np.mean([bb[("tcshot", k, f, s)] for s in range(5)]), 1) for f in SESS])
for k in ("rd", "fuse"):
    show(f"P2 {k} - pc_tdasc", np.array([bb[("source", k, f, s)] - bb[("source", "pc_tdasc", f, s)] for f, s in PAIRS]))
show("P3", np.array([np.mean([bb[("tcshot", k, f, s)] - bb[("shot", k, f, s)] for k in REPS]) for f, s in PAIRS]))
# Part C
cc = {}
for m, b, f, s in itertools.product(("shot", "tcshot"), B, SESS, range(5)):
    d = f"{R}/c_calib/{m}__{b}__o{f}__s{s}"; x = J(d + "/result.json")
    if not x["src"].endswith(f"a_main_src/{b}__tdasc__o{f}__s{s}"): issues.append(f"c src {d}")
    z0 = chk_npz(d + "/source.npz", f); cc[("source", m, b, f, s)] = sm_acc(d + "/source.npz", 5)
    pr = [x["budgets"][t]["prefix_recordings"] for t in ("1", "2", "5", "10")]
    order = np.random.RandomState(1000 + s).permutation(np.sort(np.where(GRP == f)[0]))
    E = set(order[pr[-1]:].tolist())
    if set(np.unique(z0["rec"]).tolist()) != E: issues.append(f"c eval set {d}")
    for t in ("1", "2", "5", "10"):
        z = np.load(d + f"/T{t}.npz")
        if not (np.array_equal(z["rec"], z0["rec"]) and np.array_equal(z["start"], z0["start"])): issues.append(f"c eval differs {d} {t}")
        cc[(m, t, b, f, s)] = sm_acc(d + f"/T{t}.npz", 5)
    cc[("cls", b, f, s)] = [x["budgets"][t]["prefix_classes_for_reporting_only"] for t in ("1", "2", "5", "10")]
show("P4 TC-SHOT 2 min - source", np.array([np.mean([cc[("tcshot", "2", b, f, s)] - cc[("source", "tcshot", b, f, s)] for b in B]) for f, s in PAIRS]))
print("classes present in prefix 1/2/5/10 min (mean over runs):", np.mean([cc[("cls", b, f, s)] for b in B for f, s in PAIRS], 0))
for t in ("1", "2", "5", "10"):
    print(f"C {t} min: " + ", ".join(f"{m} {100*np.mean([cc[(m, t, b, f, s)] - cc[('source', m, b, f, s)] for b in B for f, s in PAIRS]):+.2f}" for m in ("shot", "tcshot")), "pp vs source")
print("ISSUES:", len(issues)); print("\n".join(issues[:30]))

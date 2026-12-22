"""Independent check of v13: metadata audit + recompute of all pre-registered tests (own code, not aggregate_v13)."""
import json, os, sys, itertools, hashlib
import numpy as np
from scipy.stats import wilcoxon
R13, R8 = sys.argv[1], sys.argv[2]
SELS = json.load(open(sys.argv[3]))["selected"]; SELT = json.load(open(sys.argv[4]))["selected"]
PREP = json.load(open(sys.argv[5]))
BB, RF, F, S = ["PN-GRU", "PCT-4D"], ["median", "tdasc"], range(4), range(5)
errs = []
def chk(c, m):
    if not c: errs.append(m)
def J(p): return json.load(open(p))
def npz(p): return np.load(p, allow_pickle=False)

# ---------- metadata audit
n0 = {"w": 0, "s": 0}
for b, r, f, s in itertools.product(BB, RF, F, S):
    d = f"{R13}/w_src/{b}__{r}__o{f}__s{s}"; ra = J(d + "/run.json"); sel = SELS[f"{b}|{r}|{f}"]
    chk(J(d + "/v13.json")["win"] == 50, d)
    chk((ra["aug"], ra["v0"], ra["epochs"], ra["early"], ra["seed"], ra["outer"], ra["lr"], ra["data"]) ==
        (sel["aug"], sel["v0"], 60, 1, s, f, 1e-3, "data/recordings_v5.npz"), d + " args")
    wsrc = npz(d + "/test_predictions.npz")
    for m in ("shot", "tcshot"):
        c = SELT[f"{m}|{b}|{r}|{f}"]; a = f"{R13}/w_adapt/{m}__{b}__{r}__o{f}__s{s}"; res = J(a + "/result.json")
        if c["rounds"] == 0:
            n0["w"] += 1; chk(res.get("no_adaptation_selected") is True, a)
        else:
            chk(J(a + "/v13.json")["win"] == 50 and res["rounds"] == c["rounds"] and abs(res["lr"] - float(c["args"][c["args"].index("--lr") + 1])) < 1e-12, a + " cfg")
            if m == "tcshot": chk(res["h"] == int(c["args"][c["args"].index("--h") + 1]) and res["filter"] == 1, a + " h")
        q = npz(a + "/adapt_predictions_inductive.npz")
        chk(np.array_equal(q["rec"], wsrc["rec"]) and np.array_equal(q["start"], wsrc["start"]) and np.isfinite(q["prob"]).all(), a + " windows")
    v8 = npz(f"{R8}/a_main_src/{b}__{r}__o{f}__s{s}/test_predictions.npz")
    for dd in (2, 4, 6):
        d2 = f"{R13}/s_src/d{dd}/{b}__{r}__o{f}__s{s}"; mk = J(d2 + "/v13.json"); q = npz(d2 + "/test_predictions.npz")
        chk(mk["snr_drop"] == dd and mk["win"] == 100 and mk["data_sha256"] == PREP[str(dd)]["sha256"], d2 + " marker")
        chk(J(d2 + "/result.json")["src"].endswith(f"a_main_src/{b}__{r}__o{f}__s{s}"), d2 + " src")
        chk(np.array_equal(q["rec"], v8["rec"]) and np.array_equal(q["start"], v8["start"]) and np.array_equal(q["y"], v8["y"]), d2 + " windows")
        for m in ("shot", "tcshot"):
            c = SELT[f"{m}|{b}|{r}|{f}"]; a = f"{R13}/s_adapt/d{dd}/{m}__{b}__{r}__o{f}__s{s}"; res = J(a + "/result.json")
            if c["rounds"] == 0:
                n0["s"] += 1; chk(res.get("no_adaptation_selected") is True, a)
            else:
                mk = J(a + "/v13.json")
                chk(mk["snr_drop"] == dd and mk["data_sha256"] == PREP[str(dd)]["sha256"] and res["rounds"] == c["rounds"]
                    and res["src"].endswith(f"a_main_src/{b}__{r}__o{f}__s{s}"), a + " cfg")
            q = npz(a + "/adapt_predictions_inductive.npz")
            chk(np.array_equal(q["rec"], v8["rec"]) and np.array_equal(q["start"], v8["start"]) and np.isfinite(q["prob"]).all(), a + " windows")
for b, r, f, s in itertools.product(["mmTPG-R", "Tesla-R"], RF, F, S):
    d = f"{R13}/b_src/{b}__{r}__o{f}__s{s}"; ra = J(d + "/run.json")
    chk((ra["backbone"], ra["ref"], ra["aug"], ra["v0"], ra["epochs"], ra["early"], ra["seed"], ra["outer"]) == (b, r, "base", 0.15, 60, 0, s, f), d + " args")
    src = npz(d + "/test_predictions.npz")
    for m in ("shot", "tcshot"):
        a = f"{R13}/b_adapt/{m}__{b}__{r}__o{f}__s{s}"; res = J(a + "/result.json")
        chk(res["rounds"] == 3 and abs(res["lr"] - 3e-4) < 1e-12 and (m == "shot" or (res["h"] == 2 and res["filter"] == 1)), a + " cfg")
        q = npz(a + "/adapt_predictions_inductive.npz")
        chk(np.array_equal(q["rec"], src["rec"]) and np.isfinite(q["prob"]).all(), a + " windows")
print("metadata errors:", len(errs), errs[:5], "| no-adaptation cells w/s:", n0)

# ---------- recompute (own smoothing implementation: explicit loop)
def acc(p, k=5):
    z = npz(p); P, y, rec, st = z["prob"], z["y"], z["rec"], z["start"]; ok = 0
    for u in np.unique(rec):
        i = np.where(rec == u)[0]; i = i[np.lexsort((st[i],))]
        for j in range(len(i)):
            ok += int(P[i[max(0, j - k + 1):j + 1]].mean(0).argmax() == y[i[j]])
    return ok / len(y)
def path(part, m, b, r, f, s, d=None):
    if part == "w": return f"{R13}/w_src/{b}__{r}__o{f}__s{s}/test_predictions.npz" if m == "source" else f"{R13}/w_adapt/{m}__{b}__{r}__o{f}__s{s}/adapt_predictions_inductive.npz"
    if part == "s": return f"{R13}/s_src/d{d}/{b}__{r}__o{f}__s{s}/test_predictions.npz" if m == "source" else f"{R13}/s_adapt/d{d}/{m}__{b}__{r}__o{f}__s{s}/adapt_predictions_inductive.npz"
    return f"{R13}/b_src/{b}__{r}__o{f}__s{s}/test_predictions.npz" if m == "source" else f"{R13}/b_adapt/{m}__{b}__{r}__o{f}__s{s}/adapt_predictions_inductive.npz"
def units(part, m, cells, d=None):
    return np.array([np.mean([acc(path(part, m, b, r, f, s, d)) for b, r in cells]) for f in F for s in S])
def holm(p):
    p = np.array(p); o = np.argsort(p); out = np.zeros_like(p); mx = 0
    for i, j in enumerate(o): mx = max(mx, min(1, (len(p) - i) * p[j])); out[j] = mx
    return out
def rep(name, d, p, ph=None):
    print(f"{name}: {100*d.mean():+.2f} pp, {int((d>0).sum())}/20, p={p:.3g}" + ("" if ph is None else f", Holm {ph:.3g}"))
C = [(b, r) for b in BB for r in RF]
W = {m: units("w", m, C) for m in ("source", "shot", "tcshot")}
print("W means", {m: round(100 * v.mean(), 2) for m, v in W.items()})
for a, b_ in (("tcshot", "shot"), ("tcshot", "source")):
    d = W[a] - W[b_]; rep(f"W {a}-{b_}", d, wilcoxon(d).pvalue)
for a, b_ in (("tcshot", "shot"), ("tcshot", "source")):
    ds = [units("s", a, C, dd) - units("s", b_, C, dd) for dd in (2, 4, 6)]; ps = [wilcoxon(x).pvalue for x in ds]
    for dd, x, p, q in zip((2, 4, 6), ds, ps, holm(ps)): rep(f"S D={dd} {a}-{b_}", x, p, q)
for dd in (2, 4, 6):
    print("S means D", dd, {m: round(100 * units("s", m, C, dd).mean(), 2) for m in ("source", "shot", "tcshot")})
B = {bb: {m: units("b", m, [(bb, r) for r in RF]) for m in ("source", "shot", "tcshot")} for bb in ("mmTPG-R", "Tesla-R")}
for bb in B: print("B means", bb, {m: round(100 * v.mean(), 2) for m, v in B[bb].items()})
ds = [B[bb]["tcshot"] - B[bb]["shot"] for bb in B]; ps = [wilcoxon(x).pvalue for x in ds]
for bb, x, p, q in zip(B, ds, ps, holm(ps)): rep(f"B1 {bb}", x, p, q)
t = [(bb, m) for bb in B for m in ("shot", "tcshot")]; ds = [B[bb][m] - B[bb]["source"] for bb, m in t]; ps = [wilcoxon(x).pvalue for x in ds]
for (bb, m), x, p, q in zip(t, ds, ps, holm(ps)): rep(f"B2 {bb} {m}-source", x, p, q)

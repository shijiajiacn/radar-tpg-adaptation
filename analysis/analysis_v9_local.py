"""Local (zero-GPU) analyses on verified v8 / v9 / v9b prediction streams.

A. Flip-rate hypothesis (written in INNOVATION_ROADMAP.md on 2026-12-08, before any v8/v9 data existed):
   the label-free flip rate of the source model on the target stream (share of adjacent windows in the same recording
   whose predicted class differs) is positively related to the TC-SHOT - SHOT gain.
   Tested on: v8 leave-one-scene-out (development, recordings_v5), v9 single-scene transfer (12 ordered pairs,
   independent of the original observation), Pantomime (v9 office/open + v9b industrial/restaurant).
   Mechanism columns (need labels): short-run error share = share of source errors lying in error runs <= 2 windows;
   majority-vote gain = accuracy of the +/-2 window majority minus window accuracy.
B. Label-free gating rule: use TC-SHOT if flip rate > tau else SHOT; tau fixed on v8, applied to v9-E and Pantomime.
C. Scene-level statistics: per-scene means, exact sign-flip permutation over scenes, leave-one-scene-out jackknife.
Unit everywhere: inductive window accuracy with causal smoothing k = 5 (as the pre-registered analyses)."""
import itertools, sys
import numpy as np
from scipy.stats import spearmanr, wilcoxon
sys.stdout.reconfigure(encoding="utf-8")
V8, V9, V9B = "v8res/runs_v8", "v9res/own/runs_v9", "v9res/pantomime/runs_v9"
V9BB = "v9bres/pantomime/runs_v9b"
BB, RF = ("PN-GRU", "PCT-4D"), ("median", "tdasc")
_cache = {}


def load(p):
    if p not in _cache:
        z = np.load(p, allow_pickle=False); _cache[p] = (z["prob"].astype(float), z["y"], z["rec"], z["start"])
    return _cache[p]


def order(rec, st):
    out = []
    for r in np.unique(rec):
        i = np.where(rec == r)[0]; out.append(i[np.argsort(st[i], kind="stable")])
    return out


def sm_acc(p, k=5):
    P, y, rec, st = load(p); ok = 0
    for i in order(rec, st):
        c = np.vstack([np.zeros((1, P.shape[1])), np.cumsum(P[i], 0)])
        pr = np.array([(c[j + 1] - c[max(0, j - k + 1)]).argmax() for j in range(len(i))])
        ok += (pr == y[i]).sum()
    return ok / len(y)


def diag(p):
    """flip rate (label-free), short-run error share, majority-vote gain, raw source accuracy."""
    P, y, rec, st = load(p); pred = P.argmax(1); fl = n = 0; short = err = 0; maj = 0
    for i in order(rec, st):
        q, t = pred[i], y[i]; fl += (q[1:] != q[:-1]).sum(); n += len(q) - 1
        e = q != t; j = 0
        while j < len(e):
            if e[j]:
                k = j
                while k < len(e) and e[k]: k += 1
                L = k - j; err += L; short += L if L <= 2 else 0; j = k
            else:
                j += 1
        maj += sum(np.bincount(q[max(0, j - 2):j + 3], minlength=P.shape[1]).argmax() == t[j] for j in range(len(q)))
    return fl / max(n, 1), short / max(err, 1), maj / len(y) - (pred == y).mean(), (pred == y).mean()


def sp(x, y):
    r, p = spearmanr(x, y); return f"rho = {r:+.2f} (p = {p:.2g}, n = {len(x)})"


# ------------------------------------------------------------------ collect units
U = []   # dict(set, key..., flip, short, maj, src, gain, shot, tcshot)
for b, r, f, s in itertools.product(BB, RF, range(4), range(5)):
    src = f"{V8}/a_main_src/{b}__{r}__o{f}__s{s}/test_predictions.npz"
    sh, tc = (f"{V8}/a_main_tta/{m}__{b}__{r}__o{f}__s{s}/adapt_predictions_inductive.npz" for m in ("shot", "tcshot"))
    fl, so, mg, sa = diag(src); a1, a2 = sm_acc(sh), sm_acc(tc)
    U.append(dict(set="v8", b=b, r=r, tr=-1, te=f, s=s, flip=fl, short=so, maj=mg, src=sa, shot=a1, tcshot=a2, gain=a2 - a1))
for r, i, j, s in itertools.product(RF, range(4), range(4), range(3)):
    if i == j: continue
    src = f"{V9}/e_src/PN-GRU__{r}__t{i}__o{j}__s{s}/test_predictions.npz"
    sh, tc = (f"{V9}/e_adapt/{m}__PN-GRU__{r}__t{i}__o{j}__s{s}/adapt_predictions_inductive.npz" for m in ("shot", "tcshot"))
    fl, so, mg, sa = diag(src); a1, a2 = sm_acc(sh), sm_acc(tc)
    U.append(dict(set="E", b="PN-GRU", r=r, tr=i, te=j, s=s, flip=fl, short=so, maj=mg, src=sa, shot=a1, tcshot=a2, gain=a2 - a1))
for b, f, s in itertools.product(BB, range(4), range(5)):
    base = V9B if f < 2 else V9BB
    src = f"{base}/f_main_src/{b}__median__o{f}__s{s}/test_predictions.npz"
    sh, tc = (f"{base}/f_main/{m}__{b}__median__o{f}__s{s}/adapt_predictions_inductive.npz" for m in ("shot", "tcshot"))
    fl, so, mg, sa = diag(src); a1, a2 = sm_acc(sh), sm_acc(tc)
    U.append(dict(set="PM", b=b, r="median", tr=-1, te=f, s=s, flip=fl, short=so, maj=mg, src=sa, shot=a1, tcshot=a2, gain=a2 - a1))
col = lambda L, k: np.array([u[k] for u in L])

# ------------------------------------------------------------------ A
print("A. flip rate vs TC-SHOT - SHOT gain")
for name in ("v8", "E", "PM"):
    L = [u for u in U if u["set"] == name]
    print(f"  {name:3s}: flip {100*col(L,'flip').mean():.1f}% | short-run error share {100*col(L,'short').mean():.0f}% | majority gain "
          f"{100*col(L,'maj').mean():+.2f} pp | src {100*col(L,'src').mean():.1f} | gain {100*col(L,'gain').mean():+.2f} pp")
    for k in ("flip", "short", "maj", "src"):
        print(f"       Spearman({k}, gain) {sp(col(L,k), col(L,'gain'))}")
# E at pair level (12 independent-ish units) and per front end
E = [u for u in U if u["set"] == "E"]
pairs = [(i, j) for i in range(4) for j in range(4) if i != j]
pf = np.array([np.mean([u["flip"] for u in E if (u["tr"], u["te"]) == p]) for p in pairs])
pg = np.array([np.mean([u["gain"] for u in E if (u["tr"], u["te"]) == p]) for p in pairs])
ps = np.array([np.mean([u["short"] for u in E if (u["tr"], u["te"]) == p]) for p in pairs])
print(f"  E pair level: Spearman(flip, gain) {sp(pf, pg)}; Spearman(short-run share, gain) {sp(ps, pg)}")
for r in RF:
    L = [u for u in E if u["r"] == r]; print(f"  E {r}: Spearman(flip, gain) {sp(col(L,'flip'), col(L,'gain'))}")
for p, a, g in sorted(zip(pairs, pf, pg), key=lambda t: t[1]):
    print(f"     H{p[0]+1}->H{p[1]+1}: flip {100*a:5.1f}%  gain {100*g:+6.2f} pp")
ALL = U
print(f"  pooled (v8 + E + PM): Spearman(flip, gain) {sp(col(ALL,'flip'), col(ALL,'gain'))}")
# within-set rank correlation of between-unit differences: residualise set means
res = lambda k: np.concatenate([col([u for u in U if u['set'] == n], k) - col([u for u in U if u['set'] == n], k).mean() for n in ("v8", "E", "PM")])
print(f"  pooled, set means removed: Spearman(flip, gain) {sp(res('flip'), res('gain'))}")

# ------------------------------------------------------------------ B
print("\nB. label-free gate: TC-SHOT if flip > tau else SHOT (tau fixed on v8)")
V8U = [u for u in U if u["set"] == "v8"]
taus = np.unique(np.round(col(V8U, "flip"), 4))
best = max(taus, key=lambda t: np.mean([u["tcshot"] if u["flip"] > t else u["shot"] for u in V8U]))
tau = float(np.min(taus)) - 1e-9 if np.mean([u["tcshot"] for u in V8U]) >= np.mean([u["tcshot"] if u["flip"] > best else u["shot"] for u in V8U]) else float(best)
print(f"  tau chosen on v8 = {tau:.4f}")
for name in ("v8", "E", "PM"):
    L = [u for u in U if u["set"] == name]
    g = np.mean([u["tcshot"] if u["flip"] > tau else u["shot"] for u in L])
    print(f"  {name:3s}: always SHOT {100*col(L,'shot').mean():.2f} | always TC-SHOT {100*col(L,'tcshot').mean():.2f} | gated {100*g:.2f} "
          f"| TC-SHOT used in {sum(u['flip'] > tau for u in L)}/{len(L)} | oracle {100*np.mean(np.maximum(col(L,'shot'), col(L,'tcshot'))):.2f}")
    lo = [u for u in L if u["flip"] <= np.median(col(L, "flip"))]; hi = [u for u in L if u["flip"] > np.median(col(L, "flip"))]
    print(f"       gain in low-flip half {100*col(lo,'gain').mean():+.2f} pp, high-flip half {100*col(hi,'gain').mean():+.2f} pp")

# ------------------------------------------------------------------ C
print("\nC. scene-level statistics (own data)")
def perm_scene(v):
    v = np.asarray(v); obs = abs(v.mean()); sg = list(itertools.product((1, -1), repeat=len(v)))
    return np.mean([abs((np.array(s) * v).mean()) >= obs - 1e-12 for s in sg])
def own(m, b, r, f, s):
    if m == "source": return f"{V8}/a_main_src/{b}__{r}__o{f}__s{s}/test_predictions.npz"
    if m in ("aad", "nrc", "sar"): return f"{V9}/d_main/{m}__{b}__{r}__o{f}__s{s}/adapt_predictions_inductive.npz"
    return f"{V8}/a_main_tta/{m}__{b}__{r}__o{f}__s{s}/adapt_predictions_inductive.npz"
A = {(m, b, r, f, s): sm_acc(own(m, b, r, f, s)) for m in ("source", "shot", "tcshot", "nrc", "aad", "sar") for b, r, f, s in itertools.product(BB, RF, range(4), range(5))}
print("  per-scene mean accuracy (2 backbones x 2 front ends x 5 seeds):")
for m in ("source", "shot", "nrc", "aad", "sar", "tcshot"):
    print(f"    {m:7s}: " + "  ".join(f"H{f+1} {100*np.mean([A[(m,b,r,f,s)] for b,r,s in itertools.product(BB,RF,range(5))]):.2f}" for f in range(4)))
for m in ("shot", "nrc", "aad", "sar"):
    d = np.array([np.mean([A[("tcshot", b, r, f, s)] - A[(m, b, r, f, s)] for b, r, s in itertools.product(BB, RF, range(5))]) for f in range(4)])
    # per (scene, combo) cells: 16 = 4 scenes x 4 backbone/front-end, seeds averaged
    cells = np.array([np.mean([A[("tcshot", b, r, f, s)] - A[(m, b, r, f, s)] for s in range(5)]) for f in range(4) for b, r in itertools.product(BB, RF)])
    print(f"  TC-SHOT - {m:4s}: per scene " + " ".join(f"{100*x:+.2f}" for x in d) + f" | scenes positive {int((d>0).sum())}/4, "
          f"exact scene sign-flip p = {perm_scene(d):.3f} | 16 scene x combo cells positive {int((cells>0).sum())}/16, Wilcoxon p = {wilcoxon(cells).pvalue:.3g}")
print("  leave-one-scene-out jackknife of P1 (TC-SHOT - SHOT, mean over the other 3 scenes):",
      [f"drop H{f+1}: {100*np.mean([A[('tcshot',b,r,g,s)] - A[('shot',b,r,g,s)] for b,r,s,g in itertools.product(BB,RF,range(5),range(4)) if g != f]):+.2f}" for f in range(4)])
pdiff = {p: np.mean([u["gain"] for u in E if (u["tr"], u["te"]) == p]) for p in pairs}
print("  P6 jackknife (drop every pair involving scene X): " + ", ".join(
    f"drop H{x+1}: {100*np.mean([v for p, v in pdiff.items() if x not in p]):+.2f} ({sum(v > 0 for p, v in pdiff.items() if x not in p)}/6)" for x in range(4)))
print("  P6 by test scene: " + ", ".join(f"H{j+1} {100*np.mean([v for p, v in pdiff.items() if p[1] == j]):+.2f}" for j in range(4))
      + " | by training scene: " + ", ".join(f"H{i+1} {100*np.mean([v for p, v in pdiff.items() if p[0] == i]):+.2f}" for i in range(4)))

# ------------------------------------------------------------------ A2: partial rank correlation controlling source accuracy
from scipy.stats import rankdata, pearsonr
def partial(L, x, y, z):
    rx, ry, rz = (rankdata(col(L, k)) for k in (x, y, z))
    res = lambda a: a - np.polyval(np.polyfit(rz, a, 1), rz)
    return pearsonr(res(rx), res(ry))
print("\nA2. partial Spearman(flip, gain | source accuracy) and (source accuracy, gain | flip)")
for name in ("v8", "E", "PM"):
    L = [u for u in U if u["set"] == name]
    r1, p1 = partial(L, "flip", "gain", "src"); r2, p2 = partial(L, "src", "gain", "flip")
    print(f"  {name:3s}: flip|src rho = {r1:+.2f} (p = {p1:.2g}); src|flip rho = {r2:+.2f} (p = {p2:.2g})")

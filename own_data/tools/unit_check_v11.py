"""v11 unit checks. Run from the package root (radar_gesture_v4, or radar_gesture_pantomime with --pantomime).
  --local      numpy-only checks (no torch, no data)
  (default)    + torch implementation against the numpy reference, parameter sets of both backbones on real source
               models, augmented-view reproducibility, and the analysis on synthetic predictions (own package only)."""
import argparse, json, os, sys, tempfile
import numpy as np

sys.path.insert(0, os.getcwd())
ap = argparse.ArgumentParser(); ap.add_argument("--local", action="store_true"); ap.add_argument("--pantomime", action="store_true")
A = ap.parse_args()
here = os.path.dirname(os.path.abspath(__file__))
if A.local:
    sys.path.insert(0, os.path.join(here, ".."))
from src import roid_core_v11 as C  # noqa: E402


def ok(msg):
    print("ok  ", msg, flush=True)


rng = np.random.RandomState(0)
# ---------------------------------------------------------------------------------------------- numpy core
z = rng.randn(6, 4) * 2
p = C.softmax(z); pc = np.clip(p, 0, 0.99)
man = -np.array([sum(pc[i, c] * np.log(pc[i, c] / (pc[i].sum() - pc[i, c]) + 1e-5) for c in range(4)) for i in range(6)])
# the official code uses 1 - p instead of sum_{j != c} p_j; identical whenever no probability is clipped
if (p <= 0.99).all():
    assert np.allclose(C.slr(z), man, atol=1e-6)
ok("SLR = -sum_c p_c log(p_c / sum_{j!=c} p_j) (no clipping case)")
zz = np.array([[20.0, 0, 0, 0]]); assert np.isfinite(C.slr(zz)).all()
ok("SLR finite for a confident sample (clip 0.99)")
pe = np.full(4, 0.25)
w, keep = C.weights_and_mask(z, pe)
wd = C.minmax(1 - (p @ pe) / (np.linalg.norm(p, axis=1) * np.linalg.norm(pe)))
assert np.array_equal(keep, wd >= wd.mean()) and keep.any() and (~keep).any() and (w[~keep] == 0).all()
wc = C.minmax((p * np.log(p)).sum(1))
assert np.allclose(w[keep], np.exp(wd * wc / C.TAU)[keep]) and (w[keep] >= 1).all() and (w[keep] <= np.exp(3) + 1e-9).all()
ok("weights exp(w_div w_cert / tau) in [1, e^3], diversity mask drops w_div < mean")
w1, k1 = C.weights_and_mask(np.zeros((5, 4)), pe)
assert np.isfinite(w1).all() and k1.all() and np.allclose(w1, 1)
ok("constant batch: no NaN (weights 1, all kept)")
t = C.sce(z, z); ent = -(p * np.log(p)).sum(1); assert np.allclose(t, ent)
ok("SCE(x, x) = entropy")
pa = np.vstack([np.tile([0.7, 0.1, 0.1, 0.1], (30, 1)), np.tile([0.1, 0.7, 0.1, 0.1], (10, 1))])
ph = pa.mean(0); g = max(1 / 40, 1 / 4) / ph.max(); sp = (ph + g) / (1 + 4 * g)
assert np.allclose(C.smoothed_prior(pa, 4), sp) and np.isclose(sp.sum(), 1)
q = C.prior_correct(np.full((3, 4), 0.25), pa); assert np.allclose(q.sum(1), 1) and np.allclose(q[0], sp, atol=1e-6)
q2 = C.prior_correct(np.tile([0.3, 0.3, 0.2, 0.2], (2, 1)), np.full((50, 4), 0.25)); assert np.allclose(q2, [[0.3, 0.3, 0.2, 0.2]] * 2, atol=1e-6)
ok("prior correction = paper eq. 6 (uniform prior leaves predictions unchanged, sums to 1)")
L0 = C.roid_loss(z, z[keep] + 0.1, pe, 32)
assert np.isfinite(L0)
ok("reference loss finite")
if A.local:
    print("UNIT CHECK V11 (local, numpy only) PASSED"); sys.exit(0)

# ---------------------------------------------------------------------------------------------- torch
import torch  # noqa: E402
import torch.nn as nn  # noqa: E402
from src import roid_v11 as R  # noqa: E402
from src.data import Recordings, WindowDataset, eval_windows, NUM_CLASSES  # noqa: E402
from src.models import build_model  # noqa: E402
from src.tta import tent_prepare  # noqa: E402
from src import train as T  # noqa: E402

zt = torch.tensor(z, dtype=torch.float64)
assert np.allclose(R.slr_t(zt).numpy(), C.slr(z), atol=1e-8)
assert np.allclose(R.sce_t(zt + 0.3, zt).numpy(), C.sce(z + 0.3, z), atol=1e-8)
wt, kt, pbar = R.roid_step_loss(zt, torch.tensor(pe))
assert np.array_equal(kt.numpy(), keep) and np.allclose(wt.numpy(), w, atol=1e-8)
assert np.allclose(pbar.numpy(), 0.9 * pe + 0.1 * p.mean(0))
ok("torch SLR / SCE / weights / mask / running class vector = numpy reference")
la = zt[kt] + 0.1
Lt = (R.slr_t(zt)[kt] * wt[kt]).sum() / 32 + (R.sce_t(la, zt[kt]) * wt[kt]).sum() / 32
assert np.isclose(float(Lt), C.roid_loss(z, z[keep] + 0.1, pe, 32), atol=1e-8)
ok("torch total loss = numpy reference")
lin = nn.Linear(3, 2); p0 = [q.detach().clone() for q in lin.parameters()]
with torch.no_grad():
    for q in lin.parameters():
        q.add_(1.0)
    for q, q0 in zip(lin.parameters(), p0):
        q.mul_(C.ALPHA).add_(q0, alpha=1 - C.ALPHA)
assert all(torch.allclose(q, q0 + 0.99) for q, q0 in zip(lin.parameters(), p0))
ok("weight ensembling theta <- 0.99 theta + 0.01 theta_source")

# real source models: parameter sets and the augmented view
if A.pantomime:
    src = {b: f"runs_v9b/f_main_src/{b}__median__o3__s0" for b in ("PN-GRU", "PCT-4D")}
else:
    src = {"PN-GRU": "runs_v8/a_main_src/PN-GRU__tdasc__o0__s0", "PCT-4D": "runs_v8/a_main_src/PCT-4D__median__o1__s0"}
for b, d in src.items():
    ra = json.load(open(d + "/run.json"))
    m, mode = build_model(b, NUM_CLASSES)
    m.load_state_dict(torch.load(d + "/best.pt", map_location="cpu")["state_dict"])
    params = tent_prepare(m)
    n_all = sum(q.numel() for q in m.parameters()); n_tr = sum(q.numel() for q in params)
    kinds = {type(mm).__name__ for mm in m.modules() if any(q is pp for q in mm.parameters(recurse=False) for pp in params)}
    assert 0 < n_tr < 0.05 * n_all, (n_tr, n_all)
    assert kinds <= {"BatchNorm1d", "BatchNorm2d", "LayerNorm", "GroupNorm"}, kinds
    ok(f"{b}: ROID updates {n_tr} of {n_all} parameters ({sorted(kinds)})")
    rec = Recordings(ra["data"]); _, _, te = T.splits(rec, __import__("argparse").Namespace(**ra))
    items = eval_windows(rec, te)[:8]
    kw = dict(ref=ra["ref"], v0=ra["v0"], horizon=ra["horizon"])
    ds = R.PairDataset(WindowDataset(rec, mode, items=items, **kw), WindowDataset(rec, mode, items=items, augment=True, aug="base", **kw), 0, 1)
    x1, a1, _ = ds[3]; x2, a2, _ = ds[3]
    assert torch.equal(x1, x2) and torch.equal(a1, a2) and not torch.equal(x1, a1)
    a3 = R.PairDataset(ds.clean, ds.aug, 0, 2)[3][1]; assert not torch.equal(a1, a3)
    ok(f"{b}: augmented view reproducible per (seed, round, index), differs from the clean window and across rounds")

if not A.pantomime:
    # analysis on synthetic predictions: perfect TC-SHOT, chance ROID -> P11 BETTER
    from src import aggregate_v11 as G
    yy = np.repeat(np.arange(8), 10); rec_ = np.repeat(np.arange(8), 10); st = np.tile(np.arange(10) * 25, 8)
    eye = np.eye(8)[yy]
    assert G.smooth_acc(eye, yy, rec_, st) == 1.0
    sh = np.roll(eye, 1, axis=1); assert G.smooth_acc(sh, yy, rec_, st) == 0.0
    mix = eye.copy(); mix[5] = np.roll(eye[5], 1); assert G.smooth_acc(mix, yy, rec_, st) == 1.0   # one error, smoothed away
    d = np.linspace(0.01, 0.05, 20); assert G.verdict(d, G.wil(d)) == "BETTER" and G.verdict(-d, G.wil(-d)) == "WORSE"
    ok("analysis: smoothing, verdicts")
print("UNIT CHECK V11 PASSED" + (" (Pantomime)" if A.pantomime else ""))

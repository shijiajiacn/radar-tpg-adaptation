"""Unit checks for the v5 additions (run from the package root). Must end with ALL CHECKS PASSED."""
import os, sys
sys.path.insert(0, os.getcwd())
import numpy as np
import torch

from src import v5  # noqa: F401
from src.data import Recordings, WindowDataset, eval_windows, reference, tilt_matrix, NUM_CLASSES
from src.models import build_model
from src.robust_eval import ego_v, wrapq, DV
from src.tta import tent_prepare, last_linear, has_bn

ok_all = True


def check(name, cond, info=""):
    global ok_all
    ok_all &= bool(cond)
    print(f"{'PASS' if cond else 'FAIL'}  {name} {info}")


rng = np.random.RandomState(0)
body = np.c_[rng.randn(60) * 0.15, 7.7 + rng.randn(60) * 0.05, rng.randn(60) * 0.5]
arm = np.c_[0.4 + rng.randn(30) * 0.1, 7.6 + rng.randn(30) * 0.05, 0.3 + rng.randn(30) * 0.2]
xyz = np.r_[body, arm].astype(np.float32)
p = np.c_[xyz, rng.randn(90).astype(np.float32) * 0.5, np.linspace(0, 0.99, 90).astype(np.float32)]
f0, _ = reference(p, "pca")
fm, _ = reference(p, "median")
errs, errm = [], []
for el, az in ((15, 0), (-20, 10), (5, -15)):
    R = tilt_matrix(el, az)
    q = p.copy(); q[:, :3] = (xyz.astype(np.float64) @ R.T).astype(np.float32)
    errs.append(np.abs(reference(q, "pca")[0][:, :3] - f0[:, :3]).max() * 3.0)
    errm.append(np.abs(reference(q, "median")[0][:, :3] - fm[:, :3]).max() * 3.0)
check("1 pca front end is invariant to mounting rotations", max(errs) < 0.01, f"(max coord change {max(errs):.4f} m)")
check("2 median front end is NOT invariant (sanity)", max(errm) > 0.1, f"(max coord change {max(errm):.3f} m)")
v = (np.arange(-48, 48) * DV).astype(np.float32)
pts = np.c_[rng.randn(96) * 0.3, 7.7 + rng.randn(96) * 0.1, rng.randn(96) * 0.3].astype(np.float32)
vr = ego_v(pts, v, "comp", 1.0, 0.0)
check("3 exact ego compensation restores the velocity to within one 0.0927 m/s bin (wrap-aware)",
      np.abs(wrapq(vr - v)).max() <= DV + 1e-4, f"(max {np.abs(wrapq(vr - v)).max():.4f})")
check("4 uncompensated ego speed 1 m/s moves static points out of |v|<0.15",
      np.abs(ego_v(pts, np.zeros(96, np.float32), "raw", 1.0, 0.0)).min() > 0.15)
rec = Recordings("data/recordings.npz")
items = eval_windows(rec, [0, 1])[:4]
ds = WindowDataset(rec, "seq", "tdasc", items=items, augment=True, aug="tilt20", random_windows=False)
x, y, _ = ds[0]
check("5 tilt20 augmentation produces a valid sample", torch.isfinite(x).all().item(), f"{tuple(x.shape)}")
for b in ("PN-GRU", "PCT-4D"):
    m, _ = build_model(b, NUM_CLASSES)
    n = sum(p_.numel() for p_ in tent_prepare(m))
    check(f"6 {b}: TENT adapts only normalisation parameters", 0 < n < 0.05 * sum(p_.numel() for p_ in m.parameters()), f"({n} params)")
    check(f"7 {b}: SHOT classifier = last linear with {NUM_CLASSES} outputs", last_linear(m).out_features == NUM_CLASSES)
    check(f"8 {b}: AdaBN applicability = has BatchNorm", has_bn(m) == (b == "PCT-4D"))
print("ALL CHECKS PASSED" if ok_all else "SOME CHECKS FAILED")
if not ok_all:
    sys.exit(1)

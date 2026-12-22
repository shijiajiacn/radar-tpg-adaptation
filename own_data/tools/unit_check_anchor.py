"""Unit checks for the v4 front end (run from the package root: python tools/unit_check_anchor.py). Prints PASS/FAIL lines."""
import os, sys
sys.path.insert(0, os.getcwd())
import numpy as np
from src.data import apply_anchor, tilt_matrix, reference, Recordings, WindowDataset, eval_windows, POOL_MIN

ok_all = True


def check(name, cond, info=""):
    global ok_all
    ok_all &= bool(cond)
    print(f"{'PASS' if cond else 'FAIL'}  {name} {info}")


rng = np.random.RandomState(0)
def sph(az, el, r):
    az, el = np.radians(az), np.radians(el)
    return np.stack([r * np.cos(el) * np.sin(az), r * np.cos(el) * np.cos(az), r * np.sin(el)], -1)
torso = sph(5 + rng.randn(30) * 0.5, -12 + rng.randn(30) * 0.5, 7.7 + rng.randn(30) * 0.02).astype(np.float32)
arm = sph(5 + rng.randn(40) * 3, 3 + rng.randn(40) * 3, 7.7 + rng.randn(40) * 0.05).astype(np.float32)
xyz = np.concatenate([torso, arm])
q = apply_anchor(xyz, torso)
check("1 static points map to the origin", np.abs(q[:30]).mean() < 0.1, f"(mean |coord| {np.abs(q[:30]).mean():.3f} m)")
arm_el = np.degrees(np.arctan2(q[30:, 2], q[30:, 1] + 7.7)).mean()
check("2 arm elevation relative to torso recovered (~15 deg)", abs(arm_el - 15) < 1.5, f"({arm_el:.2f} deg)")
for deg in (-15, 10, 20):
    R = tilt_matrix(deg, 3.0)
    qt = apply_anchor((xyz.astype(np.float64) @ R.T).astype(np.float32), (torso.astype(np.float64) @ R.T).astype(np.float32))
    raw = np.abs((xyz.astype(np.float64) @ R.T) - xyz).max()
    check(f"3 tilt {deg:+d} deg: anchored change < 10% of raw change", np.abs(qt - q).max() < 0.1 * raw,
          f"({np.abs(qt - q).max():.3f} vs {raw:.3f} m)")
p = np.concatenate([xyz, np.r_[np.zeros(30), np.ones(40)][:, None].astype(np.float32), np.zeros((70, 1), np.float32)], 1)
f_pool, src = reference(p, "tdasc", 0.15, pool=torso)
check("4 tdasc uses the pool when it has >= POOL_MIN points", src == "pool")
f_small, src2 = reference(p, "tdasc", 0.15, pool=torso[:5])
check("5 tdasc falls back to the window anchor for a small pool", src2 == "window")
f_med, src3 = reference(p[30:], "tdasc", 0.15, pool=None)
check("6 tdasc falls back to the median without static points", src3 == "median")

rec = Recordings("data/recordings.npz")
r = 0; a, b = rec.frame_range(r)
pool = rec.pool(r, a + 300, 400, 0.15)
fid, arr = rec.flat[r]
check("7 pool is causal (no frame >= window end)", np.all(fid[(fid < a + 300)][-1:] < a + 300) and len(pool) == int(((fid < a + 300) & (np.abs(arr[:, 3]) < 0.15)).sum()))
items = eval_windows(rec, list(range(0, len(rec.label), 6)))[::5]
ds = WindowDataset(rec, "seq", "tdasc", items=items, horizon=400, v0=0.15)
srcs = [ds.anchor_source(i) for i in range(len(items))]
frac = {k: srcs.count(k) / len(srcs) for k in set(srcs)}
check("8 real data: most test windows use a converged target pool", frac.get("pool", 0) > 0.8, f"({ {k: round(v, 3) for k, v in frac.items()} })")
dsa = WindowDataset(rec, "seq", "tdasc", items=items[:3], horizon=400, v0=0.15, augment=True, aug="tilt")
x, y, i = dsa[0]
check("9 augmented tdasc sample has the expected shape", tuple(x.shape) == (50, 16, 6), f"{tuple(x.shape)}")
print("ALL CHECKS PASSED" if ok_all else "SOME CHECKS FAILED")

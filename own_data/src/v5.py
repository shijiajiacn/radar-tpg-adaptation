"""v5 additions, applied as a patch on top of the unchanged v4 / B' code (import this module first).

1. Front end `pca` (baseline): canonicalisation by principal axes. The window is centred at its mean and expressed
   in the eigenbasis of its point covariance; the eigenvectors are permuted / sign-flipped (proper rotation) to be as
   close as possible to the radar axes, so the frame is unique and continuous. Label-free, per window, no Doppler.
2. Augmentation `tilt20` (baseline): random mounting rotation of +/-20 deg elevation and +/-10 deg azimuth during
   training (v4 `tilt` uses +/-10 / +/-5). Applied to the window and to the anchor pool, like `tilt`.
Nothing else changes: default behaviour of every v4 code path is identical.
"""
import itertools

import numpy as np

from . import data as D
from . import train as T

# ----------------------------------------------------------------------------------------------------- pca front end
_PERMS = [np.eye(3)[:, list(p)] for p in itertools.permutations(range(3))]
_SIGNS = [np.diag(s) for s in itertools.product((1.0, -1.0), repeat=3)]


def pca_frame(xyz):
    """Rotation matrix M (columns = canonical axes in radar coordinates), proper and closest to identity."""
    c = xyz - xyz.mean(0)
    if len(c) < 5:
        return np.eye(3)
    _, E = np.linalg.eigh(np.cov(c.T.astype(np.float64)))
    best, bt = np.eye(3), -np.inf
    for P in _PERMS:
        for S in _SIGNS:
            M = E @ P @ S
            if np.linalg.det(M) > 0 and np.trace(M) > bt:
                best, bt = M, np.trace(M)
    return best


_orig_reference = D.reference


def reference(p, ref, v0=0.15, pool=None):
    if ref != "pca":
        return _orig_reference(p, ref, v0, pool)
    if len(p) == 0:
        return np.zeros((0, D.FEAT_DIM), np.float32), "median"
    xyz, v, t = p[:, :3].astype(np.float64), p[:, 3], p[:, 4:5]
    c = (xyz - xyz.mean(0)) @ pca_frame(xyz)      # mean (not median): rotation-equivariant, consistent with the PCA
    return np.concatenate([c / D.SCALE, (v / D.V_SCALE)[:, None], t], 1).astype(np.float32), "median"


D.reference = reference
if "pca" not in D.REFS:
    D.REFS.append("pca")              # same list object as train.py's --ref choices


# --------------------------------------------------------------------------------------------- tilt20 augmentation
_orig_window = D.WindowDataset.window


def window(self, i, rng):
    if not (self.augment and self.aug == "tilt20"):
        return _orig_window(self, i, rng)
    r, s = self.items[i]
    L = self.W
    if self.random_windows:
        a, b = self.rec.frame_range(r)
        L = int(round(self.W * rng.uniform(0.8, 1.2)))
        s = rng.randint(a, max(a, b - L + 1) + 1)
    p = self.rec.window_points(r, s, L)
    pool = self.rec.pool(r, s + L, self.horizon, self.v0) if self.ref == "tdasc" else None
    R = D.tilt_matrix(rng.uniform(-20, 20), rng.uniform(-10, 10))
    if len(p):
        p = p.copy(); p[:, :3] = (p[:, :3].astype(np.float64) @ R.T).astype(np.float32)
    if pool is not None and len(pool):
        pool = (pool.astype(np.float64) @ R.T).astype(np.float32)
    if len(p):
        p = p[rng.rand(len(p)) > 0.1]
    return r, p, pool


D.WindowDataset.window = window

_orig_add_args = T.add_args


def add_args(ap):
    _orig_add_args(ap)
    for a in ap._actions:
        if a.dest == "aug":
            a.choices = ["base", "tilt", "tilt20"]


T.add_args = add_args

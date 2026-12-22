"""v7 run-time patches (import AFTER src.v5). Nothing changes unless a setter is called.
set_mount(el, az): every NON-augmented window (evaluation, adaptation targets, source predictions) and its T-DASC
                   pool are rotated as if the radar were re-mounted (same rotation as v5 robust_eval --mode mount).
set_stitch(mode, seed): TC-SHOT's pseudo-labelling sees the target windows as one stitched stream (src/stitch.py):
                   temporal neighbours / smoothing / filter cross recording boundaries (gesture changes).
"""
import numpy as np

from . import v5  # noqa: F401
from . import data as D
from . import tcshot as TC
from .stitch import stitch_order

STATE = {"mount": None, "stitch": "none", "seed": 0}

_orig_window = D.WindowDataset.window


def _window(self, i, rng):
    r, p, pool = _orig_window(self, i, rng)
    if STATE["mount"] is not None and not self.augment:
        R = D.tilt_matrix(*STATE["mount"])
        if len(p):
            p = p.copy(); p[:, :3] = (p[:, :3].astype(np.float64) @ R.T).astype(np.float32)
        if pool is not None and len(pool):
            pool = (pool.astype(np.float64) @ R.T).astype(np.float32)
    return r, p, pool


D.WindowDataset.window = _window

_orig_tc_pseudo = TC.tc_pseudo


def _tc_pseudo(F, P, items, n_classes, h, use_filter):
    if STATE["stitch"] == "none":
        return _orig_tc_pseudo(F, P, items, n_classes, h, use_filter)
    perm = stitch_order(items, STATE["stitch"], STATE["seed"])
    keys = [(0, j) for j in range(len(perm))]
    lab_p, keep_p = _orig_tc_pseudo(F[perm], P[perm], keys, n_classes, h, use_filter)
    lab = np.empty_like(lab_p); keep = np.empty_like(keep_p)
    lab[perm] = lab_p; keep[perm] = keep_p
    return lab, keep


TC.tc_pseudo = _tc_pseudo


def set_mount(el, az):
    STATE["mount"] = (float(el), float(az))


def set_stitch(mode, seed):
    STATE["stitch"], STATE["seed"] = mode, int(seed)

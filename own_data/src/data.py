"""Data handling for the v4 pipeline study (calibrate -> represent -> adapt).

Source: data/recordings.npz (486 recordings of 8 gestures in 4 sessions H1-H4). Each recording is a stream of 40-ms
radar frames; each frame holds a few detections [x, y, z, v] in the radar frame (x lateral, y boresight, z up; metres)
where v is the radial Doppler velocity in m/s (labelled "intensity" in the original PCD files).

A sample is a 4-s window (W = 100 frames). Spatial reference (front end) of a window:
  median   coordinates minus the window median (v2 behaviour; removes mounting offset AND absolute direction)
  anchor   v3 per-window Doppler anchor: the near-static detections (|v| < v0) of THIS window define the anchor
  tdasc    T-DASC, target-level causal Doppler anchor: the anchor is the median direction / range of all near-static
           detections of the current target in the last `horizon` frames up to the END of the current window
           (causal: no future frames). If that pool has < POOL_MIN points, fall back to the window anchor, then to the
           window median. horizon = -1 means "from the start of the stream".
For anchor / tdasc all points are rotated about the radar origin so that the anchor lies on boresight and the anchor
range is subtracted. Per-point features: [x, y, z]/SCALE, v/V_SCALE, t in [0, 1).
"""
import numpy as np
import torch
from torch.utils.data import Dataset

CLASS_NAMES = ["lane change", "straight ahead", "left turn waiting", "left turn", "pull over", "stop", "slow down", "right turn"]
NUM_CLASSES = 8
SCALE, V_SCALE = 3.0, 4.5
W_DEFAULT, STEP, K, N_POINTS = 100, 2, 16, 256
POOL_MIN = 20
REFS = ["median", "anchor", "tdasc"]
FEAT_DIM = 5


# ----------------------------------------------------------------------------- geometry
def directions(xyz):
    r = np.linalg.norm(xyz, axis=1) + 1e-9
    return np.arctan2(xyz[:, 0], xyz[:, 1]), np.arcsin(np.clip(xyz[:, 2] / r, -1, 1)), r


def rot_z(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]], np.float64)


def rot_x(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[1, 0, 0], [0, c, -s], [0, s, c]], np.float64)


def tilt_matrix(el_deg, az_deg=0.0):
    return rot_x(np.radians(el_deg)) @ rot_z(np.radians(-az_deg))


def apply_anchor(xyz, ref_pts):
    """Rotate xyz so that the median direction of ref_pts lies on boresight; subtract the median range."""
    az, el, r = directions(ref_pts.astype(np.float64))
    R = rot_x(-np.median(el)) @ rot_z(np.median(az))
    q = xyz.astype(np.float64) @ R.T
    q[:, 1] -= np.median(r)
    return q.astype(np.float32)


def reference(p, ref, v0=0.15, pool=None):
    """p: (M,5) raw window points [x, y, z, v(m/s), t]; pool: (P,3) raw static points of the target (tdasc only).
    Returns (features (M,5), source of the anchor: 'pool' | 'window' | 'median')."""
    if len(p) == 0:
        return np.zeros((0, FEAT_DIM), np.float32), "median"
    xyz, v, t = p[:, :3], p[:, 3], p[:, 4:5]
    src = "median"
    if ref == "median":
        c = xyz - np.median(xyz, 0)
    else:
        st = np.abs(v) < v0
        if ref == "tdasc" and pool is not None and len(pool) >= POOL_MIN:
            c, src = apply_anchor(xyz, pool), "pool"
        elif st.sum() >= 3:
            c, src = apply_anchor(xyz, xyz[st]), "window"
        else:
            c = xyz - np.median(xyz, 0)
    return np.concatenate([c / SCALE, (v / V_SCALE)[:, None], t], 1).astype(np.float32), src


# ----------------------------------------------------------------------------- recordings
class Recordings:
    def __init__(self, path):
        z = np.load(path, allow_pickle=False)
        P, ptr = z["points"], z["rec_ptr"]
        self.label, self.group = z["label"], z["group"]
        self.recs, self.flat = [], []
        for r in range(len(self.label)):
            a = P[ptr[r]:ptr[r + 1]].copy()
            a[:, 3] = np.nan_to_num(a[:, 3], nan=0.0)
            o = np.argsort(a[:, 4], kind="stable"); a = a[o]
            fid = a[:, 4].astype(np.int64)
            ids, starts = np.unique(fid, return_index=True)
            self.recs.append((ids, np.split(a[:, :4], starts[1:])))
            self.flat.append((fid, a[:, :4]))           # all points sorted by frame, for pool queries

    def frame_range(self, r):
        ids = self.recs[r][0]
        return int(ids[0]), int(ids[-1])

    def window_points(self, r, start, length):
        ids, frames = self.recs[r]
        lo, hi = np.searchsorted(ids, start), np.searchsorted(ids, start + length)
        out = [np.concatenate([frames[j], np.full((len(frames[j]), 1), (ids[j] - start) / length, np.float32)], 1)
               for j in range(lo, hi) if len(frames[j])]
        return np.concatenate(out) if out else np.zeros((0, 5), np.float32)

    def pool(self, r, end, horizon, v0):
        """Raw xyz of near-static points of recording r with frame in [end - horizon, end) (horizon -1: from start)."""
        fid, a = self.flat[r]
        lo = 0 if horizon < 0 else np.searchsorted(fid, end - horizon)
        hi = np.searchsorted(fid, end)
        seg = a[lo:hi]
        return seg[np.abs(seg[:, 3]) < v0, :3]


# ----------------------------------------------------------------------------- splits
def split_outer(rec, outer, seed, val_frac=0.2):
    """Final run for outer test session: train/val from the other sessions (val = 20% per class x session, used only
    for checkpoint selection); test = all recordings of the outer session."""
    rng = np.random.RandomState(seed)
    te = np.where(rec.group == outer)[0]; tr, va = [], []
    for c in range(NUM_CLASSES):
        for g in sorted(set(rec.group.tolist()) - {outer}):
            idx = rng.permutation(np.where((rec.label == c) & (rec.group == g))[0]); nv = int(round(val_frac * len(idx)))
            va += idx[:nv].tolist(); tr += idx[nv:].tolist()
    return np.array(sorted(tr)), np.array(sorted(va)), te


def split_inner(rec, outer, val_group):
    """Nested selection: train = the two sessions that are neither `outer` nor `val_group`; validation = `val_group`.
    The outer session is never used."""
    assert val_group != outer
    va = np.where(rec.group == val_group)[0]
    tr = np.where((rec.group != val_group) & (rec.group != outer))[0]
    return tr, va


def eval_windows(rec, idx, W=W_DEFAULT, stride=25):
    """Deterministic sliding windows, in stream order within every recording."""
    out = []
    for r in idx:
        a, b = rec.frame_range(r)
        out += [(int(r), s) for s in (list(range(a, max(a, b - W + 1) + 1, stride)) or [a])]
    return out


# ----------------------------------------------------------------------------- tensors
def to_seq(f, T, rng=None):
    F = f.shape[1]
    out = np.zeros((T, K, F + 1), np.float32)
    if len(f) == 0:
        return out
    step = np.minimum((f[:, -1] * T).astype(int), T - 1)
    for s in range(T):
        q = f[step == s]
        if len(q) > K:
            q = q[(rng.permutation(len(q)) if rng is not None else np.arange(len(q)))[:K]]
        out[s, :len(q), :F] = q; out[s, :len(q), F] = 1.0
    return out


def to_points(f, n, rng):
    if len(f) == 0:
        return np.zeros((n, f.shape[1]), np.float32)
    return f[rng.choice(len(f), n, replace=len(f) < n)].astype(np.float32)


class WindowDataset(Dataset):
    """Windows of recordings as model inputs.
    random_windows=True : training on labelled recordings; each item is a random window (time-warp x U(0.8,1.2)).
    random_windows=False: fixed windows `items` = [(rec, start)] (evaluation, or pseudo-labelled adaptation).
    augment=True        : point dropout 10%, optional mounting tilt (aug='tilt': +/-10 deg elevation, +/-5 deg azimuth,
                          applied to the window AND to the anchor pool), scale U(0.9,1.1) and jitter.
    labels              : optional per-item labels (pseudo-labels); otherwise the recording label.
    test_tilt           : fixed elevation tilt (deg) applied to evaluation windows and their pools (robustness test).
    prefix              : keep only the first fraction of each window (early recognition)."""

    def __init__(self, rec, mode, ref, items=None, rec_idx=None, random_windows=False, augment=False, n_per_rec=16,
                 W=W_DEFAULT, seed=0, aug="base", v0=0.15, horizon=400, labels=None, prefix=1.0, test_tilt=0.0):
        self.rec, self.mode, self.ref, self.W, self.v0, self.horizon = rec, mode, ref, W, v0, horizon
        self.random_windows, self.augment, self.aug = random_windows, augment, aug
        self.labels, self.prefix, self.test_tilt = labels, prefix, test_tilt
        self.T = W // STEP
        self.rng = np.random.RandomState(seed)
        self.items = [(int(r), None) for r in rec_idx for _ in range(n_per_rec)] if random_windows else list(items)

    def __len__(self):
        return len(self.items)

    def window(self, i, rng):
        """Raw window points, raw pool and the rotation applied (for reproducibility of anchors)."""
        r, s = self.items[i]
        L = self.W
        if self.random_windows:
            a, b = self.rec.frame_range(r)
            L = int(round(self.W * rng.uniform(0.8, 1.2)))
            s = rng.randint(a, max(a, b - L + 1) + 1)
        p = self.rec.window_points(r, s, L)
        pool = self.rec.pool(r, s + L, self.horizon, self.v0) if self.ref == "tdasc" else None
        R = None
        if self.augment and self.aug == "tilt":
            R = tilt_matrix(rng.uniform(-10, 10), rng.uniform(-5, 5))
        elif self.test_tilt:
            R = tilt_matrix(self.test_tilt)
        if R is not None:
            if len(p):
                p = p.copy(); p[:, :3] = (p[:, :3].astype(np.float64) @ R.T).astype(np.float32)
            if pool is not None and len(pool):
                pool = (pool.astype(np.float64) @ R.T).astype(np.float32)
        if self.augment and len(p):
            p = p[rng.rand(len(p)) > 0.1]
        if not self.random_windows and self.prefix < 1.0:
            p = p[p[:, 4] < self.prefix]
        return r, p, pool

    def __getitem__(self, i):
        rng = self.rng if self.augment else np.random.RandomState(i)
        r, p, pool = self.window(i, rng)
        f, _ = reference(p, self.ref, self.v0, pool)
        if self.augment and len(f):
            s = rng.uniform(0.9, 1.1, 3)
            f[:, :3] = f[:, :3] * s + np.clip(0.01 * rng.randn(len(f), 3), -0.03, 0.03)
        x = to_seq(f, self.T, rng if self.augment else None) if self.mode == "seq" else to_points(f, N_POINTS, rng)
        y = int(self.labels[i]) if self.labels is not None else int(self.rec.label[r])
        return torch.from_numpy(np.ascontiguousarray(x, np.float32)), y, i

    def anchor_source(self, i):
        """Which anchor a fixed evaluation window uses ('pool' | 'window' | 'median'), without augmentation."""
        r, s = self.items[i]
        p = self.rec.window_points(r, s, self.W)
        pool = self.rec.pool(r, s + self.W, self.horizon, self.v0) if self.ref == "tdasc" else None
        return reference(p, self.ref, self.v0, pool)[1]

"""v8 additions, applied as a patch (import this module first; entry points src/*_v8.py do so).

1. Radar-cube representations from the rebuilt raw ADC (rebuild_v5data, same frames as the point clouds):
   mode 'rd'   : per-frame range-Doppler map after MTI, range bins 72-95 x 96 Doppler bins (dB)
   mode 'ra'   : per-frame range-azimuth map (TDM-compensated 8-element azimuth row, 64-pt FFT, summed over Doppler)
   mode 'fuse' : point-cloud sequence (as PN-GRU input) + range-Doppler sequence, packed into one tensor per step
   A window of W = 100 frames [s, s+W) is sampled at 2W positions and averaged in pairs to T = W / 2 = 50 steps
   (same 2-frame step as the point-cloud sequence). The window tensor is standardised by its own mean / std
   (label-free, per window). Training: random window position and length (x U(0.8, 1.2)) as for point clouds, plus
   10% random step masking. Cube data: memory-mapped rd.npy / ra.npy + index.npz built by run_v8.py --stage prep_cube.
2. Backbones (registered in models.BACKBONES): RD-GRU, RA-GRU (per-frame CNN + 2-layer bidirectional GRU, same GRU
   and head as PN-GRU) and Fuse-GRU (PN-GRU set encoder and RD CNN per step, concatenated, then the same GRU / head).
   GroupNorm only (no BatchNorm), so AdaBN is not applicable, as for PN-GRU.
Default behaviour of every existing mode ('seq', 'pts') is unchanged.
"""
import os
import numpy as np
import torch
import torch.nn as nn

from . import data as D
from .models import BACKBONES
from .models.backbones import SetEncoder

CUBE_MODES = ("rd", "ra", "fuse")
SHAPE = {"rd": (24, 96), "ra": (24, 64)}
PTS_STEP = D.K * (D.FEAT_DIM + 1)                  # 16 x 6 = 96 values per step for the point part of 'fuse'
_C = {}


def cube():
    if _C.get("pid") != os.getpid():                 # (re)open lazily in every process (DataLoader workers)
        d = os.environ.get("V8_CUBE", "data/cube_v8")
        z = np.load(os.path.join(d, "index.npz"), allow_pickle=False)
        _C.clear()
        _C.update(pid=os.getpid(), rd=np.load(os.path.join(d, "rd.npy"), mmap_mode="r"),
                  ra=np.load(os.path.join(d, "ra.npy"), mmap_mode="r"),
                  off=dict(zip(z["cube_id"].tolist(), z["offset"].tolist())),
                  n=dict(zip(z["cube_id"].tolist(), z["n_frames"].tolist())))
    return _C


# ---------------------------------------------------------------------------------------------- recordings
_orig_init = D.Recordings.__init__


def _init(self, path):
    _orig_init(self, path)
    z = np.load(path, allow_pickle=False)
    self.cube_id = z["cube_id"].astype(np.int64) if "cube_id" in z.files else None


D.Recordings.__init__ = _init


def cube_rows(s, L, T, n, off):
    """Rows of the packed cube for a window starting at 1-based frame s with length L frames: 2T equally spaced
    frames (averaged in pairs later), clipped to the recording's frames 1..n."""
    pos = s + np.floor(np.arange(2 * T) * L / (2 * T)).astype(np.int64)
    return np.clip(pos, 1, n) - 1 + off


def cube_window(rec, r, s, L, kind, T):
    if rec.cube_id is None:
        raise SystemExit("cube representations need recordings_v5.npz (field cube_id)")
    c = cube(); cid = int(rec.cube_id[r])
    x = np.asarray(c[kind][cube_rows(s, L, T, c["n"][cid], c["off"][cid])], np.float32).reshape(T, 2, *SHAPE[kind]).mean(1)
    return (x - x.mean()) / (x.std() + 1e-6)


# ---------------------------------------------------------------------------------------------- dataset
_orig_getitem = D.WindowDataset.__getitem__


def _getitem(self, i):
    if self.mode not in CUBE_MODES:
        return _orig_getitem(self, i)
    rng = self.rng if self.augment else np.random.RandomState(i)
    r, s = self.items[i]
    L = self.W
    if self.random_windows:
        a, b = self.rec.frame_range(r)
        L = int(round(self.W * rng.uniform(0.8, 1.2)))
        s = rng.randint(a, max(a, b - L + 1) + 1)
    T = self.T
    parts = []
    if self.mode == "fuse":
        p = self.rec.window_points(r, s, L)
        pool = self.rec.pool(r, s + L, self.horizon, self.v0) if self.ref == "tdasc" else None
        if self.augment and len(p):
            p = p[rng.rand(len(p)) > 0.1]
        f, _ = D.reference(p, self.ref, self.v0, pool)
        if self.augment and len(f):
            sc = rng.uniform(0.9, 1.1, 3)
            f[:, :3] = f[:, :3] * sc + np.clip(0.01 * rng.randn(len(f), 3), -0.03, 0.03)
        parts.append(D.to_seq(f, T, rng if self.augment else None).reshape(T, -1))
    x = cube_window(self.rec, r, s, L, "ra" if self.mode == "ra" else "rd", T)
    if self.augment:
        x = x.copy(); x[rng.rand(T) < 0.1] = 0.0
    x = np.concatenate(parts + [x.reshape(T, -1)], 1) if parts else x
    y = int(self.labels[i]) if self.labels is not None else int(self.rec.label[r])
    return torch.from_numpy(np.ascontiguousarray(x, np.float32)), y, i


D.WindowDataset.__getitem__ = _getitem


# ---------------------------------------------------------------------------------------------- models
class FrameCNN(nn.Module):
    def __init__(self, d=128):
        super().__init__()
        blk = lambda i, o: [nn.Conv2d(i, o, 3, padding=1), nn.GroupNorm(8, o), nn.GELU()]
        self.net = nn.Sequential(*blk(1, 32), nn.MaxPool2d(2), *blk(32, 64), nn.MaxPool2d(2), *blk(64, 128))
        self.out = nn.Linear(256, d)

    def forward(self, x):                            # (B, T, H, W) -> (B, T, d)
        B, T, H, W = x.shape
        h = self.net(x.reshape(B * T, 1, H, W))
        return self.out(torch.cat([h.mean((2, 3)), h.amax((2, 3))], 1)).reshape(B, T, -1)


class _GRUHead(nn.Module):
    def __init__(self, num_classes, d):
        super().__init__()
        self.gru = nn.GRU(d, d, num_layers=2, batch_first=True, bidirectional=True, dropout=0.2)
        self.head = nn.Sequential(nn.LayerNorm(2 * d), nn.Dropout(0.3), nn.Linear(2 * d, num_classes))

    def run(self, h, return_feat):
        f = self.gru(h)[0].mean(1)
        out = self.head(f)
        return (out, f) if return_feat else out


class CubeGRU(_GRUHead):
    kind = "rd"

    def __init__(self, num_classes=8, in_dim=5, d=128):
        super().__init__(num_classes, d)
        self.cnn = FrameCNN(d)

    def forward(self, x, return_feat=False):
        return self.run(self.cnn(x.reshape(x.shape[0], x.shape[1], *SHAPE[self.kind])), return_feat)


class RDGRU(CubeGRU):
    kind = "rd"


class RAGRU(CubeGRU):
    kind = "ra"


class FuseGRU(_GRUHead):
    def __init__(self, num_classes=8, in_dim=5, d=128):
        super().__init__(num_classes, d)
        self.enc, self.cnn, self.mix = SetEncoder(in_dim, d), FrameCNN(d), nn.Linear(2 * d, d)

    def forward(self, x, return_feat=False):
        B, T, _ = x.shape
        pts = x[..., :PTS_STEP].reshape(B, T, D.K, D.FEAT_DIM + 1)
        rd = x[..., PTS_STEP:].reshape(B, T, *SHAPE["rd"])
        m = pts[..., -1] > 0.5
        h = torch.cat([self.enc(pts[..., :-1], m), self.cnn(rd)], -1)
        return self.run(self.mix(h), return_feat)


BACKBONES.update({"RD-GRU": (RDGRU, "rd"), "RA-GRU": (RAGRU, "ra"), "Fuse-GRU": (FuseGRU, "fuse")})

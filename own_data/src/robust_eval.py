"""Robustness evaluation of a trained source model (no training). Own dataset only.

--mode mount  Systematic mounting shift: the whole test session is rotated as if the radar were re-mounted with
              elevation el in {-20,-10,0,10,20} deg and azimuth az in {-15,0,15} deg (15 conditions; rotation about
              the radar origin applied to every point of the window and of the T-DASC pool).
--mode ego    Ego-motion of the host vehicle (Doppler-only simulation; geometry unchanged): the vehicle moves along the
              boresight with speed u, which adds -u*cos(theta) = -u*y/r to the radial velocity of every point; values
              are wrapped to the unambiguous interval +/-VMAX and re-quantised to the radar's 0.0927 m/s bins.
              Conditions: none; raw (u = 0.5, 1, 2 m/s, no compensation); comp (compensation with an ego-speed estimate
              u + eps, eps = 0, 0.1, 0.3 m/s). Static-point selection, anchors and the network input all see the
              perturbed velocities.
Output: <out>/result.json with the window accuracy per condition.
"""
import argparse, json, os, time
import numpy as np
import torch

from . import v5  # noqa: F401
from .data import Recordings, WindowDataset, eval_windows, NUM_CLASSES, tilt_matrix
from .models import build_model
from .common import loader, predict
from . import train as T

VMAX, DV = 4.45, 0.0927
MOUNT = [(el, az) for el in (-20, -10, 0, 10, 20) for az in (-15, 0, 15)]
EGO = [("none", 0.0, 0.0)] + [("raw", u, 0.0) for u in (0.5, 1.0, 2.0)] + \
      [("comp", u, e) for u in (0.5, 1.0, 2.0) for e in (0.0, 0.1, 0.3)]


def wrapq(v):
    w = (v + VMAX) % (2 * VMAX) - VMAX
    return (np.round(w / DV) * DV).astype(np.float32)


def ego_v(xyz, v, kind, u, eps):
    if kind == "none":
        return v
    c = xyz[:, 1] / (np.linalg.norm(xyz, axis=1) + 1e-9)
    vm = wrapq(v - u * c)
    return vm if kind == "raw" else wrapq(vm + (u + eps) * c)


class RobustDS(WindowDataset):
    def __init__(self, *args, cond=None, rmode="mount", **kw):
        super().__init__(*args, **kw)
        self.cond, self.rmode = cond, rmode

    def window(self, i, rng):
        r, s = self.items[i]
        L = self.W
        p = self.rec.window_points(r, s, L).copy()
        seg = None
        if self.ref == "tdasc":
            fid, a = self.rec.flat[r]
            lo = 0 if self.horizon < 0 else np.searchsorted(fid, s + L - self.horizon)
            seg = a[lo:np.searchsorted(fid, s + L)].copy()
        if self.rmode == "mount":
            R = tilt_matrix(*self.cond)
            if len(p):
                p[:, :3] = (p[:, :3].astype(np.float64) @ R.T).astype(np.float32)
            if seg is not None and len(seg):
                seg[:, :3] = (seg[:, :3].astype(np.float64) @ R.T).astype(np.float32)
        else:
            if len(p):
                p[:, 3] = ego_v(p[:, :3], p[:, 3], *self.cond)
            if seg is not None and len(seg):
                seg[:, 3] = ego_v(seg[:, :3], seg[:, 3], *self.cond)
        pool = seg[np.abs(seg[:, 3]) < self.v0, :3] if seg is not None else None
        return r, p, pool


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--mode", required=True, choices=["mount", "ego"])
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    os.makedirs(a.out, exist_ok=True)
    if os.path.exists(os.path.join(a.out, "result.json")):
        print("[skip]", a.out); return
    ra = json.load(open(os.path.join(a.src, "run.json")))
    assert ra["protocol"] == "outer"
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu"); amp = dev.type == "cuda"
    rec = Recordings(ra["data"])
    _, _, te = T.splits(rec, argparse.Namespace(**ra))
    model, mode = build_model(ra["backbone"], NUM_CLASSES)
    model.load_state_dict(torch.load(os.path.join(a.src, "best.pt"), map_location="cpu")["state_dict"]); model.to(dev)
    items = eval_windows(rec, te)
    t0 = time.time()
    res = {"src": a.src, "backbone": ra["backbone"], "ref": ra["ref"], "aug": ra["aug"], "outer": ra["outer"], "seed": ra["seed"],
           "mode": a.mode, "n_windows": len(items), "acc": {}}
    for cond in (MOUNT if a.mode == "mount" else EGO):
        ds = RobustDS(rec, mode, items=items, ref=ra["ref"], v0=ra["v0"], horizon=ra["horizon"], cond=cond, rmode=a.mode)
        p, y, _ = predict(model, loader(ds, a.batch, False, a.workers, dev), dev, amp)
        key = "|".join(map(str, cond))
        res["acc"][key] = float((p.argmax(1) == y).mean())
        print(f"{a.mode} {key}: {res['acc'][key]:.4f}", flush=True)
    if a.mode == "mount":
        ref0 = res["acc"]["0|0"]
        if abs(ref0 - json.load(open(os.path.join(a.src, "result.json")))["test_window"]["accuracy"]) > 0.02:
            print("WARNING: unrotated accuracy differs from the stored test accuracy by > 2 pp")
    res["time_s"] = time.time() - t0
    json.dump(res, open(os.path.join(a.out, "result.json"), "w"), indent=1)
    print("[done]", a.out)


if __name__ == "__main__":
    main()

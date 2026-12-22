"""v13 patch (import AFTER src.v8 and BEFORE any engine module: src.train / src.tta / src.tcshot).

Options, removed from sys.argv by take_args() so the unchanged engines never see them:
  --win W        window length in frames (default 100 = 4 s). Patches data.WindowDataset (default W) and data.eval_windows
                 (default W; stride stays 25 frames = 1 s). Adaptation / source-prediction runs take W from the source
                 run's v13.json (written by train_v13), so a model is always adapted and evaluated with its own window;
                 a source run without v13.json (the v8 runs) has W = 100.
  --snr-drop D   SNR-loss stress test: the engine reads data/recordings_v5_snr{D}.npz (built by run_v13.py --stage prep)
                 instead of recordings_v5.npz: detections whose CFAR SNR is below (minimum SNR of the dataset + D dB) are
                 removed, as if every echo were D dB weaker. Each recording keeps its original first / last frame
                 (fields v13_lo / v13_hi), so the evaluation windows are identical to the undegraded data.
Registers the baseline backbones mmTPG-R and Tesla-R (src/models_v13.py). Default behaviour of every engine is unchanged
when neither option is given.
"""
import hashlib, json, os, sys

import numpy as np

from . import data as D
from .models import BACKBONES
from .models_v13 import MMTPGR, TeslaR

BACKBONES.setdefault("mmTPG-R", (MMTPGR, "seq"))
BACKBONES.setdefault("Tesla-R", (TeslaR, "pts"))
OPT = {"win": None, "snr_drop": None, "data": None}


def snr_path(d):
    return f"data/recordings_v5_snr{int(d)}.npz"


def _pop(flag, cast):
    if flag not in sys.argv:
        return None
    i = sys.argv.index(flag); v = cast(sys.argv[i + 1]); del sys.argv[i:i + 2]
    return v


def take_args():
    win, snr = _pop("--win", int), _pop("--snr-drop", int)
    if "--src" in sys.argv:                                   # adaptation / prediction: window of the source run
        src = sys.argv[sys.argv.index("--src") + 1]
        m = os.path.join(src, "v13.json")
        w_src = json.load(open(m))["win"] if os.path.exists(m) else D.W_DEFAULT
        if win is not None and win != w_src:
            raise SystemExit(f"v13: --win {win} differs from the source run's window {w_src}")
        win = w_src
    OPT["win"] = D.W_DEFAULT if win is None else win
    OPT["snr_drop"] = snr
    apply()


def apply():
    W = OPT["win"]
    if W != D.W_DEFAULT:
        _ds_init = D.WindowDataset.__init__

        def ds_init(self, *a, **kw):
            kw.setdefault("W", W)
            _ds_init(self, *a, **kw)

        D.WindowDataset.__init__ = ds_init
        D.eval_windows.__defaults__ = (W, 25)            # same function object, whatever name it was imported under
        print(f"[v13] window = {W} frames ({W * 0.04:.1f} s)", flush=True)
    if OPT["snr_drop"] is not None:
        path = snr_path(OPT["snr_drop"])
        if not os.path.exists(path):
            raise SystemExit(f"v13: {path} missing (run_v13.py --stage prep)")
        OPT["data"] = path
        _init = D.Recordings.__init__

        def rec_init(self, p):
            if os.path.basename(p) != "recordings_v5.npz":
                raise SystemExit(f"v13: source run data is {p}, expected recordings_v5.npz")
            _init(self, path)
            z = np.load(path, allow_pickle=False)
            self.v13_range = list(zip(z["v13_lo"].tolist(), z["v13_hi"].tolist()))
            print(f"[v13] SNR loss {OPT['snr_drop']} dB: target data {path}", flush=True)

        D.Recordings.__init__ = rec_init
        _fr = D.Recordings.frame_range

        def frame_range(self, r):
            return tuple(self.v13_range[r]) if hasattr(self, "v13_range") else _fr(self, r)

        D.Recordings.frame_range = frame_range


def write_marker():
    out = sys.argv[sys.argv.index("--out") + 1]
    m = {"win": OPT["win"], "snr_drop": OPT["snr_drop"]}
    if OPT["data"]:
        m["data"] = OPT["data"]; m["data_sha256"] = hashlib.sha256(open(OPT["data"], "rb").read()).hexdigest()
    json.dump(m, open(os.path.join(out, "v13.json"), "w"), indent=1)

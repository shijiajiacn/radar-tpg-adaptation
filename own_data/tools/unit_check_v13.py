"""v13 unit checks (run from the package root): baseline backbones, window patch, SNR-loss data."""
import json, os, subprocess, sys
sys.path.insert(0, os.getcwd())
import numpy as np
import torch

from src import v8  # noqa: F401
from src import v13  # noqa: F401  (registers the baselines; no option given -> defaults unchanged)
from src import data as D
from src.models import build_model
from src.tta import last_linear

assert D.eval_windows.__defaults__[0] == 100, "default window changed without --win"
torch.manual_seed(0)
for name in ("mmTPG-R", "Tesla-R"):
    m, mode = build_model(name, 8)
    head = last_linear(m)
    assert head.out_features == 8 and head is getattr(m, "out"), name
    n = sum(p.numel() for p in m.parameters())
    for W in (100, 50):
        T = W // D.STEP
        if mode == "seq":
            x = torch.zeros(4, T, D.K, 6); x[..., :5] = torch.randn(4, T, D.K, 5) * 0.2; x[..., 5] = (torch.rand(4, T, D.K) > 0.5).float()
        else:
            x = torch.randn(4, D.N_POINTS, 5) * 0.2; x[..., 4] = torch.rand(4, D.N_POINTS)
        m.train(); out = m(x); out.sum().backward()
        m.eval()
        with torch.no_grad():
            lo, f = m(x, return_feat=True)
        assert lo.shape == (4, 8) and f.shape[1] == head.in_features and torch.isfinite(lo).all(), name
    print(f"{name}: mode {mode}, {n / 1e6:.2f} M parameters, forward / backward ok for W = 100 and 50")

# Tesla-R graph: every neighbour of a point lies in the same or an earlier frame
m, _ = build_model("Tesla-R", 8)
x = torch.randn(2, 256, 5); x[..., 4] = torch.rand(2, 256)
fr = (x[..., 4] * m.FRAMES).floor()
nbr, mask = m.graph(x[..., :4], fr)
fj = torch.gather(fr.unsqueeze(1).expand(-1, 256, -1), 2, nbr)
assert bool(((fj <= fr.unsqueeze(-1)) | ~mask).all()), "Tesla-R graph is not causal"
assert bool(mask[..., 0].all()), "every point must have itself as a neighbour"
print("Tesla-R temporal graph causal: ok")

# mmTPG-R image: one point at the reference lands in the centre cell
mm, _ = build_model("mmTPG-R", 8)
x = torch.zeros(1, 1, D.K, 6); x[0, 0, 0, 5] = 1.0
img = mm.images(x)
assert img[0, 0].sum() > 0 and img[0, 0, 16, 16] > 0, "image mapping"
print("mmTPG-R image mapping: ok")

# window patch in a fresh process
code = ("import sys; sys.argv += ['--win', '50', '--out', 'x']\nfrom src import v8\nfrom src import v13\nv13.take_args()\n"
        "from src import data as D, train as T\nassert D.eval_windows.__defaults__ == (50, 25)\n"
        "assert T.eval_windows.__defaults__ == (50, 25)\nimport inspect\nprint('window patch ok')")
subprocess.run([sys.executable, "-c", code], check=True)

# SNR-loss files: same recordings, labels, scenes, frame span; fewer detections, all above the threshold
z0 = np.load("data/recordings_v5.npz", allow_pickle=False)
base = float(z0["point_snr_db"].min())
for d in (2, 4, 6):
    p = f"data/recordings_v5_snr{d}.npz"
    if not os.path.exists(p):
        print("skip", p, "(run --stage prep first)"); continue
    z = np.load(p, allow_pickle=False)
    assert np.array_equal(z["label"], z0["label"]) and np.array_equal(z["group"], z0["group"])
    assert z["point_snr_db"].min() >= base + d and len(z["points"]) < len(z0["points"])
    P0, q0 = z0["points"], z0["rec_ptr"]
    lo = np.array([P0[q0[r]:q0[r + 1], 4].min() for r in range(len(q0) - 1)])
    assert np.array_equal(z["v13_lo"], lo)
    print(f"{p}: ok ({len(z['points'])} / {len(z0['points'])} detections)")
print("UNIT CHECK V13 PASSED")

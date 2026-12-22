"""v14 unit checks (run from the package root after --stage prep): target files, the --target patch, evaluation windows."""
import json, os, subprocess, sys
sys.path.insert(0, os.getcwd())
import numpy as np

import run_v8 as V8
import run_v14 as R

info = json.load(open("results_v14/prep.json"))
z5 = np.load(V8.DATA, allow_pickle=False)
for t, (sg, g) in R.SETS.items():
    z = np.load(os.path.join("data", f"recordings_v14_{t}.npz"), allow_pickle=False)
    n = len(z["label"])
    assert n == R.EXPECTED_N[t] and np.all(z["group"] == g), t
    assert np.all((z["label"] >= 0) & (z["label"] < 8)), t
    assert z["rec_ptr"][0] == 0 and z["rec_ptr"][-1] == len(z["points"]) and np.all(np.diff(z["rec_ptr"]) > 0), t
    assert np.all(np.isfinite(z["points"][:, :4])), t
    assert set(z["sha256"].tolist()).isdisjoint(set(z5["sha256"].tolist())), f"{t}: a target recording is in recordings_v5.npz"
    print(f"{t}: {n} recordings in H{g + 1}, classes {np.bincount(z['label'], minlength=8).tolist()}, none in recordings_v5.npz")

# the patch, in a fresh interpreter per set (it replaces module attributes)
code = r"""
import sys, json, numpy as np
sys.argv = ["x", "--src", SRC, "--target", T, "--out", "unused"]
from src import v8
from src import v14
v14.take_args()
from src import data as D, train as Tr
import argparse
ra = json.load(open(SRC + "/run.json"))
rec = D.Recordings(ra["data"])
tr, va, te = Tr.splits(rec, argparse.Namespace(**ra))
assert len(tr) == 0 and len(va) == 0 and len(te) == len(rec.label) == N
items = D.eval_windows(rec, te)
assert len({r for r, _ in items}) == N
print(T, "patch ok:", N, "recordings,", len(items), "evaluation windows (W = 100, stride 25)")
"""
for t, (sg, g) in R.SETS.items():
    src = V8.a_main_dir("PN-GRU", "median", g, 0)
    subprocess.run([sys.executable, "-c", f"SRC={src!r}; T={t!r}; N={R.EXPECTED_N[t]}" + code], check=True)
bad = subprocess.run([sys.executable, "-c", f"SRC={V8.a_main_dir('PN-GRU', 'median', 0, 0)!r}; T='gr_h2'; N=16" + code],
                     capture_output=True, text=True)
assert bad.returncode != 0 and "outer scene" in (bad.stdout + bad.stderr), "scene mismatch was not refused"
print("scene mismatch refused (expected)")
print("UNIT CHECK V14 PASSED")

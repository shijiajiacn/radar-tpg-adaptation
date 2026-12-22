"""v9 patch (import after src/v8.py; the entry points src/*_v9.py do so). Adds single-scene source training:

--protocol outer --outer j --train-scene i   (part E, single-scene transfer; i != j)
    train / checkpoint-selection data = scene i only (80 / 20 % per class, RandomState(seed), the rule split_outer uses
    for several scenes); test = all recordings of scene j. No other scene is loaded. --train-scene -1 (default) keeps
    the original behaviour (train on all scenes except --outer). The adaptation engines read run.json and call
    T.splits, so they adapt to scene j and see the same split.
"""
import numpy as np

from . import data as D
from . import train as T

_orig_add_args, _orig_splits = T.add_args, T.splits


def _add_args(ap):
    _orig_add_args(ap)
    ap.add_argument("--train-scene", type=int, default=-1, help="v9: train on this single scene only (protocol outer)")


def split_single(rec, train_scene, outer, seed, val_frac=0.2):
    assert train_scene != outer and train_scene >= 0
    rng = np.random.RandomState(seed)
    tr, va = [], []
    for c in range(D.NUM_CLASSES):
        idx = rng.permutation(np.where((rec.label == c) & (rec.group == train_scene))[0]); nv = int(round(val_frac * len(idx)))
        va += idx[:nv].tolist(); tr += idx[nv:].tolist()
    return np.array(sorted(tr)), np.array(sorted(va)), np.where(rec.group == outer)[0]


def _splits(rec, a):
    ts = getattr(a, "train_scene", -1)
    if ts is None or ts < 0:
        return _orig_splits(rec, a)
    assert a.protocol == "outer", "--train-scene needs protocol outer"
    tr, va, te = split_single(rec, ts, a.outer, a.seed)
    if a.limit:
        cut = lambda s: s[:: max(1, len(s) // a.limit)] if len(s) else s
        tr, va, te = cut(tr), cut(va), cut(te)
    assert np.all(rec.group[tr] == ts) and np.all(rec.group[va] == ts), "single-scene split leaked"
    assert len(te) and np.all(rec.group[te] == a.outer)
    return tr, va, te


T.add_args, T.splits = _add_args, _splits

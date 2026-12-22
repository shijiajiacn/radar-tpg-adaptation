"""v9b patch (import after src/v8.py and src/v9.py; the entry points src/*_v9b.py do so). Subject-disjoint
leave-one-environment-out for Pantomime.

--disjoint-users 1   (protocol outer only) after the usual split (split_outer, same RandomState(seed) permutation),
    every training / checkpoint-selection recording whose user also appears in the test environment is removed.
    The test set is unchanged. The user of a recording is field 5 of rec_key ("exp/env/distance/angle/speed/user/
    gesture"), read straight from the --data npz. --disjoint-users 0 (default) keeps the v9 behaviour exactly.
"""
import numpy as np

from . import train as T

_orig_add_args, _orig_splits = T.add_args, T.splits


def _add_args(ap):
    _orig_add_args(ap)
    ap.add_argument("--disjoint-users", type=int, default=0, help="v9b: drop train/val recordings of users present in the test environment")


def users_of(data_path):
    keys = np.load(data_path, allow_pickle=False)["rec_key"]
    return np.array([str(k).split("/")[5] for k in keys])


def drop_shared(tr, va, te, users):
    test_users = set(users[te].tolist())
    keep = lambda s: np.array([i for i in s if users[i] not in test_users], np.int64)
    return keep(tr), keep(va), test_users


def _splits(rec, a):
    tr, va, te = _orig_splits(rec, a)
    if not getattr(a, "disjoint_users", 0):
        return tr, va, te
    assert a.protocol == "outer" and len(te), "--disjoint-users needs protocol outer"
    users = users_of(a.data)
    assert len(users) == len(rec.label), "rec_key length differs from the recordings"
    tr2, va2, tu = drop_shared(tr, va, te, users)
    assert not (set(users[tr2].tolist()) | set(users[va2].tolist())) & tu, "shared user left in train/val"
    assert set(tr2.tolist()) <= set(tr.tolist()) and set(va2.tolist()) <= set(va.tolist())
    assert len(tr2) and len(va2)
    print(f"[v9b] disjoint users: removed {len(tr) - len(tr2)} train and {len(va) - len(va2)} val recordings "
          f"(users shared with the test environment: {sorted(set(users[tr].tolist()) & tu | set(users[va].tolist()) & tu)})", flush=True)
    return tr2, va2, te


T.add_args, T.splits = _add_args, _splits

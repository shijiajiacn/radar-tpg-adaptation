"""Pure-numpy stream stitching (v7, no torch). Turns the windows of several single-gesture recordings into ONE
continuous stream with gesture changes, deterministically.

items : list of (recording, start) in eval_windows order (recordings contiguous, time-ordered).
mode  : 'rec'  -> whole recordings in random order (a sequence of commands, ~36 s each on own data)
        'seg8' -> every recording cut into consecutive pieces of 8 windows (8 s of new signal), pieces of all
                  recordings in random order (frequent command changes; stress test)
Returns perm (indices into items, stream order). The stream key of every window is 0 (one stream).
"""
import numpy as np


def stitch_seed(items, seed):
    recs = sorted({int(r) for r, _ in items})
    base = (sum(recs) * 31 + len(items)) % 2147483647
    return int((base + 1000 * int(seed)) % 2147483647)


def stitch_order(items, mode, seed):
    if mode == "none":
        return np.arange(len(items))
    segs, cur = [], []
    for k, (r, _) in enumerate(items):
        if cur and items[cur[-1]][0] != r:
            segs.append(cur); cur = []
        cur.append(k)
    if cur:
        segs.append(cur)
    if mode == "seg8":
        segs = [s[i:i + 8] for s in segs for i in range(0, len(s), 8)]
    elif mode != "rec":
        raise ValueError(mode)
    rng = np.random.RandomState(stitch_seed(items, seed))
    return np.array([k for j in rng.permutation(len(segs)) for k in segs[j]], dtype=np.int64)


def inductive_halves(items):
    """Same split as src/tta.py / src/tcshot.py: recordings alternate (sorted id) between halves A (0) and B (1)."""
    order = sorted({int(r) for r, _ in items})
    half = {r: k % 2 for k, r in enumerate(order)}
    A = [k for k, (r, _) in enumerate(items) if half[int(r)] == 0]
    B = [k for k, (r, _) in enumerate(items) if half[int(r)] == 1]
    return A, B


def causal_smooth(P, order, k):
    """Causal mean of the current and k-1 previous windows along `order` (one stream). Returns array in item order."""
    out = np.zeros_like(P, dtype=np.float64)
    c = np.cumsum(P[order].astype(np.float64), 0)
    for j, ii in enumerate(order):
        lo = max(0, j - k + 1)
        out[ii] = (c[j] - (c[lo - 1] if lo > 0 else 0)) / (j - lo + 1)
    return out


def stitched_inductive_acc(P, y, rec, start, mode, seed, k):
    """Window accuracy of inductive predictions when each half is evaluated as one stitched stream with causal
    smoothing k (k=1: plain accuracy). mode 'none' = per recording (as v5/v6)."""
    items = list(zip(rec.tolist(), start.tolist()))
    if mode == "none":
        sm = np.zeros_like(P, dtype=np.float64)
        for r in np.unique(rec):
            idx = np.where(rec == r)[0]; idx = idx[np.argsort(start[idx], kind="stable")]
            sm[idx] = causal_smooth(P[idx], np.arange(len(idx)), k)
        return float((sm.argmax(1) == y).mean())
    A, B = inductive_halves(items)
    sm = np.zeros_like(P, dtype=np.float64)
    for H in (A, B):
        H = np.array(H)
        sub = [items[i] for i in H]
        perm = stitch_order(sub, mode, seed)
        sm[H] = causal_smooth(P[H], perm, k)
    return float((sm.argmax(1) == y).mean())

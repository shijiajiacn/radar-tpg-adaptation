"""Pure-numpy core of TC-SHOT (temporally consistent SHOT). No torch import, so it can be unit-tested anywhere.

`items` is the list of (recording, start) target windows in stream order (as produced by eval_windows): windows of
the same recording are contiguous and ordered by time. Only this unlabelled stream structure is used.
"""
import math
import numpy as np


def stream_neighbours(items, h):
    """For every window k: indices j with |j-k| <= h that belong to the same recording (k itself included)."""
    n = len(items)
    out = []
    for k in range(n):
        lo, hi = k, k
        while lo - 1 >= 0 and k - (lo - 1) <= h and items[lo - 1][0] == items[k][0]:
            lo -= 1
        while hi + 1 < n and (hi + 1) - k <= h and items[hi + 1][0] == items[k][0]:
            hi += 1
        out.append((lo, hi + 1))
    return out


def stream_mean(X, items, h):
    """Mean of rows of X over each window's same-recording neighbourhood of radius h (h = 0: unchanged)."""
    if h <= 0:
        return X.copy()
    c = np.concatenate([np.zeros((1,) + X.shape[1:], np.float64), np.cumsum(X.astype(np.float64), 0)])
    nb = stream_neighbours(items, h)
    lo = np.array([a for a, _ in nb]); hi = np.array([b for _, b in nb])
    return ((c[hi] - c[lo]) / (hi - lo)[:, None]).astype(X.dtype)


def l2n(X):
    return X / (np.linalg.norm(X, axis=1, keepdims=True) + 1e-12)


def cluster(F, P, n_classes):
    """SHOT clustering (Liang et al. 2020, Sec. 3.3): weighted then hard centroids, cosine distance.
    F: (n, d) features, P: (n, C) probabilities. Returns labels and cosine similarity to the assigned centroid."""
    Fm = l2n(np.concatenate([F, np.ones((len(F), 1), F.dtype)], 1).astype(np.float64))
    W = P.astype(np.float64)
    for _ in range(2):
        C = l2n((W.T @ Fm) / (W.sum(0)[:, None] + 1e-8))
        S = Fm @ C.T
        lab = S.argmax(1)
        W = np.eye(n_classes)[lab]
    return lab, S[np.arange(len(lab)), lab]


def temporal_ok(lab, items):
    """ACTS rule: same label as the previous and the next window of the same recording (missing neighbours ignored)."""
    ok = np.ones(len(items), bool)
    for k in range(len(items)):
        for j in (k - 1, k + 1):
            if 0 <= j < len(items) and items[j][0] == items[k][0] and lab[j] != lab[k]:
                ok[k] = False
    return ok


def balance(sel, lab, score, n_classes):
    """ACTS rule: per class keep at most ceil(1.5 x mean selected count per non-empty class), highest score first."""
    if not sel.any():
        return sel
    cnt = np.bincount(lab[sel], minlength=n_classes)
    cap = math.ceil(1.5 * cnt[cnt > 0].mean())
    keep = np.zeros_like(sel)
    for c in range(n_classes):
        idx = np.where(sel & (lab == c))[0]
        keep[idx[np.argsort(-score[idx], kind="stable")][:cap]] = True
    return keep


def tc_pseudo(F, P, items, n_classes, h, use_filter):
    """TC-SHOT pseudo-labels.
    1. temporal smoothing: features and probabilities averaged over the same-recording neighbourhood (radius h);
    2. SHOT clustering on the smoothed features (initial weights = smoothed probabilities);
    3. if use_filter: keep only temporally consistent labels, then class-balance (ACTS rules).
    Returns (labels, mask of windows that receive the pseudo-label cross-entropy)."""
    # h = 0 reproduces SHOT's clustering exactly (raw features); h > 0 averages unit-normalised features
    Fs = stream_mean(l2n(F.astype(np.float64)), items, h) if h > 0 else F.astype(np.float64)
    Ps = stream_mean(P.astype(np.float64), items, h)
    lab, sim = cluster(Fs, Ps, n_classes)
    if not use_filter:
        return lab, np.ones(len(lab), bool)
    return lab, balance(temporal_ok(lab, items), lab, sim, n_classes)

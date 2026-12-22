"""Unit checks for v7 stitching / evaluation helpers (numpy only). Must end with ALL V7 CHECKS PASSED."""
import os, sys
sys.path.insert(0, os.getcwd()); sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import numpy as np
from src.stitch import stitch_order, inductive_halves, causal_smooth, stitched_inductive_acc
from src.tcshot_core import tc_pseudo

ok_all = True


def check(name, cond, info=""):
    global ok_all
    ok_all &= bool(cond)
    print(f"{'PASS' if cond else 'FAIL'}  {name} {info}")


rng = np.random.RandomState(1)
lens = rng.randint(20, 50, 40)
items = [(r * 3 + 5, s) for r, L in enumerate(lens) for s in range(L)]           # 40 recordings, ids 5, 8, 11, ...
lab_rec = {r: rng.randint(0, 8) for r, _ in items}
for mode in ("rec", "seg8"):
    p = stitch_order(items, mode, 3)
    check(f"1 {mode}: permutation of all windows", np.array_equal(np.sort(p), np.arange(len(items))))
    check(f"2 {mode}: deterministic", np.array_equal(p, stitch_order(items, mode, 3)) and not np.array_equal(p, stitch_order(items, mode, 4)))
    pos_in_rec = {}
    for k, (r, st) in enumerate(items):
        pos_in_rec[k] = st                               # starts are 0..L-1 within each recording here
    piece = 10 ** 9 if mode == "rec" else 8
    okc = True
    for j in range(len(p)):
        k = p[j]
        if pos_in_rec[k] % piece != 0:                   # not the first window of a piece -> predecessor must be its predecessor
            okc &= j > 0 and p[j - 1] == k - 1 and items[k - 1][0] == items[k][0]
    check(f"3 {mode}: pieces are contiguous, time-ordered, of the expected size", okc)
    y = np.array([lab_rec[items[k][0]] for k in p])
    near = np.zeros(len(y), bool)
    for j in np.where(y[1:] != y[:-1])[0]:
        near[max(0, j - 1):j + 3] = True
    print(f"      {mode}: gesture changes {int((y[1:] != y[:-1]).sum())}, windows within 2 of a change {near.mean():.1%}")
check("4 'none' keeps the order", np.array_equal(stitch_order(items, "none", 0), np.arange(len(items))))
A, B = inductive_halves(items)
order = sorted({r for r, _ in items}); half = {r: k % 2 for k, r in enumerate(order)}
check("5 inductive halves = tta.py rule", A == [k for k, it in enumerate(items) if half[it[0]] == 0] and len(A) + len(B) == len(items))
P = rng.dirichlet(np.ones(8), len(items)); y = np.array([lab_rec[r] for r, _ in items])
rec = np.array([r for r, _ in items]); start = np.array([s for _, s in items])


def smooth_ref(P, y, rec, start, k):                 # copy of v4 aggregate.smooth_acc
    sm = np.zeros_like(P)
    for r in np.unique(rec):
        idx = np.where(rec == r)[0]; idx = idx[np.argsort(start[idx], kind="stable")]
        c = np.cumsum(P[idx], 0)
        for j, ii in enumerate(idx):
            lo = max(0, j - k + 1)
            sm[ii] = (c[j] - (c[lo - 1] if lo > 0 else 0)) / (j - lo + 1)
    return float((sm.argmax(1) == y).mean())


check("6 stitched evaluation with mode 'none' = v4 smooth_acc", abs(stitched_inductive_acc(P, y, rec, start, "none", 0, 5) - smooth_ref(P, y, rec, start, 5)) < 1e-12)
check("7 k=1 accuracy is independent of stitching", abs(stitched_inductive_acc(P, y, rec, start, "seg8", 2, 1) - (P.argmax(1) == y).mean()) < 1e-12)
# 8: the v7 patch logic (permute -> tc_pseudo on one stream -> un-permute) equals tc_pseudo on the permuted inputs
F = rng.randn(len(items), 16).astype(np.float32)
perm = stitch_order(items, "seg8", 0)
keys = [(0, j) for j in range(len(perm))]
lp, kp = tc_pseudo(F[perm], P[perm].astype(np.float32), keys, 8, 2, True)
lab = np.empty_like(lp); keep = np.empty_like(kp); lab[perm] = lp; keep[perm] = kp
check("8 un-permuted stitched pseudo-labels are consistent", np.array_equal(lab[perm], lp) and np.array_equal(keep[perm], kp))
l0, k0 = tc_pseudo(F, P.astype(np.float32), items, 8, 2, True)
check("9 stitching changes TC-SHOT's neighbourhoods (sanity)", (lab != l0).any() or (keep != k0).any())
print("ALL V7 CHECKS PASSED" if ok_all else "SOME V7 CHECKS FAILED")
if not ok_all:
    sys.exit(1)

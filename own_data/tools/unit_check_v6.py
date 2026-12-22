"""Unit checks for TC-SHOT's pseudo-labelling core (numpy only; run from the package root or anywhere).
Must end with ALL V6 CHECKS PASSED."""
import math, os, sys
sys.path.insert(0, os.getcwd()); sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import numpy as np
from src.tcshot_core import stream_neighbours, stream_mean, cluster, temporal_ok, balance, tc_pseudo

ok_all = True


def check(name, cond, info=""):
    global ok_all
    ok_all &= bool(cond)
    print(f"{'PASS' if cond else 'FAIL'}  {name} {info}")


rng = np.random.RandomState(0)
C = 8
items = [(r, s) for r, L in ((5, 4), (9, 1), (2, 6)) for s in range(L)]          # 3 recordings, lengths 4, 1, 6
nb = stream_neighbours(items, 2)
check("1 neighbourhoods stay inside the recording", nb[3] == (1, 4) and nb[4] == (4, 5) and nb[5] == (5, 8) and nb[10] == (8, 11), str(nb))
X = rng.randn(len(items), 3)
check("2a stream_mean h=0 is the identity", np.allclose(stream_mean(X, items, 0), X))
man = np.array([X[a:b].mean(0) for a, b in stream_neighbours(items, 1)])
check("2b stream_mean h=1 equals the explicit neighbourhood mean", np.allclose(stream_mean(X, items, 1), man))


def shot_ref(F, P):                                  # copy of v5 src/tta.py shot_pseudo (float32 path)
    Fm = np.concatenate([F, np.ones((len(F), 1), np.float32)], 1)
    Fm /= np.linalg.norm(Fm, axis=1, keepdims=True) + 1e-12
    W = P
    for _ in range(2):
        Cm = (W.T @ Fm) / (W.sum(0)[:, None] + 1e-8)
        Cm /= np.linalg.norm(Cm, axis=1, keepdims=True) + 1e-12
        lab = (Fm @ Cm.T).argmax(1)
        W = np.eye(C)[lab]
    return lab


n = 600
y = rng.randint(0, C, n)
F = (np.eye(C)[y] * 2 + rng.randn(n, C)).astype(np.float32)
logit = np.eye(C)[y] * 1.5 + rng.randn(n, C)
P = (np.exp(logit) / np.exp(logit).sum(1, keepdims=True)).astype(np.float32)
it = [(k // 30, k % 30) for k in range(n)]
lab0, keep0 = tc_pseudo(F, P, it, C, 0, False)
check("3 h=0 without filter reproduces SHOT's pseudo-labels", (lab0 == shot_ref(F, P)).mean() > 0.995 and keep0.all(),
      f"(agreement {(lab0 == shot_ref(F, P)).mean():.4f})")


def acts_temporal(pred, items):                      # copy of v4 src/adapt.py temporal rule
    ok = np.ones(len(items), bool)
    for k in range(len(items)):
        for d in (-1, 1):
            j = k + d
            if 0 <= j < len(items) and items[j][0] == items[k][0] and pred[j] != pred[k]:
                ok[k] = False
    return ok


def acts_balance(sel, pred, conf):                   # copy of v4 src/adapt.py balance rule
    cnt = np.bincount(pred[sel], minlength=C)
    cap = math.ceil(1.5 * cnt[cnt > 0].mean())
    keep = np.zeros_like(sel)
    for c in range(C):
        idx = np.where(sel & (pred == c))[0]
        keep[idx[np.argsort(-conf[idx])][:cap]] = True
    return keep


pred = rng.randint(0, 3, n); conf = rng.rand(n)
check("4 temporal filter = ACTS rule", np.array_equal(temporal_ok(pred, it), acts_temporal(pred, it)))
sel = rng.rand(n) > 0.3
check("5 class balance = ACTS rule", np.array_equal(balance(sel, pred, conf, C), acts_balance(sel, pred, conf)))
# 6: one class per recording (like the gesture recordings), noisy per-window features -> smoothing must help
yr = np.repeat(rng.randint(0, C, n // 30), 30)
F2 = (np.eye(C)[yr] * 0.8 + rng.randn(n, C)).astype(np.float32)
l2 = np.eye(C)[yr] * 0.8 + rng.randn(n, C)
P2 = (np.exp(l2) / np.exp(l2).sum(1, keepdims=True)).astype(np.float32)
a0 = (tc_pseudo(F2, P2, it, C, 0, False)[0] == yr).mean()
a2 = (tc_pseudo(F2, P2, it, C, 2, False)[0] == yr).mean()
lab, keep = tc_pseudo(F2, P2, it, C, 2, True)
check("6a temporal smoothing raises pseudo-label precision on stream data", a2 > a0 + 0.05, f"({a0:.3f} -> {a2:.3f})")
check("6b temporal filter raises precision of the kept labels", (lab[keep] == yr[keep]).mean() > a2 and 0 < keep.mean() < 1,
      f"(kept {keep.mean():.2f}, precision {(lab[keep] == yr[keep]).mean():.3f})")
print("ALL V6 CHECKS PASSED" if ok_all else "SOME V6 CHECKS FAILED")
if not ok_all:
    sys.exit(1)

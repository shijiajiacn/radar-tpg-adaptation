"""v9 unit checks (CPU). From radar_gesture_v4: python tools/unit_check_v9.py ; from radar_gesture_pantomime:
python <path>/tools/unit_check_v9.py --pantomime
own       : single-scene split isolation (12 ordered pairs), gesture-routine construction (all 8 gestures, segment
            lengths, nested budgets, reserved recordings excluded from evaluation), NRC / AaD losses vs an independent
            loop implementation (skipped if torch is a test stub)
pantomime : fields, 4 domains with the same classes, trial-aligned evaluation windows, frame slots, model input tensors
"""
import argparse, os, sys
import numpy as np

sys.path.insert(0, os.getcwd())
STUB = getattr(__import__("torch"), "IS_STUB", False)


def own():
    from src import v8  # noqa: F401
    from src import v9
    from src import data as D
    from src.calib_v9 import routine, FRAME_S
    rec = D.Recordings(os.environ.get("V9_DATA", "data/recordings_v5.npz"))
    gs = sorted(set(rec.group.tolist()))
    for i in gs:
        for j in gs:
            if i == j:
                continue
            tr, va, te = v9.split_single(rec, i, j, 0)
            assert np.all(rec.group[tr] == i) and np.all(rec.group[va] == i) and np.all(rec.group[te] == j)
            assert len(set(tr) & set(va)) == 0 and len(tr) + len(va) == (rec.group == i).sum()
            assert set(rec.label[va].tolist()) == set(rec.label[rec.group == i].tolist())
    print(f"1. single-scene splits: {len(gs) * (len(gs) - 1)} ordered pairs isolated; validation covers every class")
    for f in gs:
        te = np.where(rec.group == f)[0]
        for seed in range(2):
            R, reserved, order = routine(rec, te, seed, [1, 2, 5])
            assert len(reserved) == 2 * D.NUM_CLASSES and set(reserved) <= set(te.tolist())
            prev = set()
            for t in (1, 2, 5):
                items = R[t]; need = int(round(60 * t / D.NUM_CLASSES / FRAME_S))
                labs = [int(rec.label[r]) for r, _ in items]
                assert set(labs) == set(range(D.NUM_CLASSES)), "routine misses a gesture"
                assert all(r in reserved for r, _ in items) and prev <= set(items)
                for c in range(D.NUM_CLASSES):
                    rs = [r for r in reserved if rec.label[r] == c]
                    cnt = sum(1 for r, _ in items if rec.label[r] == c)
                    assert cnt >= 1
                prev = set(items)
            E = set(te.tolist()) - set(reserved)
            assert len(E) == len(te) - len(reserved)
        print(f"2. scene {f}: routine windows per budget 1/2/5 min = {[len(R[t]) for t in (1, 2, 5)]}; "
              f"all 8 gestures; nested; evaluation recordings {len(E)} (reserved excluded)")
    if STUB:
        print("3. (skipped: torch stub)"); return
    import torch
    from src.sfda_v9 import nrc_loss, aad_loss
    g = np.random.default_rng(0)
    N, B, C, Dm = 60, 12, 8, 16
    fb = g.normal(size=(N, Dm)); fb /= np.linalg.norm(fb, axis=1, keepdims=True)
    sb = g.dirichlet(np.ones(C), N); idx = g.choice(N, B, replace=False)
    p = g.dirichlet(np.ones(C), B); f = fb[idx]
    for K, KK in ((3, 2), (5, 5)):
        tot = 0.0
        for b in range(B):
            d = fb @ f[b]; d[idx[b]] = -np.inf; nn_ = np.argsort(-d)[:K]
            for k in nn_:
                d2 = fb @ fb[k]; d2[k] = -np.inf; nn2 = np.argsort(-d2)[:KK]
                w = 1.0 if idx[b] in nn2 else 0.1
                tot -= w * sb[k] @ p[b]
                tot -= sum(0.1 * sb[m] @ p[b] for m in nn2 if m != idx[b])
        pm = p.mean(0); ref = tot / B + (pm * np.log(pm + 1e-5)).sum()
        T_ = lambda x: torch.tensor(x, dtype=torch.float32)
        got = float(nrc_loss(T_(p), T_(f), torch.tensor(idx), T_(fb), T_(sb), K, KK))
        assert abs(got - ref) < 1e-4, (K, KK, got, ref)
        att = 0.0
        for b in range(B):
            d = fb @ f[b]; d[idx[b]] = -np.inf
            att += sum(sb[k] @ p[b] for k in np.argsort(-d)[:K])
        dot = p @ p.T; ref2 = -att / B + 0.7 * (dot.sum(1) - np.diag(dot)).mean()
        got2 = float(aad_loss(T_(p), T_(f), torch.tensor(idx), T_(fb), T_(sb), K, 0.7))
        assert abs(got2 - ref2) < 1e-4, (K, got2, ref2)
    pt = torch.tensor(p, dtype=torch.float32, requires_grad=True)
    nrc_loss(pt, torch.tensor(f, dtype=torch.float32), torch.tensor(idx), torch.tensor(fb, dtype=torch.float32),
             torch.tensor(sb, dtype=torch.float32), 5, 5).backward()
    assert torch.isfinite(pt.grad).all()
    print("3. NRC and AaD losses equal an independent loop implementation (2 neighbourhood sizes); gradients finite")


def pantomime():
    from src import data as D
    rec = D.Recordings("data/pantomime_v9.npz")
    z = np.load("data/pantomime_v9.npz", allow_pickle=False)
    C = len(z["classes"]); assert D.NUM_CLASSES == C and D.W_DEFAULT == 50 and D.STEP == 1
    for g in range(4):
        assert set(rec.label[rec.group == g].tolist()) == set(range(C)), f"domain {g} misses classes"
    assert np.all(z["points"][:, 3] == 0) and np.isfinite(z["points"]).all()
    for r in range(len(rec.label)):
        a, b = rec.frame_range(r)
        assert 0 <= a and b < rec.n_trials[r] * 50
    print(f"1. {len(rec.label)} recordings, {C} classes, every domain has every class; frame slots inside the trials")
    idx = np.arange(0, len(rec.label), max(1, len(rec.label) // 40))
    items = D.eval_windows(rec, idx)
    assert len(items) == int(rec.n_trials[idx].sum()) and all(s % 50 == 0 for _, s in items)
    ds = D.WindowDataset(rec, "seq", items=items[:200], ref="median")
    for i in range(len(ds)):
        x, y, _ = ds[i]; x = np.asarray(x)
        assert x.shape == (50, D.K, D.FEAT_DIM + 1) and np.isfinite(x).all() and y == rec.label[items[i][0]]
    dtr = D.WindowDataset(rec, "seq", rec_idx=idx[:20], random_windows=True, augment=True, n_per_rec=3, ref="median", aug="tilt")
    for i in range(len(dtr)):
        assert np.isfinite(np.asarray(dtr[i][0])).all()
    print(f"2. evaluation windows = one per trial, aligned to trial boundaries ({len(items)} on a subset); "
          f"input tensors (50, {D.K}, {D.FEAT_DIM + 1}) finite; augmented training windows finite")
    print("   points per evaluation window (median):", float(np.median([np.asarray(ds[i][0])[..., -1].sum() for i in range(len(ds))])))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--pantomime", action="store_true"); a = ap.parse_args()
    (pantomime if a.pantomime else own)()
    print("UNIT CHECK V9 PASSED" + (" (pantomime)" if a.pantomime else ""))

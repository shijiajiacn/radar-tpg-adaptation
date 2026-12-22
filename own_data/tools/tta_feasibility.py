"""Feasibility of label-free test-time self-training on the unseen session (CPU, simple classifier).
For each outer session: train on the other 3 (labelled), then use ONLY the unlabelled windows of the test session:
pseudo-label windows that are confident AND agree with their temporal neighbours (the windows directly before and
after in the same stream; no recording-level labels, no test labels), add them to training, retrain; 2 rounds.
Compared for median-centred and Doppler-anchored (causal per-target) features."""
import sys, numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier

z = np.load(sys.argv[1]); P, ptr, lab, grp = z["points"], z["rec_ptr"], z["label"], z["group"]
V0 = 0.15
EB = np.linspace(-60, 60, 25); AB = np.linspace(-30, 30, 13); VB = np.linspace(-2, 2, 17)


def feats(el, az, v, t):
    f = []
    for q in range(4):
        m = (t >= q / 4) & (t < (q + 1) / 4)
        f += list(np.histogram(el[m], EB)[0] / max(m.sum(), 1)) + list(np.histogram(az[m], AB)[0] / max(m.sum(), 1))
        f += [np.abs(v[m]).mean() if m.any() else 0, v[m].std() if m.sum() > 1 else 0]
    return f + list(np.histogram(v, VB)[0] / max(len(v), 1))


def build(ref):
    X, y, g, rid, pos = [], [], [], [], []
    for r in range(len(lab)):
        a = P[ptr[r]:ptr[r + 1]]; xyz, v, fr = a[:, :3], np.nan_to_num(a[:, 3]), a[:, 4]
        rr = np.linalg.norm(xyz, axis=1); el = np.degrees(np.arcsin(xyz[:, 2] / rr)); az = np.degrees(np.arctan2(xyz[:, 0], xyz[:, 1]))
        k = 0
        for s in range(int(fr.min()), int(fr.max()) - 99, 25):
            m = (fr >= s) & (fr < s + 100)
            if m.sum() < 10:
                continue
            st = m & (np.abs(v) < V0)
            if ref == "median":
                a0, e0 = np.median(az[m]), np.median(el[m])
            else:  # causal per-target anchor
                cm = (fr < s + 100) & (np.abs(v) < V0)
                a0, e0 = (np.median(az[cm]), np.median(el[cm])) if cm.sum() >= 20 else \
                    ((np.median(az[st]), np.median(el[st])) if st.sum() >= 3 else (np.median(az[m]), np.median(el[m])))
            X.append(feats(el[m] - e0, az[m] - a0, v[m], (fr[m] - s) / 100.0)); y.append(lab[r]); g.append(grp[r]); rid.append(r); pos.append(k); k += 1
    return np.array(X), np.array(y), np.array(g), np.array(rid), np.array(pos)


def gbt():
    return HistGradientBoostingClassifier(max_iter=300, learning_rate=0.1, random_state=0)


for ref in ("median", "anchor"):
    X, y, g, rid, pos = build(ref)
    base, tta = [], []
    for f in range(4):
        S, T = g != f, g == f
        clf = gbt().fit(X[S], y[S]); pt = clf.predict_proba(X[T]); acc0 = (pt.argmax(1) == y[T]).mean()
        Xt, rt, ps = X[T], rid[T], pos[T]
        for rnd in range(2):
            pred, conf = pt.argmax(1), pt.max(1)
            # temporal-neighbour agreement within the stream (previous/next window), no labels used
            key = {(a, b): k for k, (a, b) in enumerate(zip(rt, ps))}
            agree = np.array([all(key.get((rt[k], ps[k] + d)) is None or pred[key[(rt[k], ps[k] + d)]] == pred[k] for d in (-1, 1)) for k in range(len(pred))])
            sel = (conf >= 0.8) & agree
            clf = gbt().fit(np.concatenate([X[S], Xt[sel]]), np.concatenate([y[S], pred[sel]]))
            pt = clf.predict_proba(Xt)
        acc1 = (pt.argmax(1) == y[T]).mean()
        base.append(acc0); tta.append(acc1)
        print(f"{ref:7s} H{f+1}: source-only {acc0*100:.1f}  ->  +test-time self-training {acc1*100:.1f}  (pseudo-labelled {sel.mean()*100:.0f}% of windows)", flush=True)
    print(f"{ref:7s} MEAN source-only {np.mean(base)*100:.2f} -> self-training {np.mean(tta)*100:.2f} | worst {min(base)*100:.1f} -> {min(tta)*100:.1f}\n", flush=True)

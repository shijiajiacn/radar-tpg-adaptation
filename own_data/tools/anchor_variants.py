"""Which anchor estimate works best across sessions? Same features / classifier as anchor_feasibility.py.
Variants (all unsupervised; no labels of the test session are used):
  median        window median centring (v2)
  win_anchor    per-window static anchor (v3 'anchor')
  rec_anchor    anchor from all static points of the whole recording (one gesture, ~20-30 s)
  sess_anchor   anchor from all static points of the whole session (transductive upper bound)
  run_anchor    CAUSAL online calibration: recordings of a session are streamed in a random order; each window uses
                the median of all static points seen so far in that session (cold start: window anchor until
                >= 200 static points have been accumulated)
  sess+win      session anchor for direction + per-window shape (both feature sets concatenated)
"""
import sys, numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier

z = np.load(sys.argv[1]); P, ptr, lab, grp = z["points"], z["rec_ptr"], z["label"], z["group"]
V0 = float(sys.argv[2]) if len(sys.argv) > 2 else 0.15
EB = np.linspace(-60, 60, 25); AB = np.linspace(-30, 30, 13); VB = np.linspace(-2, 2, 17)


def ang(xyz):
    r = np.linalg.norm(xyz, axis=1)
    return np.degrees(np.arctan2(xyz[:, 0], xyz[:, 1])), np.degrees(np.arcsin(xyz[:, 2] / r))


def hist_feats(el, az, v, t):
    f = []
    for q in range(4):
        m = (t >= q / 4) & (t < (q + 1) / 4)
        f += list(np.histogram(el[m], EB)[0] / max(m.sum(), 1)) + list(np.histogram(az[m], AB)[0] / max(m.sum(), 1))
        f += [np.abs(v[m]).mean() if m.any() else 0, v[m].std() if m.sum() > 1 else 0]
    return f + list(np.histogram(v, VB)[0] / max(len(v), 1))


recs = []
for r in range(len(lab)):
    a = P[ptr[r]:ptr[r + 1]]; az, el = ang(a[:, :3]); v = np.nan_to_num(a[:, 3]); fr = a[:, 4]
    recs.append((az, el, v, fr))

sess_anchor, rec_anchor = {}, {}
for g in range(4):
    idx = np.where(grp == g)[0]
    st = [(recs[r][0][np.abs(recs[r][2]) < V0], recs[r][1][np.abs(recs[r][2]) < V0]) for r in idx]
    sess_anchor[g] = (np.median(np.concatenate([s[0] for s in st])), np.median(np.concatenate([s[1] for s in st])))
for r, (az, el, v, fr) in enumerate(recs):
    s = np.abs(v) < V0
    rec_anchor[r] = (np.median(az[s]), np.median(el[s])) if s.sum() >= 3 else (np.median(az), np.median(el))

# causal running anchor: random stream order per session (fixed seed)
rng = np.random.RandomState(0)
run_state = {}
order = {g: rng.permutation(np.where(grp == g)[0]) for g in range(4)}
rank = {r: k for g in range(4) for k, r in enumerate(order[g])}


def build(variant):
    X, y, gg = [], [], []
    for g in range(4):
        seen_az, seen_el = [], []
        for r in order[g]:
            az, el, v, fr = recs[r]
            for s in range(int(fr.min()), int(fr.max()) - 99, 25):
                m = (fr >= s) & (fr < s + 100)
                if m.sum() < 10:
                    continue
                st = m & (np.abs(v) < V0)
                if variant == "run_anchor":       # update the running pool with this window's static points first (causal)
                    seen_az.extend(az[st].tolist()); seen_el.extend(el[st].tolist())
                if variant == "median":
                    a0, e0 = np.median(az[m]), np.median(el[m])
                elif variant == "win_anchor":
                    a0, e0 = (np.median(az[st]), np.median(el[st])) if st.sum() >= 3 else (np.median(az[m]), np.median(el[m]))
                elif variant == "rec_anchor":
                    a0, e0 = rec_anchor[r]
                elif variant == "rec_causal":   # static points of this target from the start of the recording up to the window end
                    cm = (fr < s + 100) & (np.abs(v) < V0)
                    a0, e0 = (np.median(az[cm]), np.median(el[cm])) if cm.sum() >= 20 else                         ((np.median(az[st]), np.median(el[st])) if st.sum() >= 3 else (np.median(az[m]), np.median(el[m])))
                elif variant in ("sess_anchor", "sess+win"):
                    a0, e0 = sess_anchor[g]
                elif variant == "run_anchor":
                    if len(seen_el) >= 200:
                        a0, e0 = np.median(seen_az), np.median(seen_el)
                    else:
                        a0, e0 = (np.median(az[st]), np.median(el[st])) if st.sum() >= 3 else (np.median(az[m]), np.median(el[m]))
                t = (fr[m] - s) / 100.0
                f = hist_feats(el[m] - e0, az[m] - a0, v[m], t)
                if variant == "sess+win":
                    f += hist_feats(el[m] - np.median(el[m]), az[m] - np.median(az[m]), v[m], t)
                X.append(f); y.append(lab[r]); gg.append(g)
    return np.array(X), np.array(y), np.array(gg)


for variant in (sys.argv[3].split(",") if len(sys.argv) > 3 else ["median", "win_anchor", "rec_anchor", "run_anchor", "sess_anchor", "sess+win"]):
    X, y, g = build(variant)
    accs = []
    for f in range(4):
        clf = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.1, random_state=0).fit(X[g != f], y[g != f])
        accs.append((clf.predict(X[g == f]) == y[g == f]).mean())
    print(f"{variant:12s} LOSO per fold H1..H4: {np.round(np.array(accs) * 100, 1)}  mean {np.mean(accs) * 100:.2f}  worst {np.min(accs)*100:.1f}", flush=True)
print("session anchors (az, el):", {f"H{g+1}": tuple(round(float(x), 1) for x in v) for g, v in sess_anchor.items()})

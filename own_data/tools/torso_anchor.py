"""Hypothesis: near-static detections (|v| small) come mostly from the torso; their elevation is (a) nearly the
same for every gesture within a session and (b) shifted between sessions by the mounting offset. If true, the
elevation of moving (arm) points RELATIVE TO the static anchor is mounting-invariant and still gesture-specific."""
import numpy as np, collections, sys

z = np.load(sys.argv[1])
P, ptr, lab, grp = z["points"], z["rec_ptr"], z["label"], z["group"]
names = ["lane", "straight", "lwait", "lturn", "pullover", "stop", "slow", "rturn"]
V0 = float(sys.argv[2]) if len(sys.argv) > 2 else 0.15
static_frac = []
A = collections.defaultdict(list)   # (g,c) -> per-window [anchor_el, moving_el, rel_el, raw_all_el]
for r in range(len(lab)):
    a = P[ptr[r]:ptr[r + 1]]
    xyz, v, fr = a[:, :3], np.nan_to_num(a[:, 3]), a[:, 4]
    el = np.degrees(np.arcsin(xyz[:, 2] / np.linalg.norm(xyz, axis=1)))
    st = np.abs(v) < V0; static_frac.append(st.mean())
    for s in range(int(fr.min()), int(fr.max()) - 99, 50):
        m = (fr >= s) & (fr < s + 100)
        if (m & st).sum() < 5 or (m & ~st).sum() < 5:
            continue
        anc = np.median(el[m & st]); mov = np.median(el[m & ~st])
        A[(grp[r], lab[r])].append([anc, mov, mov - anc, np.median(el[m])])
print(f"fraction of near-static points (|v|<{V0}): {np.mean(static_frac):.2f}")
for k, nm in enumerate(["static anchor el", "moving-point el", "moving RELATIVE to anchor", "all points el (raw)"]):
    print(f"\n{nm}: mean per class x session")
    tab = np.full((8, 4), np.nan)
    for c in range(8):
        for g in range(4):
            if A[(g, c)]:
                tab[c, g] = np.array(A[(g, c)])[:, k].mean()
        print(f"  {names[c]:9s} " + "  ".join("   --  " if np.isnan(x) else f"{x:7.1f}" for x in tab[c]))
    # how much of the variance is session (column) vs class (row)?
    m = ~np.isnan(tab)
    grand = np.nanmean(tab)
    sess = np.nanmean(tab, 0) - grand; cls = np.nanmean(tab, 1) - grand
    print(f"  spread of session means: {np.nanmax(sess)-np.nanmin(sess):.1f} deg | spread of class means: {np.nanmax(cls)-np.nanmin(cls):.1f} deg")

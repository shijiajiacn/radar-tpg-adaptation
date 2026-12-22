"""What differs between sessions H1-H4? Per session (and per class x session):
direction statistics (azimuth/elevation centre and spread), per-window spatial spread after centring,
Doppler statistics, points per frame. Uses 4-s windows (100 frames) like the models."""
import numpy as np, collections, sys

z = np.load(sys.argv[1])
P, ptr, lab, grp = z["points"], z["rec_ptr"], z["label"], z["group"]
names = ["lane", "straight", "lwait", "lturn", "pullover", "stop", "slow", "rturn"]
S = collections.defaultdict(list)
for r in range(len(lab)):
    a = P[ptr[r]:ptr[r + 1]]
    xyz, v, fr = a[:, :3], np.nan_to_num(a[:, 3]), a[:, 4]
    rr = np.linalg.norm(xyz, axis=1)
    el = np.degrees(np.arcsin(xyz[:, 2] / rr)); az = np.degrees(np.arctan2(xyz[:, 0], xyz[:, 1]))
    for s in range(int(fr.min()), int(fr.max()) - 99, 50):
        m = (fr >= s) & (fr < s + 100)
        if m.sum() < 20:
            continue
        c = xyz[m] - np.median(xyz[m], 0)
        S[(grp[r], lab[r])].append([np.median(el[m]), np.median(az[m]), np.subtract(*np.percentile(el[m], [75, 25])),
                                    np.subtract(*np.percentile(az[m], [75, 25])), c[:, 0].std(), c[:, 1].std(), c[:, 2].std(),
                                    np.abs(v[m]).mean(), v[m].std(), m.sum() / 100.0])
cols = ["el_med", "az_med", "el_iqr", "az_iqr", "x_std", "y_std", "z_std", "|v|", "v_std", "pts/frame"]
print("per session (all classes):")
for g in range(4):
    a = np.concatenate([np.array(S[(g, c)]) for c in range(8) if S[(g, c)]])
    print(f"H{g+1}: " + "  ".join(f"{k} {a[:, i].mean():6.2f}" for i, k in enumerate(cols)))
print("\nper class x session, z_std (vertical spread after centring) and |v|:")
for c in range(8):
    print(f"{names[c]:9s} " + "  ".join(f"H{g+1}: z {np.array(S[(g,c)])[:,6].mean():.2f} |v| {np.array(S[(g,c)])[:,7].mean():.2f} el {np.array(S[(g,c)])[:,0].mean():6.1f}" if S[(g, c)] else f"H{g+1}:   --  " for g in range(4)))

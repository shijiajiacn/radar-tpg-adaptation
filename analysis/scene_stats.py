"""Per-scene statistics of recordings_v5 (project range axis, judged most plausible): detections per frame, subject range,
near-static share, share of detections far from the subject (clutter / interferer), and moving detections away from the subject."""
import numpy as np
z = np.load("data_v5/recordings_v5.npz", allow_pickle=False)
p, ptr, g, nf = z["points"], z["rec_ptr"], z["group"], z["full_frames"]
for s in range(4):
    R = np.where(g == s)[0]; dpf, rng, stat, far, mov, durs = [], [], [], [], [], []
    for i in R:
        q = p[ptr[i]:ptr[i + 1]]; r = np.linalg.norm(q[:, :3], axis=1); az = np.degrees(np.arctan2(q[:, 0], q[:, 1]))
        dpf.append(len(q) / nf[i]); rng.append(np.median(r)); stat.append(np.mean(np.abs(q[:, 3]) < 0.15))
        body = (np.abs(r - np.median(r)) < 0.6) & (np.abs(az - np.median(az)) < 10)
        far.append(np.mean(~body)); mov.append(np.mean((~body) & (np.abs(q[:, 3]) > 0.5))); durs.append(nf[i] * 0.04)
    print(f"H{s+1}: n={len(R)}, duration median {np.median(durs):.1f} s, detections/frame median {np.median(dpf):.2f}, "
          f"subject range median {np.median(rng):.2f} m (5-95%: {np.percentile(rng,5):.2f}-{np.percentile(rng,95):.2f}), "
          f"near-static share {100*np.mean(stat):.1f}%, off-subject share {100*np.mean(far):.1f}%, moving off-subject {100*np.mean(mov):.2f}%, "
          f"recordings with >5% moving off-subject: {np.sum(np.array(mov) > 0.05)}")

"""Convert the per-frame PCD files of the original MATLAB chain (folder data(xqb)) into one compact archive.
Output npz:
  points   float32 (P,5): x, y, z, intensity (NaN if absent), frame index within recording
  rec_ptr  int64  (R+1,): points of recording r are points[rec_ptr[r]:rec_ptr[r+1]]
  label    int64  (R,), group (H index 0-3) (R,), rec_id (R,), n_frames (R,)
Class order follows the paper: lane change, straight ahead, left turn waiting, left turn, pull over, stop, slow down, right turn."""
import os, re, sys
import numpy as np

ROOT, OUT = sys.argv[1], sys.argv[2]
CLASSES = ["变道", "直行", "左转待转", "左转弯", "靠边停车", "停车", "减速", "右转弯"]
pts, ptr, lab, grp, rid, nfr, frmax = [], [0], [], [], [], [], []
for ci, cn in enumerate(CLASSES):
    for h in sorted(os.listdir(os.path.join(ROOT, cn))):
        hp = os.path.join(ROOT, cn, h)
        for rec in sorted(os.listdir(hp), key=lambda s: int(s) if s.isdigit() else 10 ** 9):
            pc = os.path.join(hp, rec, "pointcloud")
            if not os.path.isdir(pc):
                continue
            frames = sorted(((int(re.findall(r"\d+", f)[0]), f) for f in os.listdir(pc) if f.endswith(".pcd")))
            rows = []
            for k, f in frames:
                L = open(os.path.join(pc, f), encoding="utf-8", errors="replace").read().splitlines()
                i = next(j for j, l in enumerate(L) if l.startswith("DATA"))
                for l in L[i + 1:]:
                    v = l.split()
                    if len(v) >= 3:
                        rows.append([float(v[0]), float(v[1]), float(v[2]), float(v[3]) if len(v) > 3 else np.nan, k])
            a = np.array(rows, np.float32).reshape(-1, 5)
            pts.append(a); ptr.append(ptr[-1] + len(a))
            lab.append(ci); grp.append(int(h[1:]) - 1); rid.append(int(rec)); nfr.append(len(frames))
            frmax.append(frames[-1][0] if frames else 0)
    print(cn, "recordings so far:", len(lab), flush=True)
np.savez_compressed(OUT, points=np.concatenate(pts), rec_ptr=np.array(ptr, np.int64), label=np.array(lab), group=np.array(grp),
                    rec_id=np.array(rid), n_frames=np.array(nfr), max_frame=np.array(frmax), classes=np.array(CLASSES))
print("saved", OUT, "recordings", len(lab), "points", ptr[-1])

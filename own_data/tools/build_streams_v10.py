"""Build the v10 multi-gesture streams from recordings_v5.npz (deterministic). Usage (inside radar_gesture_v4):
    python -I tools/build_streams_v10.py --data data/recordings_v5.npz --out-dir data
writes data/streams_v10_long.npz and data/streams_v10_short.npz (see src/streams_v10.py)."""
import argparse, os, sys
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
import streams_v10 as SV  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--data", required=True)
ap.add_argument("--out-dir", required=True)
a = ap.parse_args()
for regime in ("long", "short"):
    d = SV.build(a.data, regime)
    out = os.path.join(a.out_dir, f"streams_v10_{regime}.npz")
    np.savez(out, **d)
    nseg = np.diff(d["seg_ptr"])
    print(f"{out}: {len(d['label'])} streams, {len(d['seg_label'])} segments (per stream {nseg.min()}-{nseg.max()}), "
          f"{len(d['points'])} points, streams per scene {np.bincount(d['group']).tolist()}")

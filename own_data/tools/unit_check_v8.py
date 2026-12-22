"""v8 unit checks (CPU). Run from the package root after prep_cube: python tools/unit_check_v8.py
Checks: data fields, cube index vs recordings, window sampling, identical evaluation windows across representations,
the point part of 'fuse' equals the PN-GRU input of the same window, tensor shapes / finiteness, model forward and
classifier detection (skipped if torch is a test stub), calibration prefixes, outer-scene isolation."""
import argparse, os, sys
import numpy as np

sys.path.insert(0, os.getcwd())
from src import v8  # noqa: E402
from src import data as D  # noqa: E402
from src.calib_v8 import prefixes  # noqa: E402

DATA = os.environ.get("V8_DATA", "data/recordings_v5.npz")
STUB = getattr(__import__("torch"), "IS_STUB", False)


def main():
    rec = D.Recordings(DATA)
    z = np.load(DATA, allow_pickle=False)
    for k in ("points", "rec_ptr", "label", "group", "rec_id", "cube_id", "full_frames"):
        assert k in z.files, k
    assert np.isfinite(z["points"]).all() and rec.cube_id is not None
    c = v8.cube()
    for r in range(len(rec.label)):
        cid = int(rec.cube_id[r])
        assert c["n"][cid] == int(z["full_frames"][r]), (r, cid)
        assert rec.frame_range(r)[1] <= c["n"][cid]
    print(f"1. {len(rec.label)} recordings: cube index matches full_frames; point frames lie inside the cube")
    rows = v8.cube_rows(11, 100, 50, 1000, 5000)
    assert len(rows) == 100 and rows[0] == 5010 and rows[-1] == 5000 + 11 + 99 - 1 and np.all(np.diff(rows) == 1)
    rows = v8.cube_rows(990, 120, 50, 1000, 0)
    assert rows.max() == 999 and np.all(np.diff(rows) >= 0)
    print("2. window rows: W = 100 -> 100 consecutive frames; windows past the end are clipped")
    idx = np.arange(0, len(rec.label), max(1, len(rec.label) // 6))[:6]
    items = D.eval_windows(rec, idx)[:40]
    ds = {m: D.WindowDataset(rec, m, items=items, ref=("tdasc" if m in ("seq", "fuse") else "median"), v0=0.15, horizon=400)
          for m in ("seq", "rd", "ra", "fuse")}
    for i in range(len(items)):
        xs = {m: np.asarray(ds[m][i][0]) for m in ds}
        assert xs["rd"].shape == (50, 24, 96) and xs["ra"].shape == (50, 24, 64) and xs["fuse"].shape == (50, v8.PTS_STEP + 24 * 96)
        assert all(np.isfinite(x).all() for x in xs.values())
        assert np.array_equal(xs["fuse"][:, :v8.PTS_STEP], xs["seq"].reshape(50, -1)), "fuse point part != PN-GRU input"
        assert np.allclose(xs["fuse"][:, v8.PTS_STEP:].reshape(50, 24, 96), xs["rd"])
        for m in ("rd", "ra"):
            assert abs(xs[m].mean()) < 1e-3 and abs(xs[m].std() - 1) < 1e-2
        assert ds["rd"][i][1] == ds["seq"][i][1] == int(rec.label[items[i][0]])
    print(f"3. {len(items)} evaluation windows: identical items and labels across seq / rd / ra / fuse; fuse point part == "
          "PN-GRU input; cube parts standardised; shapes ok")
    for m in ("rd", "ra", "fuse"):
        dtr = D.WindowDataset(rec, m, rec_idx=idx, random_windows=True, augment=True, n_per_rec=3, seed=0,
                              ref=("tdasc" if m == "fuse" else "median"), v0=0.15, horizon=400)
        for i in range(len(dtr)):
            assert np.isfinite(np.asarray(dtr[i][0])).all()
    print("4. random augmented training windows are finite for rd / ra / fuse")
    if not STUB:
        import torch
        from src.models import build_model
        from src.tta import last_linear
        for b in ("RD-GRU", "RA-GRU", "Fuse-GRU"):
            model, mode = build_model(b, 8); model.eval()
            x = torch.stack([torch.as_tensor(np.asarray(ds[mode][i][0])) for i in range(4)])
            with torch.no_grad():
                out, f = model(x, return_feat=True)
            assert out.shape == (4, 8) and f.shape == (4, 256) and last_linear(model) is model.head[-1]
        print("5. RD-GRU / RA-GRU / Fuse-GRU forward ok; frozen classifier = last linear layer of the head")
    else:
        print("5. (skipped: torch stub)")
    for outer in sorted(set(rec.group.tolist())):
        te = np.where(rec.group == outer)[0]
        order = np.random.RandomState(1000).permutation(np.sort(te))
        try:
            pre, cum = prefixes(rec, order, [1, 2, 5, 10])
        except SystemExit:
            print(f"   scene {outer}: too short for the budgets (subset data)"); continue
        ks = [pre[t] for t in (1, 2, 5, 10)]
        assert ks == sorted(ks) and all(cum[pre[t] - 1] >= 60 * t for t in pre) and ks[-1] < len(order)
        assert all(cum[pre[t] - 2] < 60 * t for t in pre if pre[t] >= 2)
        print(f"6. scene {outer}: prefix recordings {ks}, evaluation recordings {len(order) - ks[-1]}")
    print("UNIT CHECK V8 PASSED")


if __name__ == "__main__":
    main()

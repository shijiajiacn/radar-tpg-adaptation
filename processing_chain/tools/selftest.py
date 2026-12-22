"""Offline self-test: (1) the fixture frame (right turn / H1 / 1, frame 115) is reproduced exactly, including
x, y, z and v, by the full Python chain; (2) synthetic end-to-end run of all stages."""
import shutil, sys, tempfile
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))
from src.adc import DV, encode, N
from src.chain import frame_points, findpeaks
from src import stages


def main():
    assert findpeaks(np.array([0, 2, 2, 1, 3, 1, 5.])) == [1, 4]
    b = (HERE / "fixtures" / "frame_115.bin").read_bytes()
    ref = np.array([[float(v) for v in l.split()] for l in open(HERE / "fixtures" / "frame_115.pcd")
                    if l[:1] in "-0123456789" and len(l.split()) == 4])
    for var in ("SOCA_cm", "SOCA_doppler"):
        p, _, _ = frame_points(b, var, 12.0)
        k = lambda a: np.lexsort((np.rint(a[:, 3] / DV), np.linalg.norm(a[:, :3], axis=1).round(6)))
        assert p is not None and len(p) == len(ref)
        d = np.abs(p[k(p)][:, :4] - ref[k(ref)]).max()
        assert d < 1e-9, d
    print(f"1. fixture: 13 points reproduced, max |diff| in x, y, z, v = {d:.1e}")

    tmp = Path(tempfile.mkdtemp()); raw, out = tmp / "raw", tmp / "out"; out.mkdir()
    rng = np.random.default_rng(1)

    def make(rel, nf):
        (raw / rel).parent.mkdir(parents=True, exist_ok=True)
        fb = []
        for f in range(nf):
            x = (rng.normal(size=(N, 3, 4, N)) + 1j * rng.normal(size=(N, 3, 4, N))) * 3
            for _ in range(3):
                rb, db = int(rng.integers(80, 95)), int(rng.integers(-30, 30))
                tone = np.exp(2j * np.pi * (np.arange(N)[:, None] * db / N + np.arange(N)[None, :] * rb / N))
                x = x + 5 * tone[:, None, None, :] * np.exp(2j * np.pi * rng.random((1, 3, 4, 1)))
            fb.append(encode(x))
        (raw / rel).write_bytes(b"".join(fb))

    keys = [("A", "H1", "1"), ("A", "H1", "2"), ("B", "H1", "1"), ("B", "H1", "2")]
    for g, h, r in keys: make(f"{g}/{h}/{r}.bin", 12)
    shutil.copy(raw / "A/H1/1.bin", raw / "A/H1/7.bin")          # byte-identical duplicate, not in v4
    make("B/H2/1.bin", 12)                                       # new recording, not in v4
    P, ptr = [], [0]
    for g, h, r in keys:
        for f, fbytes in stages.read_frames(raw / f"{g}/{h}/{r}.bin"):
            p, _, _ = frame_points(fbytes, "SOCA_cm", 12.0)
            if p is not None: P.append(np.c_[p[:, :4], np.full(len(p), f)])
        ptr.append(sum(len(x) for x in P))
    P = np.concatenate(P).astype(np.float32)
    P[ptr[3]:ptr[3] + 2, 3] = np.nan                             # mimic v4 missing velocities
    np.savez(tmp / "v4.npz", points=P, rec_ptr=np.array(ptr), classes=np.array(["A", "B"]), label=np.array([0, 0, 1, 1]),
             group=np.array([0, 0, 0, 0]), rec_id=np.array(["1", "2", "1", "2"]))
    stages.calibrate(raw, out, tmp / "v4.npz", "A", "H1", 2)
    stages.rebuild(raw, out, 2)
    stages.compare(out, tmp / "v4.npz")
    cv = stages.read_csv(out / "compare_v4.csv")
    assert all(r["verdict"] == "SOURCE_CONFIRMED" and float(r["exact_frame_fraction"]) == 1.0 for r in cv), cv
    assert max(float(r["xyz_maxdiff_p99_m"]) for r in cv) < 1e-5
    stages.assemble(out, tmp / "v4.npz")
    z = dict(np.load(out / "recordings_v5.npz", allow_pickle=False))
    assert len(z["label"]) == 5 and "A/H1/7.bin" not in z["source_file"].tolist() and (z["v4_index"] < 0).sum() == 1
    assert np.isfinite(z["points"]).all()
    stages.summary(out)
    print("2. synthetic: calibration, rebuild, 4/4 SOURCE_CONFIRMED with exact frames, duplicate dropped, new recording kept")
    shutil.rmtree(tmp, ignore_errors=True)
    print("SELFTEST PASSED")


if __name__ == "__main__":
    main()

"""v10 unit checks (run inside radar_gesture_v4: python tools/unit_check_v10.py [--data data/recordings_v5.npz] [--local]).
1. stream builder on the real data, both regimes: every point used exactly once and unchanged except the frame shift;
   segments contiguous; no two consecutive segments with the same gesture; segment / stream lengths; scenes kept apart;
2. window labels, causal smoothing, command logic on hand-made cases; aggregator metrics on perfect predictions;
3. (needs torch; skipped with --local) src.data.Recordings reads a streams file, T.splits of a v8 source run returns the
   streams of its test scene, and the v10 entry patch removes --streams and swaps the data file."""
import argparse, glob, json, os, sys
import numpy as np

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, os.path.join(ROOT, "src"))
import streams_v10 as SV  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--data", default="data/recordings_v5.npz")
ap.add_argument("--local", action="store_true")
a = ap.parse_args()
z = np.load(a.data, allow_pickle=False)
P, ptr, lab, grp = z["points"], z["rec_ptr"], z["label"], z["group"]
fails = []


def check(cond, msg):
    print(("ok   " if cond else "FAIL ") + msg)
    if not cond:
        fails.append(msg)


built = {}
for regime in ("long", "short"):
    d = SV.build(a.data, regime); built[regime] = d
    sp, segp = d["rec_ptr"], d["seg_ptr"]
    used = np.zeros(len(P), np.int64); exact = True; contig = True; alt = True; scene_ok = True
    seg_len = d["seg_hi"] - d["seg_lo"] + 1
    for r in range(len(d["label"])):
        q = d["points"][sp[r]:sp[r + 1]]
        a0, a1 = segp[r], segp[r + 1]
        lo, hi, sl, srec = d["seg_lo"][a0:a1], d["seg_hi"][a0:a1], d["seg_label"][a0:a1], d["seg_src_rec"][a0:a1]
        contig &= lo[0] == 1 and np.all(lo[1:] == hi[:-1] + 1)
        alt &= np.all(sl[1:] != sl[:-1])
        scene_ok &= np.all(grp[srec] == d["group"][r]) and d["label"][r] == sl[0]
        for k in range(a1 - a0):
            j = a0 + k; sr = d["seg_src_rec"][j]
            src = P[ptr[sr]:ptr[sr + 1]]
            m = (src[:, 4] >= d["seg_src_lo"][j]) & (src[:, 4] <= d["seg_src_hi"][j])
            mine = q[(q[:, 4] >= lo[k]) & (q[:, 4] <= hi[k])]
            s2 = src[m].copy(); s2[:, 4] += lo[k] - d["seg_src_lo"][j]
            exact &= len(mine) == len(s2) and np.array_equal(np.sort(mine.view("V20"), axis=0), np.sort(s2.view("V20"), axis=0))
            exact &= lab[sr] == sl[k]
            used[ptr[sr]:ptr[sr + 1]][m] += 1
    check(np.all(used == 1), f"{regime}: every point used exactly once ({len(P)} points)")
    check(bool(exact), f"{regime}: segment points identical to the source frames (shifted)")
    check(bool(contig), f"{regime}: segments contiguous, frames start at 1")
    check(bool(alt), f"{regime}: no two consecutive segments with the same gesture")
    check(bool(scene_ok), f"{regime}: streams contain one scene; placeholder label = first segment")
    lens = np.array([d["seg_hi"][segp[r + 1] - 1] for r in range(len(d["label"]))])
    check(lens.min() >= SV.STREAM_FRAMES // 2, f"{regime}: stream length >= {SV.STREAM_FRAMES // 2} frames (min {lens.min()}, max {lens.max()})")
    if regime == "short":
        check(seg_len.min() >= SV.SEG_MIN and seg_len.max() < SV.SEG_MAX + SV.SEG_MIN, f"short: segment length {seg_len.min()}-{seg_len.max()} frames")
    else:
        check(len(seg_len) == len(lab), "long: one segment per recording")
    d2 = SV.build(a.data, regime)
    check(all(np.array_equal(d[k], d2[k]) for k in d), f"{regime}: build is deterministic")

# hand-made cases ---------------------------------------------------------------------------------------------
tmp = os.path.join(ROOT, "_v10_unit_tmp.npz")
np.savez(tmp, group=np.array([0]), seg_ptr=np.array([0, 2]), seg_lo=np.array([1, 201]), seg_hi=np.array([200, 500]),
         seg_label=np.array([3, 5]), regime=np.array("short"))
S = SV.Streams(tmp); os.remove(tmp)
y, mixed = S.window_labels(0, np.array([1, 101, 150, 151, 176, 201, 401]))
check(y.tolist() == [3, 3, 3, 5, 5, 5, 5] and mixed.tolist() == [False, False, True, True, True, False, False],
      f"window labels / switch flags {y.tolist()} {mixed.tolist()} (start 150: 51 vs 49 frames -> 3; start 151: tie -> later segment)")
Pm = np.eye(3)[[0, 1, 1, 1]].astype(float)
sm = SV.causal_smooth(Pm, np.arange(4), 2)
check(np.allclose(sm[1], [0.5, 0.5, 0]) and np.allclose(sm[0], [1, 0, 0]), "causal smoothing")
act, iss = SV.commands(np.array([0, 0, 0, 1, 1, 2, 2, 2, 2, 0]))
check(act.tolist() == [-1, -1, 0, 0, 0, 0, 0, 2, 2, 2] and iss.tolist() == [2, 7], f"commands {act.tolist()} {iss.tolist()}")
starts = np.arange(1, 402, 25); ends = starts + SV.W - 1
yy, _ = S.window_labels(0, starts)
dd = SV.stream_decisions(yy, ends, S, 0)
check(dd["seg_hit"] == [True, True] and dd["wrong_issued"] == 0, f"decisions on perfect window predictions {dd}")

# aggregator on perfect predictions (real short streams, scene 0) ----------------------------------------------
import importlib.util  # noqa: E402
tmp = os.path.join(ROOT, "_v10_unit_streams.npz"); np.savez(tmp, **built["short"])
S = SV.Streams(tmp)
spec = importlib.util.spec_from_file_location("agg", os.path.join(ROOT, "src", "aggregate_v10.py"))
src_txt = open(os.path.join(ROOT, "src", "aggregate_v10.py"), encoding="utf-8").read().replace("from .streams_v10 import", "from streams_v10 import")
agg = {}; exec(compile(src_txt, "aggregate_v10", "exec"), agg)
d = built["short"]; recs, sts = [], []
for r in np.flatnonzero(d["group"] == 0):
    q = d["points"][d["rec_ptr"][r]:d["rec_ptr"][r + 1], 4]
    s = list(range(int(q.min()), int(q.max()) - SV.W + 2, SV.STRIDE)); recs += [r] * len(s); sts += s
recs, sts = np.array(recs), np.array(sts)
Y = np.concatenate([S.window_labels(r, sts[recs == r])[0] for r in np.unique(recs)])
e = agg["evaluate"](np.eye(8)[Y], recs, sts, S, 0)
check(e["k1"]["acc"] == 1.0 and e["k1"]["seg_recognized"] > 0.99 and e["k1"]["wrong_cmd_per_min"] == 0,
      f"aggregator on perfect predictions: acc {e['k1']['acc']}, segments {e['k1']['seg_recognized']:.3f}, "
      f"wrong/min {e['k1']['wrong_cmd_per_min']}, switch windows {100 * e['mixed_share']:.1f} %, k5 acc {e['k5']['acc']:.3f}")
check(abs(agg["flip_rate"](np.eye(8)[Y], recs, sts) - np.mean(np.concatenate([np.diff(Y[recs == r]) != 0 for r in np.unique(recs)]))) < 1e-12, "flip rate")

# torch-dependent checks ---------------------------------------------------------------------------------------
if a.local:
    print("skip (--local): Recordings / T.splits / entry patch")
else:
    sys.path.pop(0); sys.path.insert(0, ROOT)
    import argparse as _ap
    from src import v8  # noqa: F401
    from src import v9  # noqa: F401
    from src.data import Recordings, eval_windows
    from src import train as T
    rec = Recordings(tmp)
    check(len(rec.label) == len(d["label"]), "Recordings reads a streams file")
    runs = sorted(glob.glob("runs_v8/a_main_src/*__o2__s0/run.json"))
    check(len(runs) > 0, "v8 source run found for T.splits")
    if runs:
        ra = json.load(open(runs[0]))
        _, _, te = T.splits(rec, _ap.Namespace(**ra))
        check(set(te.tolist()) == set(np.flatnonzero(d["group"] == 2).tolist()), f"T.splits -> streams of scene 2 ({len(te)})")
        it = eval_windows(rec, te)
        check(len(it) > 0 and all(rec.group[r] == 2 for r, _ in it), f"eval_windows on streams: {len(it)} windows")
    sys.argv = ["x", "--src", "s", "--streams", tmp, "--out", "o"]
    from src import v10
    v10.take_streams_arg()
    check(sys.argv == ["x", "--src", "s", "--out", "o"], "entry patch removes --streams")
    r2 = Recordings("data/recordings_v5.npz")
    check(len(r2.label) == len(d["label"]) and getattr(r2, "v10_streams", "") == tmp, "entry patch swaps recordings_v5 for the streams")
os.remove(tmp)
print("UNIT CHECK V10 " + ("PASSED" if not fails else f"FAILED ({len(fails)})"))
sys.exit(1 if fails else 0)

"""v10 multi-gesture streams (pure numpy; no torch). Used by tools/build_streams_v10.py, src/aggregate_v10.py and
tools/unit_check_v10.py.

Every recording of recordings_v5 holds ONE gesture. Real traffic direction switches between gestures. v10 builds
continuous streams in which the gesture changes, from the recordings of one scene, and runs the unchanged v8 / v9
methods on them (scene = the test scene of the LOSO source model; nothing else changes).

Regimes (both use EVERY frame of every recording of the scene exactly once):
  long  : a segment is a whole recording (about 40 s).
  short : every recording is cut into consecutive pieces of U{200..400} frames (8-16 s); a remainder shorter than
          200 frames is merged into the last piece.
Order: the segments of a scene are put in one random sequence in which consecutive segments always have DIFFERENT
gestures (random choice among the other gestures, weighted by the number of remaining segments; a gesture is forced
when it would otherwise become infeasible). The sequence is cut into streams at segment boundaries as soon as a
stream reaches STREAM_FRAMES frames (240 s); a final remainder shorter than STREAM_FRAMES / 2 is appended to the
previous stream. Frame numbers are renumbered consecutively within each stream (segment k occupies frames
[lo_k, hi_k], hi_k + 1 = lo_{k+1}); the points keep their position, velocity and relative frame.
Output npz (same layout as recordings_v5 for points / rec_ptr / label / group, so src.data.Recordings reads it):
  points (N, 5) [x, y, z, v, frame], rec_ptr, group (scene), label (= label of the FIRST segment: a placeholder that the
  adaptation engines only print; v10 metrics never use it), seg_ptr (n_streams + 1), seg_lo, seg_hi (inclusive,
  renumbered frames), seg_label, seg_src_rec, seg_src_lo, seg_src_hi (original recording and frames).
"""
import numpy as np

W, STRIDE, FRAME_S = 100, 25, 0.04
STREAM_FRAMES = 6000
SEG_MIN, SEG_MAX = 200, 400
SEEDS = {"long": 1000, "short": 1001}
M_CONSEC = 3


# ------------------------------------------------------------------------------------------------ building
def chunks_of_recording(fr, regime, rng):
    a, b = int(fr.min()), int(fr.max())
    if regime == "long":
        return [(a, b)]
    out, pos = [], a
    while pos <= b:
        hi = min(pos + rng.randint(SEG_MIN, SEG_MAX + 1) - 1, b)
        if b - hi < SEG_MIN:
            hi = b
        out.append((pos, hi)); pos = hi + 1
    return out


def feasible(cnt, prev):
    """Can the multiset cnt (label -> count) be ordered with no two equal neighbours and not starting with prev?"""
    n = sum(cnt.values())
    return all(v <= (n + 1) // 2 for v in cnt.values()) and cnt.get(prev, 0) <= n // 2


def order_segments(labels, rng):
    """Random order of segment indices with no two consecutive equal labels (labels: list of ints). Among the labels
    that keep the remainder feasible, the next label is drawn with probability proportional to its remaining count."""
    rem = {}
    for i in rng.permutation(len(labels)):
        rem.setdefault(int(labels[i]), []).append(int(i))
    if not feasible({c: len(v) for c, v in rem.items()}, None):
        raise RuntimeError("no ordering without equal neighbours exists")
    seq, prev = [], None
    while rem:
        cnt = {c: len(v) for c, v in rem.items()}
        cand = []
        for c in sorted(cnt):
            if c == prev:
                continue
            nxt = dict(cnt); nxt[c] -= 1
            if feasible({k: v for k, v in nxt.items() if v}, c):
                cand.append(c)
        w = np.array([cnt[c] for c in cand], np.float64)
        c = cand[int(rng.choice(len(cand), p=w / w.sum()))]
        seq.append(rem[c].pop()); prev = c
        if not rem[c]:
            del rem[c]
    return seq


def build(path, regime):
    z = np.load(path, allow_pickle=False)
    P, ptr, lab, grp = z["points"], z["rec_ptr"], z["label"], z["group"]
    rng = np.random.RandomState(SEEDS[regime])
    pts, rptr, s_label, s_group = [], [0], [], []
    seg = {k: [] for k in ("lo", "hi", "label", "src_rec", "src_lo", "src_hi")}
    sptr = [0]
    for g in sorted(set(grp.tolist())):
        segs = []                                       # (rec, lo, hi, label)
        for r in np.where(grp == g)[0]:
            fr = P[ptr[r]:ptr[r + 1], 4]
            segs += [(int(r), a, b, int(lab[r])) for a, b in chunks_of_recording(fr, regime, rng)]
        seq = [segs[i] for i in order_segments([s[3] for s in segs], rng)]
        streams, cur, n = [], [], 0
        for s in seq:
            cur.append(s); n += s[2] - s[1] + 1
            if n >= STREAM_FRAMES:
                streams.append(cur); cur, n = [], 0
        if cur:
            if n < STREAM_FRAMES // 2 and streams:
                streams[-1] += cur
            else:
                streams.append(cur)
        for st in streams:
            f0, block = 1, []
            for r, a, b, c in st:
                q = P[ptr[r]:ptr[r + 1]]
                q = q[(q[:, 4] >= a) & (q[:, 4] <= b)].copy()
                q[:, 4] = q[:, 4] - a + f0
                block.append(q)
                for k, v in zip(("lo", "hi", "label", "src_rec", "src_lo", "src_hi"), (f0, f0 + b - a, c, r, a, b)):
                    seg[k].append(v)
                f0 += b - a + 1
            q = np.concatenate(block)
            pts.append(q); rptr.append(rptr[-1] + len(q)); s_label.append(st[0][3]); s_group.append(g)
            sptr.append(sptr[-1] + len(st))
    return dict(points=np.concatenate(pts).astype(np.float32), rec_ptr=np.array(rptr, np.int64),
                label=np.array(s_label, np.int64), group=np.array(s_group, np.int64), seg_ptr=np.array(sptr, np.int64),
                **{f"seg_{k}": np.array(v, np.int64) for k, v in seg.items()}, regime=np.array(regime))


# ------------------------------------------------------------------------------------------------ evaluation
class Streams:
    def __init__(self, path):
        z = np.load(path, allow_pickle=False)
        self.group, self.seg_ptr = z["group"], z["seg_ptr"]
        self.lo, self.hi, self.lab = z["seg_lo"], z["seg_hi"], z["seg_label"]
        self.regime = str(z["regime"])

    def segs(self, r):
        a, b = self.seg_ptr[r], self.seg_ptr[r + 1]
        return self.lo[a:b], self.hi[a:b], self.lab[a:b]

    def window_labels(self, r, starts):
        """Majority gesture of the frames [s, s + W) (ties: the later segment) and whether the window spans a switch."""
        lo, hi, lab = self.segs(r)
        y, mixed = np.zeros(len(starts), np.int64), np.zeros(len(starts), bool)
        for k, s in enumerate(starts):
            ov = np.clip(np.minimum(hi, s + W - 1) - np.maximum(lo, s) + 1, 0, None)
            j = np.flatnonzero(ov == ov.max())[-1]
            y[k] = lab[j]
            nz = np.flatnonzero(ov > 0)
            mixed[k] = len(set(lab[nz].tolist())) > 1
        return y, mixed

    def label_at(self, r, frames):
        lo, hi, lab = self.segs(r)
        j = np.searchsorted(lo, frames, side="right") - 1
        return lab[np.clip(j, 0, len(lab) - 1)]


def causal_smooth(P, order_idx, k):
    """Mean probability of the current and k-1 previous windows (indices order_idx, in stream order)."""
    Q = P[order_idx]; c = np.cumsum(Q, 0); out = np.empty_like(Q)
    for j in range(len(Q)):
        lo = max(0, j - k + 1)
        out[j] = (c[j] - (c[lo - 1] if lo > 0 else 0)) / (j - lo + 1)
    return out


def commands(pred, M=M_CONSEC):
    """A command is issued when the (smoothed) prediction has been the same class for M consecutive steps and differs
    from the active command. Returns the active command after every step (-1 before the first command) and the steps
    at which a command was issued."""
    act, cur, issued = np.full(len(pred), -1, np.int64), -1, []
    for j in range(len(pred)):
        if j >= M - 1 and np.all(pred[j - M + 1:j + 1] == pred[j]) and pred[j] != cur:
            cur = int(pred[j]); issued.append(j)
        act[j] = cur
    return act, np.array(issued, np.int64)


def stream_decisions(pred, ends, S, r):
    """Command-level metrics of one stream. ends: last frame of every window (stream order).
    seg_hit: per segment, whether the active command equals the segment's gesture at some window end inside it;
    latency_s: for hit segments, seconds from the segment start to the first such window end;
    wrong_issued: issued commands whose class differs from the gesture at the time of issue;
    wrong_time: window ends at which an active command differs from the current gesture."""
    lo, hi, lab = S.segs(r)
    act, issued = commands(pred)
    cur = S.label_at(r, ends)
    hit, lat = [], []
    for a, b, c in zip(lo, hi, lab):
        m = np.flatnonzero((ends >= a) & (ends <= b))
        if not len(m):
            continue
        ok = m[act[m] == c]
        hit.append(len(ok) > 0)
        if len(ok):
            lat.append((ends[ok[0]] - a + 1) * FRAME_S)
    return {"seg_hit": hit, "latency_s": lat, "n_issued": len(issued),
            "wrong_issued": int(np.sum(act[issued] != cur[issued])) if len(issued) else 0,
            "wrong_time": int(np.sum((act >= 0) & (act != cur))), "n_steps": len(pred)}


def content_digest(path):
    """sha256 over the arrays (name, dtype, shape, bytes) of a streams file: independent of zip metadata."""
    import hashlib
    z = np.load(path, allow_pickle=False); h = hashlib.sha256()
    for k in sorted(z.files):
        a = np.ascontiguousarray(z[k]); h.update(f"{k}|{a.dtype.str}|{a.shape}".encode()); h.update(a.tobytes())
    return h.hexdigest()

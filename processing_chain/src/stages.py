"""Stages: calibrate, rebuild, compare, assemble, summary. Raw directory is opened read-only."""
import csv, hashlib, json, os, re, sys, time
from collections import Counter, defaultdict
from multiprocessing import Pool
from pathlib import Path
import numpy as np
from .adc import DR, DV, FRAME_BYTES, N, pcd_cells
from .chain import frame_points, noise, rd_cube

VARIANTS = ("SOCA_cm", "SOCA_doppler")
ALPHAS = np.round(np.arange(11.0, 13.5 + 1e-9, 0.005), 3)
RCROP = np.arange(72, 96)          # 24 range bins on the project axis (all old points lie in 84..94)
NFFT_RA = 64


def write_csv(path, rows):
    with open(path, "w", newline="", encoding="utf-8-sig") as fh:
        w = csv.DictWriter(fh, list(rows[0].keys())); w.writeheader(); w.writerows(rows)


def read_csv(path):
    with open(path, encoding="utf-8-sig") as fh: return list(csv.DictReader(fh))


def list_raw(raw):
    out = []
    for d, _, fs in os.walk(raw):
        for f in fs:
            if f.lower().endswith(".bin"):
                out.append(str(Path(d, f).relative_to(raw)).replace(os.sep, "/"))
    return sorted(out)


def key_of(rel):
    p = rel.split("/")
    return (p[0], p[1], Path(rel).stem) if len(p) == 3 and re.fullmatch(r"H\d+", p[1]) else None


def load_v4(npz):
    z = np.load(npz, allow_pickle=False)
    P, ptr = z["points"], z["rec_ptr"]
    recs = []
    for i in range(len(z["label"])):
        a = P[ptr[i]:ptr[i + 1]]
        fr = np.rint(a[:, 4]).astype(int)
        frames, unscorable = {}, set()
        for f in np.unique(fr):
            b = a[fr == f]
            if np.isfinite(b[:, :4]).all(): frames[int(f)] = b
            else: unscorable.add(int(f))
        recs.append(dict(i=i, key=(str(z["classes"][z["label"][i]]), f"H{int(z['group'][i]) + 1}", str(z["rec_id"][i])),
                         frames=frames, unscorable=unscorable))
    return recs, [str(c) for c in z["classes"]]


def read_frames(path):
    """Yield (1-based frame, bytes) for every complete frame, sequentially."""
    with open(path, "rb") as fh:
        f = 0
        while True:
            b = fh.read(FRAME_BYTES)
            if len(b) < FRAME_BYTES: return
            f += 1
            yield f, b


# ---------------- calibrate ----------------
def _calib_one(args):
    path, frames = args
    cnt = {v: np.zeros(len(ALPHAS), int) for v in VARIANTS}; n = 0
    for f, b in read_frames(path):
        if f not in frames or not any(b): continue
        cells, _ = pcd_cells(frames[f])
        D = rd_cube(b); A = np.abs(D).sum(2) / np.sqrt(12)
        m = np.zeros(A.shape, bool)
        for r, d in cells: m[r % N, d % N] = True
        for v in VARIANTS:
            ratio = A / np.maximum(noise(A, v), 1e-30)
            lo, hi = ratio[~m].max(), ratio[m].min()        # exact iff lo <= alpha < hi
            cnt[v] += (ALPHAS >= lo) & (ALPHAS < hi)
        n += 1
    return cnt, n


def calibrate(raw, out, npz, gesture, group, workers):
    recs, _ = load_v4(npz)
    jobs = [(Path(raw) / f"{g}/{h}/{r}.bin", rec["frames"]) for rec in recs for (g, h, r) in [rec["key"]]
            if g == gesture and h == group and (Path(raw) / f"{g}/{h}/{r}.bin").exists()]
    if not jobs: sys.exit(f"no calibration recordings for {gesture}/{group}")
    tot = {v: np.zeros(len(ALPHAS), int) for v in VARIANTS}; n = 0
    with Pool(workers) as pool:
        for c, k in pool.imap(_calib_one, jobs):
            for v in VARIANTS: tot[v] += c[v]
            n += k
    best_v = max(VARIANTS, key=lambda v: tot[v].max())
    top = np.nonzero(tot[best_v] == tot[best_v].max())[0]
    alpha = float(ALPHAS[top[len(top) // 2]])             # middle of the maximal plateau
    write_csv(out / "calibration_grid.csv", [dict(variant=v, alpha=float(a), exact_frames=int(tot[v][j]), frames=n)
                                             for v in VARIANTS for j, a in enumerate(ALPHAS)])
    meta = dict(gesture=gesture, group=group, recordings=len(jobs), frames=n, variant=best_v, alpha=alpha,
                exact_fraction=float(tot[best_v].max() / max(n, 1)),
                plateau=[float(ALPHAS[top[0]]), float(ALPHAS[top[-1]])],
                other_variant_best={v: float(tot[v].max() / max(n, 1)) for v in VARIANTS})
    json.dump(meta, open(out / "calibration.json", "w"), indent=1); print(meta, flush=True)


# ---------------- rebuild ----------------
_RA_PH = np.exp(-1j * (2 * np.pi * ((np.arange(N) + 1) - N / 2) / (3 * N))[None, :, None, None] * np.arange(3)[None, None, :, None])


def ra_map(D):
    """Range-azimuth magnitude on the crop: TDM-compensated azimuth row (slots 0,1 = 8 elements), 64-pt FFT,
    summed over Doppler bins."""
    x = D[RCROP].reshape(len(RCROP), N, 3, 4)[:, :, :2, :] * _RA_PH[:, :, :2, :]
    row = x.reshape(len(RCROP), N, 8)                                    # azimuth positions 0..7
    s = np.fft.fftshift(np.fft.fft(row, NFFT_RA, axis=2), axes=2)
    return np.abs(s).sum(1)


def _rebuild_one(args):
    raw, rel, cube_dir, variant, alpha, fid = args
    h = hashlib.sha256(); pts, status, rd, ra, frames = [], [], [], [], []
    for f, b in read_frames(Path(raw) / rel):
        h.update(b); frames.append(f)
        if not any(b):
            status.append(0); rd.append(np.zeros((len(RCROP), N), np.float16)); ra.append(np.zeros((len(RCROP), NFFT_RA), np.float16)); continue
        p, D, A = frame_points(b, variant, alpha)
        rd.append((20 * np.log10(A[RCROP] + 1e-30)).astype(np.float16))
        ra.append((20 * np.log10(ra_map(D) + 1e-30)).astype(np.float16))
        if p is None:
            status.append(1 if not (A > alpha * noise(A, variant)).any() else 2)
        else:
            status.append(3)
            pts.append(np.c_[p[:, :4], np.full(len(p), f), p[:, 4:]])
    with open(Path(raw) / rel, "rb") as fh:                     # hash the tail as well
        fh.seek(len(frames) * FRAME_BYTES); h.update(fh.read())
    P = np.concatenate(pts).astype(np.float32) if pts else np.zeros((0, 8), np.float32)
    np.savez_compressed(Path(cube_dir) / f"{fid:04d}.npz", frames=np.array(frames, np.int32), status=np.array(status, np.int8),
                        rd_db=np.stack(rd) if rd else np.zeros((0, len(RCROP), N), np.float16),
                        ra_db=np.stack(ra) if ra else np.zeros((0, len(RCROP), NFFT_RA), np.float16),
                        points=P, range_bins=RCROP)
    st = Counter(status)
    return dict(file_id=fid, file=rel, sha256=h.hexdigest(), full_frames=len(frames), zero_frames=st[0],
                no_detection_frames=st[1], doa_dropped_frames=st[2], point_frames=st[3], points=len(P))


def rebuild(raw, out, workers, limit=None):
    cal = json.load(open(out / "calibration.json"))
    files = list_raw(raw)
    if limit: files = files[:limit]
    cube = out / "cube"; cube.mkdir(exist_ok=True)
    rows = []
    with Pool(workers) as pool:
        for i, r in enumerate(pool.imap(_rebuild_one, [(str(raw), f, str(cube), cal["variant"], cal["alpha"], k)
                                                     for k, f in enumerate(files)])):
            rows.append(r)
            if (i + 1) % 10 == 0 or i + 1 == len(files): print(f"  rebuild {i+1}/{len(files)}", flush=True)
    write_csv(out / "rebuild_files.csv", rows)


def load_cube_points(out, fid):
    z = np.load(out / "cube" / f"{fid:04d}.npz", allow_pickle=False)
    P = z["points"]; fr = P[:, 4].astype(int)
    return {int(f): P[fr == f] for f in np.unique(fr)}, z["frames"], z["status"]


# ---------------- compare with v4 ----------------
def compare(out, npz):
    recs, _ = load_v4(npz)
    files = {key_of(r["file"]): r for r in read_csv(out / "rebuild_files.csv")}
    rows = []
    for rec in recs:
        fr = files.get(rec["key"])
        row = dict(v4_index=rec["i"], gesture=rec["key"][0], group=rec["key"][1], recording=rec["key"][2])
        if fr is None:
            rows.append({**row, "file": "", "verdict": "NO_FILE"}); continue
        new, frames, status = load_cube_points(out, int(fr["file_id"]))
        f1s, exact, dmax, dpos, presence = [], 0, 0.0, [], 0
        for f in frames.tolist():
            if f in rec["unscorable"]: continue
            a, b = rec["frames"].get(f), new.get(f)
            ca = pcd_cells(a)[0] if a is not None else set()
            cb = set(zip(b[:, 7].astype(int).tolist(), (np.rint(b[:, 3] / DV).astype(int) + N // 2).tolist())) if b is not None else set()
            presence += int((a is None) == (b is None))
            f1s.append(1.0 if not ca and not cb else 2 * len(ca & cb) / (len(ca) + len(cb)))
            if ca == cb:
                exact += 1
                if a is not None:
                    ck = lambda q: np.lexsort((np.rint(q[:, 3] / DV), np.rint(np.linalg.norm(q[:, :3].astype(np.float64), axis=1) / DR)))
                    sa, sb = a[ck(a)][:, :4], b[ck(b)][:, :4]
                    d = np.abs(sa.astype(np.float64) - sb.astype(np.float64)).max(0)
                    dpos.append(float(d[:3].max())); dmax = max(dmax, float(d[3]))
        n = len(f1s)
        rows.append({**row, "file": fr["file"], "frames_compared": n, "unscorable_v4_frames": len(rec["unscorable"]),
                     "median_frame_f1": float(np.median(f1s)) if n else "", "mean_frame_f1": float(np.mean(f1s)) if n else "",
                     "exact_frame_fraction": exact / n if n else "", "presence_agreement": presence / n if n else "",
                     "xyz_maxdiff_median_m": float(np.median(dpos)) if dpos else "",
                     "xyz_maxdiff_p99_m": float(np.percentile(dpos, 99)) if dpos else "", "v_maxdiff": dmax,
                     "verdict": "SOURCE_CONFIRMED" if n and np.median(f1s) >= 0.9 else "NOT_CONFIRMED"})
    write_csv(out / "compare_v4.csv", rows)


# ---------------- assemble recordings_v5.npz ----------------
def assemble(out, npz):
    _, classes = load_v4(npz)
    v4 = np.load(npz, allow_pickle=False)
    v4key = {(str(v4["classes"][v4["label"][i]]), f"H{int(v4['group'][i]) + 1}", str(v4["rec_id"][i])): i for i in range(len(v4["label"]))}
    cmp_ = {int(r["v4_index"]): r["verdict"] for r in read_csv(out / "compare_v4.csv")}
    rows = read_csv(out / "rebuild_files.csv")
    by_sha = defaultdict(list)
    for r in rows: by_sha[r["sha256"]].append(r)
    num = lambda r: (int(re.sub(r"\D", "", key_of(r["file"])[2]) or 0), key_of(r["file"])[2])
    keep, dropped = [], []
    for g in by_sha.values():
        g = sorted(g, key=num); keep.append(g[0]); dropped += [dict(file=x["file"], duplicate_of=g[0]["file"]) for x in g[1:]]
    bad = [r["file"] for r in keep if key_of(r["file"]) is None or key_of(r["file"])[0] not in classes]
    if bad: sys.exit(f"files outside gesture/H#/name.bin or with unknown gesture: {bad[:10]}")
    keep.sort(key=lambda r: (classes.index(key_of(r["file"])[0]), key_of(r["file"])[1], num(r)))
    P, ptr, meta = [], [0], defaultdict(list)
    for r in keep:
        g, h, rid = key_of(r["file"])
        z = np.load(out / "cube" / f"{int(r['file_id']):04d}.npz", allow_pickle=False)
        P.append(z["points"]); ptr.append(ptr[-1] + len(z["points"]))
        vi = v4key.get((g, h, rid), -1)
        meta["label"].append(classes.index(g)); meta["group"].append(int(h[1:]) - 1); meta["rec_id"].append(rid)
        meta["sha256"].append(r["sha256"]); meta["file"].append(r["file"]); meta["cube_id"].append(int(r["file_id"]))
        meta["v4_index"].append(vi); meta["full_frames"].append(int(r["full_frames"]))
        meta["v4_source_confirmed"].append(-1 if vi < 0 else int(cmp_.get(vi) == "SOURCE_CONFIRMED"))
    A = np.concatenate(P)
    cal = json.load(open(out / "calibration.json"))
    np.savez_compressed(out / "recordings_v5.npz", points=A[:, :5], point_snr_db=A[:, 5], point_amp_db=A[:, 6],
                        point_range_bin=A[:, 7].astype(np.int16), rec_ptr=np.array(ptr, np.int64),
                        classes=np.array(classes), label=np.array(meta["label"], np.int64), group=np.array(meta["group"], np.int64),
                        rec_id=np.array(meta["rec_id"]), sha256=np.array(meta["sha256"]), source_file=np.array(meta["file"]),
                        cube_id=np.array(meta["cube_id"], np.int32), v4_index=np.array(meta["v4_index"], np.int32),
                        v4_source_confirmed=np.array(meta["v4_source_confirmed"], np.int8),
                        full_frames=np.array(meta["full_frames"], np.int32),
                        chain=np.array(json.dumps(dict(variant=cal["variant"], alpha=cal["alpha"], range_res_m=DR, vel_res_mps=DV,
                                                       axis="identical to the old MATLAB PCD (project axis; likely range-mirrored, unconfirmed)",
                                                       columns="points = x, y, z, v, frame(1-based)"))))
    write_csv(out / "dropped_duplicates.csv", dropped or [dict(file="", duplicate_of="")])
    print(f"recordings_v5: {len(keep)} recordings, {len(A)} points, dropped {len(dropped)} duplicates", flush=True)


# ---------------- summary ----------------
def summary(out):
    L = ["# Rebuild v5 data: results (auto-generated)", ""]
    if (out / "calibration.json").exists():
        c = json.load(open(out / "calibration.json"))
        L += [f"## Calibration ({c['gesture']}/{c['group']}, {c['recordings']} recordings, {c['frames']} point-cloud frames)", "",
              f"Selected **{c['variant']}, alpha = {c['alpha']}** (plateau {c['plateau']}); exact cell-set frames {100*c['exact_fraction']:.2f}%. "
              f"Best of each variant: {c['other_variant_best']}", ""]
    if (out / "rebuild_files.csv").exists():
        rf = read_csv(out / "rebuild_files.csv"); s = lambda k: sum(int(r[k]) for r in rf)
        L += [f"## Rebuild: {len(rf)} files, {s('full_frames')} frames: point frames {s('point_frames')}, no detection {s('no_detection_frames')}, "
              f"DOA-dropped {s('doa_dropped_frames')}, all-zero {s('zero_frames')}; {s('points')} points", ""]
    if (out / "compare_v4.csv").exists():
        cv = read_csv(out / "compare_v4.csv")
        f = lambda k: np.array([float(r[k]) for r in cv if r.get(k) not in ("", None)])
        vc = Counter(r["verdict"] for r in cv)
        L += ["## Comparison with v4 recordings.npz", "", f"Verdicts: {dict(vc)}", "",
              f"Median over recordings: frame F1 {np.median(f('median_frame_f1')):.4f}; exact-frame fraction {np.median(f('exact_frame_fraction')):.4f} "
              f"(10th pct {np.percentile(f('exact_frame_fraction'), 10):.4f}); presence agreement {np.median(f('presence_agreement')):.4f}.",
              f"On exactly matched frames: median per-recording xyz max-diff {np.median(f('xyz_maxdiff_median_m')):.2e} m, "
              f"worst 99th pct {f('xyz_maxdiff_p99_m').max():.2e} m; max |dv| {f('v_maxdiff').max():.2e} m/s.", ""]
        nc = [r for r in cv if r["verdict"] != "SOURCE_CONFIRMED"]
        if nc:
            L += ["| v4 recording | file | median F1 | exact frac | verdict |", "|---|---|---|---|---|"]
            L += [f"| {r['gesture']}/{r['group']}/{r['recording']} | {r['file']} | {r.get('median_frame_f1','')} | {r.get('exact_frame_fraction','')} | {r['verdict']} |" for r in nc]
        ok = np.median(f("median_frame_f1")) >= 0.9 and np.median(f("xyz_maxdiff_median_m")) < 1e-4
        L += ["", f"Pre-registered: chain reproduced (median frame F1 >= 0.9 and median xyz diff < 1e-4 m): **{'PASS' if ok else 'FAIL'}**", ""]
    if (out / "recordings_v5.npz").exists():
        z = dict(np.load(out / "recordings_v5.npz", allow_pickle=False))
        cls, lab, grp, vi = z["classes"], z["label"], z["group"], z["v4_index"]
        hs = sorted(set(grp.tolist()))
        L += [f"## recordings_v5.npz: {len(lab)} recordings ({int((vi >= 0).sum())} also in v4, {int((vi < 0).sum())} new), {len(z['points'])} points", "",
              "| gesture | " + " | ".join(f"H{h+1}" for h in hs) + " |", "|---" * (len(hs) + 1) + "|"]
        for c in range(len(cls)):
            L.append(f"| {cls[c]} | " + " | ".join(f"{int(((lab == c) & (grp == h)).sum())} (+{int(((lab == c) & (grp == h) & (vi < 0)).sum())} new)" for h in hs) + " |")
        L += ["", f"Non-finite point values: {int((~np.isfinite(z['points'])).sum())}", ""]
        d = read_csv(out / "dropped_duplicates.csv")
        L += [f"Dropped byte-identical duplicates: {len([x for x in d if x['file']])}: " + "; ".join(f"{x['file']} = {x['duplicate_of']}" for x in d if x["file"]), ""]
    (out / "RESULTS_REBUILD.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))

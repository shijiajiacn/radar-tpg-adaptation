"""v9 part F: convert the public Pantomime dataset (Palipana et al., IMWUT 2021; Zenodo 4459969, CC-BY-4.0; already
downloaded and MD5-checked on the server by tools/pantomime_inspect.py in v4) into the recordings format.

Layout (authors' description): {experiment}/{environment}/{distance}/{angle}/{speed}/{user}/{gesture}/{trial}.pkl
Domains (group, fixed before any run): 0 = primary_exp/office, 1 = primary_exp/open, 2 = supp_exp/industrial,
3 = supp_exp/restaurant (supp_exp/open, occluded and multi_people are not used). Classes = gesture folders (sorted
numerically); every domain must contain the same gesture set, otherwise the build stops.
Recording = all trials of one (domain, distance, angle, speed, user, gesture), concatenated in numeric trial order
(Pantomime trials are segmented repetitions; this forms a pseudo-stream of one repeated gesture, as in our own data).
Every trial is mapped onto exactly W = 50 frame slots: frame k of an n-frame trial -> slot floor(k W / n); trial t of
a recording occupies frames [t W, (t + 1) W). So an evaluation window (W frames, stride W) is exactly one trial.
Points: Pantomime columns (c0, c1, c2[, intensity]); c0 is the range-like axis (about 1 m in the 1-m folders, checked
below). Stored as [x = c1, y = c0, z = c2, v = 0 (Pantomime has no Doppler), frame]. Intensity is not used.
Pickles are never loaded with plain pickle: a restricted unpickler allows only numpy array reconstruction and builtin
containers (the globals found in v4's inspection). Files that fail are counted; > 1 % failures stop the build.
Output: data/pantomime_v9.npz, data/pantomime_v9_summary.json
"""
import argparse, collections, hashlib, json, os, pickle, sys
import numpy as np

W = 50
DOMAINS = [("primary_exp", "office"), ("primary_exp", "open"), ("supp_exp", "industrial"), ("supp_exp", "restaurant")]
ALLOWED = {("numpy.core.multiarray", "_reconstruct"), ("numpy._core.multiarray", "_reconstruct"), ("numpy", "ndarray"),
           ("numpy", "dtype"), ("numpy.core.multiarray", "scalar"), ("numpy._core.multiarray", "scalar"),
           ("builtins", "list"), ("builtins", "tuple"), ("numpy.core.numeric", "_frombuffer"), ("numpy._core.numeric", "_frombuffer"),
           ("__builtin__", "list"), ("__builtin__", "tuple")}


class Restricted(pickle.Unpickler):
    def find_class(self, module, name):
        if (module, name) in ALLOWED:
            return super().find_class(module, name)
        raise pickle.UnpicklingError(f"blocked global {module}.{name}")


def load_trial(path):
    with open(path, "rb") as fh:
        obj = Restricted(fh, encoding="latin1").load()
    if isinstance(obj, np.ndarray) and obj.dtype != object and obj.ndim == 3:
        frames = list(obj)
    elif isinstance(obj, (list, tuple)) or (isinstance(obj, np.ndarray) and obj.dtype == object):
        frames = list(obj)
    else:
        raise ValueError(f"unexpected object {type(obj)}")
    out = []
    for f in frames:
        a = np.asarray(f, np.float64)
        if a.size == 0:
            out.append(np.zeros((0, 3), np.float32)); continue
        a = a.reshape(-1, a.shape[-1])
        if a.shape[1] < 3:
            raise ValueError(f"frame with {a.shape[1]} columns")
        a = a[np.isfinite(a[:, :3]).all(1), :3]
        out.append(a.astype(np.float32))
    if not out:
        raise ValueError("no frames")
    return out


def num(s):
    try:
        return float(s)
    except ValueError:
        return float("inf")


def main():
    ap = argparse.ArgumentParser(allow_abbrev=False)
    ap.add_argument("--root", default="data/external/pantomime/extracted/dataset_5_11_2020")
    ap.add_argument("--out", default="data/pantomime_v9.npz")
    a = ap.parse_args()
    if not os.path.isdir(a.root):
        raise SystemExit(f"{a.root} not found (Pantomime was extracted there by tools/pantomime_inspect.py in v4)")
    recs = collections.defaultdict(list)
    skipped = collections.Counter()
    for g, (exp, env) in enumerate(DOMAINS):
        base = os.path.join(a.root, exp, env)
        for dp, dn, fs in os.walk(base):
            dn[:] = sorted(d for d in dn if not d.startswith("."))
            for fn in fs:
                if not fn.endswith(".pkl"):
                    skipped[os.path.splitext(fn)[1] or fn] += 1; continue
                parts = os.path.relpath(os.path.join(dp, fn), base).split(os.sep)
                if len(parts) != 6:
                    raise SystemExit(f"unexpected depth: {os.path.join(dp, fn)}")
                dist, ang, spd, user, gest, trial = parts
                recs[(g, dist, ang, spd, user, gest)].append((num(trial[:-4]), os.path.join(dp, fn)))
    gsets = [sorted({k[5] for k in recs if k[0] == g}, key=num) for g in range(4)]
    for g in range(4):
        if gsets[g] != gsets[0]:
            raise SystemExit(f"gesture sets differ: {DOMAINS[0]} {gsets[0]} vs {DOMAINS[g]} {gsets[g]}")
    classes = gsets[0]; cid = {c: i for i, c in enumerate(classes)}
    P, ptr, label, group, ntr, keys, files = [], [0], [], [], [], [], []
    fails, nfiles, flen = [], 0, []
    c0_by_dist = collections.defaultdict(list)
    for key in sorted(recs, key=lambda k: (k[0], num(k[1]), num(k[2]), k[3], num(k[4]), num(k[5]))):
        trials = sorted(recs[key])
        rows, t = [], 0
        for _, path in trials:
            nfiles += 1
            try:
                fr = load_trial(path)
            except Exception as e:                       # noqa: BLE001  (counted and reported)
                fails.append(f"{path}: {e}"); continue
            n = len(fr); flen.append(n)
            for k, f in enumerate(fr):
                if len(f):
                    slot = t * W + (k * W) // n
                    rows.append(np.column_stack([f[:, 1], f[:, 0], f[:, 2], np.zeros(len(f), np.float32), np.full(len(f), slot, np.float32)]))
                    c0_by_dist[(key[0], key[1])].append(float(np.median(f[:, 0])))
            t += 1
        if t == 0:
            continue
        arr = np.concatenate(rows).astype(np.float32) if rows else np.zeros((0, 5), np.float32)
        P.append(arr); ptr.append(ptr[-1] + len(arr)); label.append(cid[key[5]]); group.append(key[0]); ntr.append(t)
        keys.append("/".join([DOMAINS[key[0]][0], DOMAINS[key[0]][1]] + list(key[1:])))
    if len(fails) > 0.01 * nfiles:
        raise SystemExit(f"{len(fails)} of {nfiles} files failed:\n" + "\n".join(fails[:20]))
    pts = np.concatenate(P)
    out = dict(points=pts, rec_ptr=np.array(ptr, np.int64), label=np.array(label, np.int64), group=np.array(group, np.int64),
               n_trials=np.array(ntr, np.int64), classes=np.array(classes), rec_key=np.array(keys))
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    np.savez(a.out, **out)
    sha = hashlib.sha256(open(a.out, "rb").read()).hexdigest()
    lab, grp = out["label"], out["group"]
    summ = {"output": a.out, "sha256": sha, "W": W, "domains": ["/".join(d) for d in DOMAINS], "classes": classes,
            "n_files": nfiles, "n_failed": len(fails), "failed_examples": fails[:20], "skipped_non_pkl": dict(skipped),
            "n_recordings": len(label), "n_points": int(len(pts)),
            "points_per_trial_median": float(np.median([len(x) for x in P]) / max(1, np.median(ntr))),
            "frames_per_trial": {"min": int(min(flen)), "median": float(np.median(flen)), "max": int(max(flen))},
            "trials_per_recording": {"min": int(min(ntr)), "median": float(np.median(ntr)), "max": int(max(ntr))},
            "recordings_per_domain_class": {DOMAINS[g][1] + "_" + DOMAINS[g][0][:4]: [int(((grp == g) & (lab == c)).sum()) for c in range(len(classes))] for g in range(4)},
            "trials_per_domain": {DOMAINS[g][1] + "_" + DOMAINS[g][0][:4]: int(np.array(ntr)[grp == g].sum()) for g in range(4)},
            "conditions_per_domain": {DOMAINS[g][1] + "_" + DOMAINS[g][0][:4]: {
                "distance": sorted({k[1] for k in recs if k[0] == g}, key=num), "angle": sorted({k[2] for k in recs if k[0] == g}, key=num),
                "speed": sorted({k[3] for k in recs if k[0] == g}), "users": sorted({k[4] for k in recs if k[0] == g}, key=num)} for g in range(4)},
            "median_c0_by_domain_distance_folder": {f"{DOMAINS[g][1]}_{DOMAINS[g][0][:4]}|{d}": float(np.median(v)) for (g, d), v in sorted(c0_by_dist.items(), key=lambda x: (x[0][0], num(x[0][1])))}}
    json.dump(summ, open(os.path.splitext(a.out)[0] + "_summary.json", "w"), indent=1)
    print(json.dumps({k: v for k, v in summ.items() if k not in ("failed_examples",)}, indent=1))


if __name__ == "__main__":
    main()

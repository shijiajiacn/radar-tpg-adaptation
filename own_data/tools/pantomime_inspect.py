"""Phase A of the external validation: download the public Pantomime dataset and REPORT its format. No training.

Source: Zenodo record 4459969 (Palipana, Salami, Leiva, Sigg; CC-BY-4.0), file dataset_5_11_2020.zip,
107.6 MB, MD5 766f9b3bb4838589ad5a6f918833d005.
Safety: the archive is extracted with a path check (no files outside the target folder). Pickle files are NEVER loaded
with plain pickle: they are first disassembled with pickletools (no code execution) to list referenced globals, then
loaded with a restricted unpickler that only allows numpy array reconstruction and builtin containers.
Output: results/pantomime/inspection.md and inspection.json
"""
import hashlib, io, json, os, pickle, pickletools, sys, urllib.request, zipfile
from collections import Counter, defaultdict
import numpy as np

URLS = ["https://zenodo.org/records/4459969/files/dataset_5_11_2020.zip?download=1",
        "https://zenodo.org/record/4459969/files/dataset_5_11_2020.zip?download=1"]
MD5 = "766f9b3bb4838589ad5a6f918833d005"
DST = "data/external/pantomime"
ZIP = os.path.join(DST, "dataset_5_11_2020.zip")
OUT = "results/pantomime"
ALLOWED = {("numpy.core.multiarray", "_reconstruct"), ("numpy._core.multiarray", "_reconstruct"), ("numpy", "ndarray"),
           ("numpy", "dtype"), ("numpy.core.multiarray", "scalar"), ("numpy._core.multiarray", "scalar"),
           ("builtins", "list"), ("builtins", "dict"), ("builtins", "tuple"), ("builtins", "set"), ("collections", "OrderedDict"),
           ("numpy.core.numeric", "_frombuffer"), ("numpy._core.numeric", "_frombuffer")}


class Restricted(pickle.Unpickler):
    def find_class(self, module, name):
        if (module, name) in ALLOWED:
            return super().find_class(module, name)
        raise pickle.UnpicklingError(f"blocked global {module}.{name}")


def md5(path):
    h = hashlib.md5()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def download():
    os.makedirs(DST, exist_ok=True)
    if os.path.exists(ZIP) and md5(ZIP) == MD5:
        return "already present"
    last = None
    for u in URLS:
        try:
            req = urllib.request.Request(u, headers={"User-Agent": "research-download"})
            with urllib.request.urlopen(req, timeout=120) as r, open(ZIP, "wb") as f:
                while True:
                    b = r.read(1 << 20)
                    if not b:
                        break
                    f.write(b)
            if md5(ZIP) == MD5:
                return f"downloaded from {u}"
            last = f"MD5 mismatch from {u}: {md5(ZIP)}"
        except Exception as e:
            last = f"{u}: {e}"
    raise SystemExit(f"download failed: {last}. Download the file manually from Zenodo record 4459969 into {ZIP} and re-run.")


def extract():
    root = os.path.realpath(os.path.join(DST, "extracted"))
    if os.path.isdir(root) and os.listdir(root):
        return root
    with zipfile.ZipFile(ZIP) as z:
        for m in z.infolist():
            target = os.path.realpath(os.path.join(root, m.filename))
            if not target.startswith(root + os.sep) and target != root:
                raise SystemExit(f"unsafe path in archive: {m.filename}")
        z.extractall(root)
    return root


def pickle_globals(path, limit=2_000_000):
    data = open(path, "rb").read(limit)
    out = io.StringIO()
    try:
        pickletools.dis(data, out=out)
    except Exception:
        pass
    g = Counter()
    lines = out.getvalue().splitlines()
    for k, line in enumerate(lines):
        if " GLOBAL " in line:
            g[line.split("GLOBAL", 1)[1].strip().strip("'")] += 1
        if "STACK_GLOBAL" in line and k >= 2:
            g[" ".join(l.split()[-1].strip("'") for l in lines[k - 2:k])] += 1
    return dict(g)


def describe(obj, depth=0, max_items=3):
    pad = "  " * depth
    if isinstance(obj, np.ndarray):
        s = f"{pad}ndarray shape={obj.shape} dtype={obj.dtype}"
        if obj.dtype.kind in "fi" and obj.ndim == 2 and 2 <= obj.shape[1] <= 8 and obj.size:
            for c in range(obj.shape[1]):
                col = obj[:, c].astype(float)
                s += (f"\n{pad}  col{c}: min {col.min():.4g} max {col.max():.4g} mean {col.mean():.4g} "
                      f"unique {len(np.unique(col))} frac|x|<0.05 {np.mean(np.abs(col) < 0.05):.3f} frac<0 {np.mean(col < 0):.3f}")
        return s
    if isinstance(obj, (list, tuple)):
        s = f"{pad}{type(obj).__name__} len={len(obj)}"
        for x in list(obj)[:max_items]:
            s += "\n" + describe(x, depth + 1, max_items)
        return s
    if isinstance(obj, dict):
        s = f"{pad}dict keys={list(obj.keys())[:10]}"
        for k in list(obj.keys())[:max_items]:
            s += f"\n{pad}  [{k!r}]\n" + describe(obj[k], depth + 2, max_items)
        return s
    return f"{pad}{type(obj).__name__}: {str(obj)[:80]}"


def main():
    os.chdir(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    os.makedirs(OUT, exist_ok=True)
    rep = {"download": download()}
    root = extract()
    files = [os.path.join(dp, f) for dp, _, fs in os.walk(root) for f in fs]
    rep["n_files"] = len(files)
    rep["extensions"] = dict(Counter(os.path.splitext(f)[1].lower() for f in files))
    tree = defaultdict(int)
    for f in files:
        parts = os.path.relpath(f, root).split(os.sep)
        for d in range(1, min(len(parts), 4)):
            tree["/".join(parts[:d])] += 1
    rep["tree_top"] = dict(sorted(tree.items())[:200])
    samples = {}
    by_ext = defaultdict(list)
    for f in sorted(files):
        by_ext[os.path.splitext(f)[1].lower()].append(f)
    for ext, fs in by_ext.items():
        for f in fs[:3]:
            key = os.path.relpath(f, root); info = {"size": os.path.getsize(f)}
            try:
                if ext in (".pkl", ".pickle", ".p", ".pk"):
                    info["globals"] = pickle_globals(f)
                    try:
                        info["structure"] = describe(Restricted(open(f, "rb")).load())
                    except Exception as e:
                        info["restricted_load_error"] = str(e)
                elif ext == ".npy":
                    info["structure"] = describe(np.load(f, allow_pickle=False))
                elif ext == ".npz":
                    z = np.load(f, allow_pickle=False); info["structure"] = describe({k: z[k] for k in z.files})
                elif ext in (".csv", ".txt", ".json", ".md", ".cfg", ".yaml", ".yml"):
                    info["head"] = open(f, encoding="utf-8", errors="replace").read(1500)
                elif ext == ".mat":
                    import scipy.io
                    m = scipy.io.loadmat(f); info["structure"] = describe({k: v for k, v in m.items() if not k.startswith("__")})
                elif ext in (".h5", ".hdf5"):
                    try:
                        import h5py
                        with h5py.File(f, "r") as h:
                            info["structure"] = "\n".join(f"{k}: {getattr(h[k], 'shape', '')} {getattr(h[k], 'dtype', '')}" for k in h.keys())
                    except ImportError:
                        info["note"] = "h5py not installed"
            except Exception as e:
                info["error"] = str(e)
            samples[key] = info
    rep["samples"] = samples
    json.dump(rep, open(os.path.join(OUT, "inspection.json"), "w"), indent=1, default=str)
    md = ["# Pantomime inspection (auto-generated, no training)", "", f"- download: {rep['download']}", f"- files: {rep['n_files']}",
          f"- extensions: {rep['extensions']}", "", "## Directory tree (first levels, file counts)", "```"]
    md += [f"{k}: {v}" for k, v in rep["tree_top"].items()] + ["```", "", "## Sample files"]
    for k, v in samples.items():
        md += [f"### {k}", "```", json.dumps({kk: vv for kk, vv in v.items() if kk != 'structure'}, indent=1, default=str)[:3000], "```"]
        if "structure" in v:
            md += ["```", v["structure"][:4000], "```"]
    open(os.path.join(OUT, "inspection.md"), "w", encoding="utf-8").write("\n".join(md) + "\n")
    print("\n".join(md)[:20000])


if __name__ == "__main__":
    main()

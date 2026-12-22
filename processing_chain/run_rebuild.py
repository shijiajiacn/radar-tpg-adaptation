"""Rebuild package (CPU only, read-only on raw).
python run_rebuild.py --stage {selftest,calibrate,rebuild,compare,assemble,summary,pack,all} --out DIR [...]"""
import argparse, datetime, os, subprocess, sys, time, zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))


def main():
    ap = argparse.ArgumentParser(allow_abbrev=False)
    ap.add_argument("--stage", required=True, choices=["selftest", "calibrate", "rebuild", "compare", "assemble", "summary", "pack", "all"])
    ap.add_argument("--raw-root", default="/mnt/e/xqb/Datapreprocessing/dataset/data")
    ap.add_argument("--npz", default=None, help="v4 recordings.npz (reference only, never modified)")
    ap.add_argument("--out", default=None, help="output directory on the Linux disk (needs ~5-8 GB)")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--calib-gesture", default="右转弯")
    ap.add_argument("--calib-group", default="H1")
    ap.add_argument("--limit", type=int, default=None, help="smoke only")
    a = ap.parse_args()
    if a.stage == "selftest":
        sys.exit(subprocess.call([sys.executable, "-I", str(HERE / "tools" / "selftest.py")]))
    if not a.out: sys.exit("--out is required")
    out = Path(a.out).resolve(); raw = Path(a.raw_root).resolve()
    if out.is_relative_to(raw): sys.exit("--out must not be inside the raw directory")
    out.mkdir(parents=True, exist_ok=True); (out / "execution").mkdir(exist_ok=True)
    from src import stages
    todo = ["calibrate", "rebuild", "compare", "assemble", "summary", "pack"] if a.stage == "all" else [a.stage]
    for st in todo:
        if st in ("calibrate", "compare", "assemble") and not a.npz: sys.exit(f"--npz is required for {st}")
        t0 = time.time(); stamp = datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        print(f"== {st} start {stamp}", flush=True)
        if st == "calibrate": stages.calibrate(raw, out, a.npz, a.calib_gesture, a.calib_group, a.workers)
        elif st == "rebuild": stages.rebuild(raw, out, a.workers, a.limit)
        elif st == "compare": stages.compare(out, a.npz)
        elif st == "assemble": stages.assemble(out, a.npz)
        elif st == "summary": stages.summary(out)
        elif st == "pack":
            z1, z2 = HERE / "rebuild_results.zip", HERE / "recordings_v5.zip"
            with zipfile.ZipFile(z1, "w", zipfile.ZIP_DEFLATED) as zf:
                for p in sorted(out.rglob("*")):
                    rel = p.relative_to(out)
                    if p.is_file() and rel.parts[0] != "cube" and p.name != "recordings_v5.npz":
                        zf.write(p, "results_rebuild/" + str(rel).replace(os.sep, "/"))
                if (HERE / "CHANGES_rebuild.md").exists(): zf.write(HERE / "CHANGES_rebuild.md", "CHANGES_rebuild.md")
            with zipfile.ZipFile(z2, "w", zipfile.ZIP_STORED) as zf:
                zf.write(out / "recordings_v5.npz", "recordings_v5.npz")
            print(f"packed {z1} ({z1.stat().st_size/1e6:.1f} MB), {z2} ({z2.stat().st_size/1e6:.1f} MB)")
        with open(out / "execution" / "stages.log", "a", encoding="utf-8") as fh:
            fh.write(f"{st}\tstart {stamp}\telapsed {time.time()-t0:.1f}s\targs {vars(a)}\n")


if __name__ == "__main__":
    main()

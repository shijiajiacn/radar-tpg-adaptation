"""Wrapper: python -m src.v7run --engine {tcshot,tta} [--stitch none|rec|seg8] [--mount EL,AZ] <engine args...>
Applies the v7 patches, then runs the unchanged engine (src/tcshot.py or src/tta.py) with the remaining arguments.
The stitching seed is the source model's seed (run.json). Records the v7 settings in <out>/v7.json."""
import argparse, json, os, sys

from . import v7patch


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--engine", required=True, choices=["tcshot", "tta"])
    ap.add_argument("--stitch", default="none", choices=["none", "rec", "seg8"])
    ap.add_argument("--mount", default="")
    a, rest = ap.parse_known_args()
    src = rest[rest.index("--src") + 1]; out = rest[rest.index("--out") + 1]
    seed = json.load(open(os.path.join(src, "run.json")))["seed"]
    if a.stitch != "none":
        assert a.engine == "tcshot", "stitching only changes TC-SHOT's pseudo-labelling"
        v7patch.set_stitch(a.stitch, seed)
    if a.mount:
        el, az = map(float, a.mount.split(","))
        v7patch.set_mount(el, az)
    os.makedirs(out, exist_ok=True)
    json.dump({"engine": a.engine, "stitch": a.stitch, "stitch_seed": seed, "mount": a.mount, "argv": rest},
              open(os.path.join(out, "v7.json"), "w"), indent=1)
    if a.engine == "tcshot":
        from .tcshot import main as m
    else:
        from .tta import main as m
    m(rest)


if __name__ == "__main__":
    main()

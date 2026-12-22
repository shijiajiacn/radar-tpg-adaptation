"""v14 patch (import AFTER src.v8 and BEFORE the engine main): evaluate / adapt a v8 source model on recordings that were
never used in any development step (the 147 recordings added in TCG-Radar-v1.0: GR 48 in H2-H4, ZHJ 99 in H4).

Option, removed from sys.argv by take_args() so the unchanged engines never see it:
  --target SET   SET in gr_h2, gr_h3, gr_h4, zhj_h4. The engine reads data/recordings_v14_{SET}.npz (built by
                 run_v14.py --stage prep) instead of recordings_v5.npz. That file holds only the target recordings; their
                 `group` is the scene code (H2 = 1, H3 = 2, H4 = 3), which must equal the source run's outer scene, so the
                 target scene and the target recordings are both unseen by the source model. train / val are empty
                 (source-free adaptation needs neither); test = every recording of the file.
Without --target nothing is changed.
"""
import hashlib, json, os, sys

import numpy as np

from . import data as D

SETS = {"gr_h2": 1, "gr_h3": 2, "gr_h4": 3, "zhj_h4": 3}
OPT = {"target": None, "data": None}


def set_path(t):
    return f"data/recordings_v14_{t}.npz"


def take_args():
    if "--target" not in sys.argv:
        return
    i = sys.argv.index("--target"); t = sys.argv[i + 1]; del sys.argv[i:i + 2]
    if t not in SETS:
        raise SystemExit(f"v14: unknown --target {t}; choose from {sorted(SETS)}")
    src = sys.argv[sys.argv.index("--src") + 1]
    ra = json.load(open(os.path.join(src, "run.json")))
    if ra["protocol"] != "outer" or int(ra["outer"]) != SETS[t]:
        raise SystemExit(f"v14: target {t} is scene {SETS[t]}, but the source run's outer scene is {ra['outer']} ({ra['protocol']})")
    if os.path.exists(os.path.join(src, "v13.json")) and json.load(open(os.path.join(src, "v13.json"))).get("win", 100) != 100:
        raise SystemExit("v14: only 4-s (100-frame) source models are allowed")
    OPT["target"] = t
    apply()


def apply():
    path = set_path(OPT["target"])
    if not os.path.exists(path):
        raise SystemExit(f"v14: {path} missing (run_v14.py --stage prep)")
    OPT["data"] = path
    _init = D.Recordings.__init__

    def rec_init(self, p):
        if os.path.basename(p) != "recordings_v5.npz":
            raise SystemExit(f"v14: source run data is {p}, expected recordings_v5.npz")
        _init(self, path)
        print(f"[v14] target recordings: {path} ({len(self.label)} recordings)", flush=True)

    D.Recordings.__init__ = rec_init
    from . import train as T                                  # engines call T.splits(...) at run time

    def splits(rec, a):
        assert a.protocol == "outer"
        te = np.arange(len(rec.label), dtype=np.int64)
        assert np.all(rec.group[te] == a.outer), "v14: target recordings are not in the source run's outer scene"
        e = np.array([], np.int64)
        return e, e.copy(), te

    T.splits = splits


def write_marker():
    if OPT["target"] is None:
        return
    out = sys.argv[sys.argv.index("--out") + 1]
    json.dump({"target": OPT["target"], "data": OPT["data"],
               "data_sha256": hashlib.sha256(open(OPT["data"], "rb").read()).hexdigest()},
              open(os.path.join(out, "v14.json"), "w"), indent=1)

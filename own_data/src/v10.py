"""v10 patch: run the unchanged v8 / v9 adaptation engines on multi-gesture streams (src/streams_v10.py).

Entry points src/*_v10.py call take_streams_arg() BEFORE importing the engine. It removes `--streams <file>` from
sys.argv and patches data.Recordings so that the engine, which opens run.json's data file (recordings_v5.npz of the
source run), reads the streams file instead. The streams file has one 'recording' per stream and group = scene, so
the engine's own split (T.splits with the source run's arguments) returns the streams of the test scene as target,
its windows are eval_windows over each stream, the temporal neighbours of TC-SHOT and the inductive halves
(alternating streams) follow the streams, and nothing else changes. rec.label of a stream is a placeholder (label of
its first segment): the accuracies the engines print / store in result.json are therefore NOT meaningful; all v10
metrics are recomputed by src/aggregate_v10.py from the saved predictions (prob, rec, start) and the segment table.
The source model (best.pt) and the adaptation hyperparameters are the ones selected in v8 / v9.
"""
import hashlib, json, os, sys

from . import data as D

STREAMS = {}


def take_streams_arg():
    if "--streams" not in sys.argv:
        raise SystemExit("v10 entry points need --streams <streams_v10_*.npz>")
    i = sys.argv.index("--streams")
    path = sys.argv[i + 1]
    del sys.argv[i:i + 2]
    if not os.path.exists(path):
        raise SystemExit(f"missing {path}")
    STREAMS["path"] = path
    _orig_init = D.Recordings.__init__

    def _init(self, p):
        if os.path.basename(p) != "recordings_v5.npz":
            raise SystemExit(f"v10: source run data is {p}, expected recordings_v5.npz")
        _orig_init(self, path)
        self.v10_streams = path
        print(f"[v10] target = streams of {path} (instead of {p}): {len(self.label)} streams", flush=True)

    D.Recordings.__init__ = _init
    return path


def write_marker():
    out = sys.argv[sys.argv.index("--out") + 1]
    p = STREAMS["path"]
    json.dump({"streams": p, "streams_sha256": hashlib.sha256(open(p, "rb").read()).hexdigest()},
              open(os.path.join(out, "v10.json"), "w"), indent=1)

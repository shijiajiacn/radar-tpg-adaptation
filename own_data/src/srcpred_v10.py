"""Source-model predictions on the v10 streams of the test scene (no adaptation). Output in the adaptation layout:
test_predictions.npz (prob, y = placeholder, rec, start) + result.json. Usage:
    python -m src.srcpred_v10 --src runs_v8/a_main_src/<run> --out <dir> --streams data/streams_v10_short.npz"""
from . import v8  # noqa: F401
from . import v9  # noqa: F401
from . import v10

v10.take_streams_arg()
import argparse, json, os, time  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from .data import Recordings, WindowDataset, eval_windows, NUM_CLASSES  # noqa: E402
from .models import build_model  # noqa: E402
from .common import set_seed, loader, predict  # noqa: E402
from . import train as T  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--batch", type=int, default=64); ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    if os.path.exists(os.path.join(a.out, "result.json")):
        print("[skip]", a.out); return
    ra = json.load(open(os.path.join(a.src, "run.json")))
    assert ra["protocol"] == "outer"
    set_seed(ra["seed"])
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu"); amp = dev.type == "cuda"
    rec = Recordings(ra["data"])
    _, _, te = T.splits(rec, argparse.Namespace(**ra))
    assert len(te) and np.all(rec.group[te] == ra["outer"])
    model, mode = build_model(ra["backbone"], NUM_CLASSES)
    model.load_state_dict(torch.load(os.path.join(a.src, "best.pt"), map_location="cpu")["state_dict"]); model.to(dev)
    t0 = time.time()
    items = eval_windows(rec, te)
    ds = WindowDataset(rec, mode, items=items, ref=ra["ref"], v0=ra["v0"], horizon=ra["horizon"])
    p, y, _ = predict(model, loader(ds, a.batch, False, a.workers, dev), dev, amp)
    np.savez_compressed(os.path.join(a.out, "test_predictions.npz"), prob=p, y=y,
                        rec=np.array([r for r, _ in items]), start=np.array([s for _, s in items]))
    json.dump({"src": a.src, "method": "source", "backbone": ra["backbone"], "ref": ra["ref"], "outer": ra["outer"],
               "seed": ra["seed"], "n_windows": len(items), "n_streams": int(len(te)), "time_s": time.time() - t0},
              open(os.path.join(a.out, "result.json"), "w"), indent=1)
    print(f"[done] source predictions on {len(te)} streams, {len(items)} windows", flush=True)


if __name__ == "__main__":
    main()
    v10.write_marker()

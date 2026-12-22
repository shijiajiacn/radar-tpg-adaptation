"""v9 part G: calibration with a short gesture ROUTINE (follow-up of v8 part C, where a 1-2 min prefix of a random
stream contained only 2-3 of the 8 gestures and adaptation did not help).

Scenario: when the radar is installed at a new site, an officer performs every gesture once for T / 8 minutes
(a fixed routine). The adaptation sees only the unlabelled radar windows of the routine; which gesture each segment
shows is never given to the model. Simulation on the held-out scene of a final source model (protocol outer):
  rng = RandomState(2000 + seed); for every class c the routine uses the recordings of class c in this scene in the
  order rng.permutation (the first 2 are reserved for the routine); the routine segment of class c = the first
  60 T / 8 s of these recordings (windows of W frames, stride 25, lying completely inside the segment); classes are
  performed in the order rng.permutation(8). Evaluation set E = every recording of the scene except the 2 reserved
  per class (identical for every T). For every T in --minutes: adapt the source model once (SHOT or TC-SHOT,
  --rounds rounds, same engines as v5 / v6) on the routine windows, evaluate on E. The source model on E is saved too.
"""
import argparse, json, os, time
import numpy as np
import torch

from . import v8  # noqa: F401
from . import v9  # noqa: F401
from .data import Recordings, WindowDataset, eval_windows, NUM_CLASSES, W_DEFAULT
from .models import build_model
from .common import set_seed, loader, predict, metrics
from . import train as T
from . import tta as TTA
from . import tcshot as TC

FRAME_S, RESERVED = 0.04, 2


def routine(rec, te, seed, minutes, W=W_DEFAULT):
    """-> ({T: routine items}, reserved recordings, class order). Labels are used only to SIMULATE the routine."""
    rng = np.random.RandomState(2000 + seed)
    per_class = {}
    for c in range(NUM_CLASSES):
        rc = rng.permutation(np.sort(te[rec.label[te] == c]))
        if len(rc) <= RESERVED:
            raise SystemExit(f"class {c}: only {len(rc)} recordings in the scene")
        per_class[c] = rc[:RESERVED].tolist()
    order = rng.permutation(NUM_CLASSES).tolist()
    out = {}
    for t in minutes:
        need = int(round(60.0 * t / NUM_CLASSES / FRAME_S))
        items = []
        for c in order:
            rem, got = need, []
            for r in per_class[c]:
                if rem <= 0:
                    break
                a, b = rec.frame_range(r)
                got += [(r, s) for r, s in eval_windows(rec, [r]) if s + W - 1 <= a + rem - 1]
                rem -= b - a + 1
            if rem > 0:
                raise SystemExit(f"class {c}: reserved recordings shorter than {need} frames")
            items += got
        out[t] = items
    reserved = sorted(r for v in per_class.values() for r in v)
    return out, reserved, order


def main(argv=None):
    ap = argparse.ArgumentParser(allow_abbrev=False)
    ap.add_argument("--src", required=True)
    ap.add_argument("--method", required=True, choices=["shot", "tcshot"])
    ap.add_argument("--lr", type=float, required=True)
    ap.add_argument("--h", type=int, default=2)
    ap.add_argument("--filter", type=int, default=1)
    ap.add_argument("--rounds", type=int, required=True)
    ap.add_argument("--minutes", default="1,2,5")
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    os.makedirs(a.out, exist_ok=True)
    if os.path.exists(os.path.join(a.out, "result.json")):
        print("[skip]", a.out); return
    ra = json.load(open(os.path.join(a.src, "run.json")))
    assert ra["protocol"] == "outer"
    set_seed(ra["seed"])
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu"); amp = dev.type == "cuda"
    rec = Recordings(ra["data"])
    te = np.where(rec.group == ra["outer"])[0]            # the whole held-out scene (also in smoke tests with --limit)
    if not ra.get("limit"):
        assert np.array_equal(te, T.splits(rec, argparse.Namespace(**ra))[2])
    minutes = [float(x) for x in a.minutes.split(",")]
    R, reserved, order = routine(rec, te, ra["seed"], minutes)
    E = np.array(sorted(set(te.tolist()) - set(reserved)))
    model0, mode = build_model(ra["backbone"], NUM_CLASSES)
    model0.load_state_dict(torch.load(os.path.join(a.src, "best.pt"), map_location="cpu")["state_dict"]); model0.to(dev)
    eval_items = eval_windows(rec, E)
    y = np.array([rec.label[r] for r, _ in eval_items]); recs = np.array([r for r, _ in eval_items]); starts = np.array([s for _, s in eval_items])
    kw = dict(ref=ra["ref"], v0=ra["v0"], horizon=ra["horizon"])
    p0, _, _ = predict(model0, loader(WindowDataset(rec, mode, items=eval_items, **kw), a.batch, False, a.workers, dev), dev, amp)
    np.savez_compressed(os.path.join(a.out, "source.npz"), prob=p0, y=y, rec=recs, start=starts)
    logs = []; log = lambda m: (print(m, flush=True), logs.append(m))
    ns = argparse.Namespace(method=a.method, lr=a.lr, h=a.h, filter=a.filter, rounds=a.rounds, batch=a.batch, workers=a.workers)
    res = {"src": a.src, "method": a.method, "backbone": ra["backbone"], "ref": ra["ref"], "outer": ra["outer"], "seed": ra["seed"],
           "lr": a.lr, "h": a.h, "filter": a.filter, "rounds": a.rounds, "reserved_recordings": [int(r) for r in reserved],
           "class_order_of_routine": order, "n_eval_recordings": len(E), "n_eval_windows": len(eval_items),
           "source_eval": metrics(y, p0.argmax(1)), "budgets": {}}
    t0 = time.time()
    for t in minutes:
        items = R[t]
        st = (TC.run_rounds(model0, rec, mode, ra, items, eval_items, ns, dev, amp, log) if a.method == "tcshot"
              else TTA.run_rounds("shot", model0, rec, mode, ra, items, eval_items, ns, dev, amp, log))
        pe = st[-1]["eval_probs"]
        np.savez_compressed(os.path.join(a.out, f"T{t:g}.npz"), prob=pe, y=y, rec=recs, start=starts)
        res["budgets"][f"{t:g}"] = {"routine_windows": len(items), "routine_recordings": sorted({int(r) for r, _ in items}),
                                    "eval": metrics(y, pe.argmax(1)), "eval_acc_per_round": [s["eval_acc"] for s in st]}
        log(f"[routine {a.method} {ra['backbone']} o{ra['outer']} s{ra['seed']}] T={t:g} min: {len(items)} windows -> "
            f"{res['budgets'][f'{t:g}']['eval']['accuracy']:.4f} (source {res['source_eval']['accuracy']:.4f})")
    res["time_s"] = time.time() - t0; res["log"] = logs
    json.dump(res, open(os.path.join(a.out, "result.json"), "w", encoding="utf-8"), indent=1)


if __name__ == "__main__":
    main()

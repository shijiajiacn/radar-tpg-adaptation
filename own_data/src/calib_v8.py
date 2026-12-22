"""v8 part C: calibration budget. How much unlabelled data from a new scene is needed before adapting once?

For a final source model (protocol outer, test scene = outer): the recordings of the test scene are put in a random
stream order (RandomState(1000 + seed)). Prefix P_T = the shortest prefix whose duration (frame span x 40 ms) reaches
T minutes, T in --minutes. Evaluation set E = all recordings AFTER the longest prefix (identical for every T, so the
accuracies are comparable across T). For every T the source model is adapted once on the windows of P_T (SHOT or
TC-SHOT, --rounds rounds, same engines as v5 / v6) and evaluated on E. The source model on E is saved as well.
Target labels are read only to report accuracy and how many classes a prefix happened to contain.
"""
import argparse, json, os, time
import numpy as np
import torch

from . import v8  # noqa: F401
from .data import Recordings, WindowDataset, eval_windows, NUM_CLASSES
from .models import build_model
from .common import set_seed, loader, predict, metrics
from . import train as T
from . import tta as TTA
from . import tcshot as TC

FRAME_S = 0.04


def prefixes(rec, order, minutes):
    dur = np.array([(rec.frame_range(r)[1] - rec.frame_range(r)[0] + 1) * FRAME_S for r in order])
    cum = np.cumsum(dur)
    out = {}
    for t in minutes:
        k = int(np.searchsorted(cum, 60.0 * t) + 1)
        if k >= len(order):
            raise SystemExit(f"scene too short for a {t}-min prefix")
        out[t] = k
    return out, cum


def main(argv=None):
    ap = argparse.ArgumentParser(allow_abbrev=False)
    ap.add_argument("--src", required=True)
    ap.add_argument("--method", required=True, choices=["shot", "tcshot"])
    ap.add_argument("--lr", type=float, required=True)
    ap.add_argument("--h", type=int, default=2)
    ap.add_argument("--filter", type=int, default=1)
    ap.add_argument("--rounds", type=int, required=True)
    ap.add_argument("--minutes", default="1,2,5,10")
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
    _, _, te = T.splits(rec, argparse.Namespace(**ra))
    assert len(te) and np.all(rec.group[te] == ra["outer"])
    order = np.random.RandomState(1000 + ra["seed"]).permutation(np.sort(te))
    minutes = [float(x) for x in a.minutes.split(",")]
    pre, cum = prefixes(rec, order, minutes)
    E = order[max(pre.values()):]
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
           "lr": a.lr, "h": a.h, "filter": a.filter, "rounds": a.rounds, "n_eval_recordings": len(E), "n_eval_windows": len(eval_items),
           "source_eval": metrics(y, p0.argmax(1)), "budgets": {}}
    t0 = time.time()
    for t in minutes:
        P = order[:pre[t]]
        items = eval_windows(rec, P)
        st = (TC.run_rounds(model0, rec, mode, ra, items, eval_items, ns, dev, amp, log) if a.method == "tcshot"
              else TTA.run_rounds("shot", model0, rec, mode, ra, items, eval_items, ns, dev, amp, log))
        pe = st[-1]["eval_probs"]
        np.savez_compressed(os.path.join(a.out, f"T{t:g}.npz"), prob=pe, y=y, rec=recs, start=starts)
        res["budgets"][f"{t:g}"] = {"prefix_recordings": int(pre[t]), "prefix_seconds": float(cum[pre[t] - 1]),
                                    "prefix_windows": len(items),
                                    "prefix_classes_for_reporting_only": int(len(set(rec.label[P].tolist()))),
                                    "eval": metrics(y, pe.argmax(1)), "eval_acc_per_round": [s["eval_acc"] for s in st]}
        log(f"[calib {a.method} {ra['backbone']} o{ra['outer']} s{ra['seed']}] T={t:g} min: {pre[t]} recs, {len(items)} windows -> "
            f"{res['budgets'][f'{t:g}']['eval']['accuracy']:.4f} (source {res['source_eval']['accuracy']:.4f})")
    res["time_s"] = time.time() - t0; res["log"] = logs
    json.dump(res, open(os.path.join(a.out, "result.json"), "w", encoding="utf-8"), indent=1)


if __name__ == "__main__":
    main()

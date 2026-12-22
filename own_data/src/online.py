"""E2: online (prequential) test-time adaptation on one continuous stream (v7).

The outer test session is played as ONE stitched stream ('rec' stitching: whole recordings in random order, seed =
source model seed; src/stitch.py). The stream arrives in chunks of C = 60 windows (1 min at 1 window/s). For every
chunk: (1) the CURRENT model predicts the chunk (these predictions are the result: every window is predicted before
any adaptation step has seen it); (2) then, unless --method source, the model is adapted for ONE epoch on the buffer
of the last B = 600 windows received so far (10 min), with pseudo-labels recomputed on that buffer:
  shot   : SHOT clustering (tc_pseudo with h = 0, no filter = v5 SHOT exactly), all windows get the CE term
  tcshot : TC-SHOT pseudo-labels on the buffer stream (neighbours = adjacent windows of the stream, i.e. they cross
           gesture changes; only past windows exist), filter on
Loss / optimiser / frozen classifier exactly as src/tcshot.py (IM + 0.3 x CE on kept windows; AdamW wd 0.05). The
optimiser persists over the stream. lr (and h) come from the v5 / v6 nested selections for this (backbone, front end,
fold) - nothing is selected on the test stream. Output npz: prob in STREAM order, y, rec = 0 (one stream),
start = stream position, rec_orig / start_orig = original window identity, chunk index.
"""
import argparse, copy, json, os, time
import numpy as np
import torch
import torch.nn.functional as F

from . import v5  # noqa: F401
from .data import Recordings, WindowDataset, eval_windows, NUM_CLASSES
from .models import build_model
from .common import set_seed, loader, predict, metrics
from . import train as T
from .tta import last_linear, entropy
from .tcshot import features_probs
from .tcshot_core import tc_pseudo
from .stitch import stitch_order


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--method", required=True, choices=["source", "shot", "tcshot"])
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--h", type=int, default=2)
    ap.add_argument("--chunk", type=int, default=60)
    ap.add_argument("--buffer", type=int, default=600)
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
    model0, mode = build_model(ra["backbone"], NUM_CLASSES)
    model0.load_state_dict(torch.load(os.path.join(a.src, "best.pt"), map_location="cpu")["state_dict"]); model0.to(dev)
    items0 = eval_windows(rec, te)
    perm = stitch_order(items0, "rec", ra["seed"])
    stream = [items0[k] for k in perm]
    kw = dict(ref=ra["ref"], v0=ra["v0"], horizon=ra["horizon"])
    y = np.array([rec.label[r] for r, _ in stream])
    model = copy.deepcopy(model0)
    head = last_linear(model)
    for p in model.parameters():
        p.requires_grad_(True)
    for p in head.parameters():
        p.requires_grad_(False)
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=a.lr, weight_decay=0.05)
    t0 = time.time(); logs = []
    log = lambda m: (print(m, flush=True), logs.append(m))
    probs = np.zeros((len(stream), NUM_CLASSES), np.float32)
    chunk_id = np.zeros(len(stream), np.int64)
    curve, n_upd, kept = [], 0, []
    for c0 in range(0, len(stream), a.chunk):
        c1 = min(len(stream), c0 + a.chunk)
        pe, ye, _ = predict(model, loader(WindowDataset(rec, mode, items=stream[c0:c1], **kw), a.batch, False, a.workers, dev), dev, amp)
        probs[c0:c1] = pe; chunk_id[c0:c1] = c0 // a.chunk
        curve.append(float((pe.argmax(1) == ye).mean()))
        if a.method == "source" or c1 == len(stream):
            continue
        b0 = max(0, c1 - a.buffer)
        buf = stream[b0:c1]
        ds_b = WindowDataset(rec, mode, items=buf, **kw)
        model.eval()
        Fm, P = features_probs(model, ds_b, a, dev, amp)
        keys = [(0, j) for j in range(len(buf))]
        if a.method == "shot":
            lab, keep = tc_pseudo(Fm, P, keys, NUM_CLASSES, 0, False)
        else:
            lab, keep = tc_pseudo(Fm, P, keys, NUM_CLASSES, a.h, True)
        kept.append(float(keep.mean()))
        use_ce = int(keep.sum()) >= 8
        lab_t, keep_t = torch.as_tensor(lab), torch.as_tensor(keep)
        model.train()
        for x, _, i in loader(ds_b, a.batch, True, a.workers, dev):
            x = x.to(dev, non_blocking=True)
            with torch.autocast(device_type=dev.type, dtype=torch.bfloat16, enabled=amp):
                logits = model(x).float()
            p = logits.softmax(1); pm = p.mean(0)
            loss = entropy(logits).mean() + (pm * torch.log(pm + 1e-5)).sum()
            if use_ce:
                m = keep_t[i].to(dev).float()
                ce = F.cross_entropy(logits, lab_t[i].to(dev), reduction="none")
                loss = loss + 0.3 * (ce * m).sum() / m.sum().clamp(min=1.0)
            opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
        n_upd += 1
        model.eval()
    acc = float((probs.argmax(1) == y).mean())
    log(f"[online {a.method}|{ra['backbone']}|{ra['ref']}|o{ra['outer']}|s{ra['seed']}] acc {acc:.4f} updates {n_upd}")
    np.savez_compressed(os.path.join(a.out, "online_predictions.npz"), prob=probs, y=y, rec=np.zeros(len(y), np.int64),
                        start=np.arange(len(y)), rec_orig=np.array([r for r, _ in stream]), start_orig=np.array([s for _, s in stream]),
                        chunk=chunk_id)
    res = {"src": a.src, "method": a.method, "backbone": ra["backbone"], "ref": ra["ref"], "outer": ra["outer"], "seed": ra["seed"],
           "lr": a.lr, "h": a.h, "chunk": a.chunk, "buffer": a.buffer, "n_windows": len(y), "n_updates": n_upd,
           "window": metrics(y, probs.argmax(1)), "chunk_acc": curve, "mean_kept_fraction": float(np.mean(kept)) if kept else None,
           "time_s": time.time() - t0, "log": logs}
    json.dump(res, open(os.path.join(a.out, "result.json"), "w", encoding="utf-8"), indent=1)
    print(f"[done] online {a.method} acc {acc:.4f}", flush=True)


if __name__ == "__main__":
    main()

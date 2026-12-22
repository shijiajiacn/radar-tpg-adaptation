"""ACTS with the v5 option --no-replay (source-free variant: fine-tune on pseudo-labelled target windows only).
Identical to src/adapt.py otherwise (same defaults, same outputs).

ACTS: Anchor-Consistent Test-time Self-training (stage ③). No label of the target session is ever used for
training or for any decision; target labels are only read to REPORT accuracy.

Starting point: a source model trained by src/train.py (its run directory holds best.pt + run.json).
Target session: the validation session of an inner run (nested selection) or the outer test session of an outer run.

For round = 1..R:
  1. predict all target windows (4-s windows, stride 1 s, in stream order within each recording);
  2. select pseudo-labels:   confidence >= tau
                             AND temporal consistency: same predicted class as the previous and the next window of
                                 the same stream (missing neighbours are ignored)              [off with --no-temporal]
                             AND anchor stability (T-DASC only): the window's anchor comes from a converged target
                                 pool (>= POOL_MIN static points), not from a fallback        [off with --no-anchor-gate]
  3. class balance: per predicted class keep at most ceil(1.5 x mean selected count per class), highest confidence
     first                                                                                     [off with --no-balance]
  4. fine-tune the current model for E epochs on pseudo-labelled target windows + an equal number of labelled source
     windows (replay), AdamW lr 1e-4, label smoothing 0.1, same augmentation as source training;
  5. evaluate on the target windows (reported as acc after round r).
Inductive evaluation (--inductive 1, outer runs): target recordings are split by position into halves A/B; adapting on A
is evaluated on B and vice versa, so no evaluated window was seen (even unlabelled) during adaptation.
"""
import argparse, copy, json, math, os, time
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import ConcatDataset

from . import v5  # noqa: F401
from .data import Recordings, WindowDataset, eval_windows, NUM_CLASSES
from .models import build_model
from .common import set_seed, loader, predict, metrics, recording_metrics
from . import train as T


def select(probs, items, anchor_ok, tau, temporal, balance):
    pred, conf = probs.argmax(1), probs.max(1)
    sel = conf >= tau
    if temporal:
        ok = np.ones(len(items), bool)
        for k in range(len(items)):
            for d in (-1, 1):
                j = k + d
                if 0 <= j < len(items) and items[j][0] == items[k][0] and pred[j] != pred[k]:
                    ok[k] = False
        sel &= ok
    if anchor_ok is not None:
        sel &= anchor_ok
    if balance and sel.any():
        cnt = np.bincount(pred[sel], minlength=NUM_CLASSES)
        cap = math.ceil(1.5 * cnt[cnt > 0].mean())
        keep = np.zeros_like(sel)
        for c in range(NUM_CLASSES):
            idx = np.where(sel & (pred == c))[0]
            keep[idx[np.argsort(-conf[idx])][:cap]] = True
        sel = keep
    return sel, pred


def adapt(model, rec, mode, ra, src_tr, items, eval_items, args, dev, amp, log):
    """Self-train `model` on unlabelled `items`; after each round evaluate on `eval_items`. Returns per-round stats."""
    kw = dict(ref=ra["ref"], v0=ra["v0"], horizon=ra["horizon"])
    ds_t = WindowDataset(rec, mode, items=items, **kw)
    anchor_ok = None
    if ra["ref"] == "tdasc" and not args.no_anchor_gate:
        anchor_ok = np.array([ds_t.anchor_source(i) == "pool" for i in range(len(items))])
    true_t = np.array([rec.label[r] for r, _ in items])
    ds_e = WindowDataset(rec, mode, items=eval_items, **kw)
    crit = nn.CrossEntropyLoss(label_smoothing=0.1)
    out = []
    for rnd in range(1, args.rounds + 1):
        probs, _, _ = predict(model, loader(ds_t, args.batch, False, args.workers, dev), dev, amp)
        sel, pred = select(probs, items, anchor_ok, args.tau, not args.no_temporal, not args.no_balance)
        stat = {"round": rnd, "n_target": len(items), "n_pseudo": int(sel.sum()),
                "pseudo_label_precision_for_reporting_only": float((pred[sel] == true_t[sel]).mean()) if sel.any() else None}
        if sel.sum() >= 8:
            pseudo = WindowDataset(rec, mode, items=[items[k] for k in np.where(sel)[0]], labels=pred[sel], augment=True,
                                   aug=ra["aug"], seed=ra["seed"] + 101 * rnd, **kw)
            if args.no_replay:
                dl = loader(pseudo, args.batch, True, args.workers, dev)
            else:
                n_src = max(1, math.ceil(len(pseudo) / max(len(src_tr), 1)))
                source = WindowDataset(rec, mode, rec_idx=src_tr, random_windows=True, augment=True, n_per_rec=n_src,
                                       aug=ra["aug"], seed=ra["seed"] + 211 * rnd, **kw)
                dl = loader(ConcatDataset([pseudo, source]), args.batch, True, args.workers, dev)
            opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.05)
            for _ in range(args.epochs):
                model.train()
                for x, yb, _ in dl:
                    x, yb = x.to(dev, non_blocking=True), yb.to(dev, non_blocking=True)
                    with torch.autocast(device_type=dev.type, dtype=torch.bfloat16, enabled=amp):
                        loss = crit(model(x).float(), yb)
                    opt.zero_grad(set_to_none=True); loss.backward(); nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
        else:
            stat["skipped_finetune"] = True
        pe, ye, _ = predict(model, loader(ds_e, args.batch, False, args.workers, dev), dev, amp)
        stat["eval_probs"] = pe
        stat["eval_acc"] = float((pe.argmax(1) == ye).mean())
        log(f"  round {rnd}: pseudo {stat['n_pseudo']}/{len(items)} (precision {stat['pseudo_label_precision_for_reporting_only']}) -> eval acc {stat['eval_acc']:.4f}")
        out.append(stat)
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True, help="source run directory (best.pt + run.json)")
    ap.add_argument("--tau", type=float, default=0.8)
    ap.add_argument("--rounds", type=int, default=2)
    ap.add_argument("--epochs", type=int, default=4, help="fine-tuning epochs per round")
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--no-temporal", action="store_true")
    ap.add_argument("--no-anchor-gate", action="store_true")
    ap.add_argument("--no-balance", action="store_true")
    ap.add_argument("--no-replay", action="store_true")
    ap.add_argument("--inductive", type=int, default=0)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    os.makedirs(a.out, exist_ok=True)
    if os.path.exists(os.path.join(a.out, "result.json")):
        print("[skip]", a.out); return
    ra = json.load(open(os.path.join(a.src, "run.json")))
    set_seed(ra["seed"])
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu"); amp = dev.type == "cuda"
    rec = Recordings(ra["data"])
    ns = argparse.Namespace(**ra)
    tr, va, te = T.splits(rec, ns)
    target = va if ra["protocol"] == "inner" else te
    assert len(target), "empty target"
    if ra["protocol"] == "inner":
        assert np.all(rec.group[target] == ra["val_group"]) and np.all(rec.group[target] != ra["outer"])
    model0, mode = build_model(ra["backbone"], NUM_CLASSES)
    model0.load_state_dict(torch.load(os.path.join(a.src, "best.pt"), map_location="cpu")["state_dict"]); model0.to(dev)
    t0 = time.time(); logs = []
    log = lambda m: (print(m, flush=True), logs.append(m))
    items = eval_windows(rec, target)
    ytrue = np.array([rec.label[r] for r, _ in items]); recs = np.array([r for r, _ in items])
    p0, _, _ = predict(model0, loader(WindowDataset(rec, mode, items=items, ref=ra["ref"], v0=ra["v0"], horizon=ra["horizon"]),
                                     a.batch, False, a.workers, dev), dev, amp)
    res = {"src": a.src, "backbone": ra["backbone"], "ref": ra["ref"], "protocol": ra["protocol"], "outer": ra["outer"],
           "val_group": ra["val_group"], "seed": ra["seed"], "tau": a.tau, "rounds": a.rounds, "epochs": a.epochs, "lr": a.lr,
           "no_temporal": a.no_temporal, "no_anchor_gate": a.no_anchor_gate, "no_balance": a.no_balance, "no_replay": a.no_replay,
           "source_window": metrics(ytrue, p0.argmax(1)), "source_recording": recording_metrics(p0, ytrue, recs)}
    log(f"[{ra['backbone']}|{ra['ref']}|{ra['protocol']}|o{ra['outer']}|v{ra['val_group']}|s{ra['seed']}] source acc {res['source_window']['accuracy']:.4f}")
    starts = np.array([s for _, s in items])
    if a.rounds == 0:                      # nested selection chose "no adaptation": report the source model unchanged
        z = {"round": 0, "n_target": len(items), "n_pseudo": 0, "window": res["source_window"], "recording": res["source_recording"]}
        res["transductive"] = [z]
        if a.inductive:
            res["inductive"] = [dict(z)]
        np.savez_compressed(os.path.join(a.out, "adapt_predictions.npz"), prob=p0, y=ytrue, rec=recs, start=starts)
        if a.inductive:
            np.savez_compressed(os.path.join(a.out, "adapt_predictions_inductive.npz"), prob=p0, y=ytrue, rec=recs, start=starts)
        res["time_s"] = time.time() - t0; res["log"] = logs
        json.dump(res, open(os.path.join(a.out, "result.json"), "w", encoding="utf-8"), indent=1)
        print(f"[done] rounds=0 (no adaptation): {res['source_window']['accuracy']:.4f}", flush=True)
        return
    # transductive: adapt on all target windows, evaluate on the same windows
    st = adapt(copy.deepcopy(model0), rec, mode, ra, tr, items, items, a, dev, amp, log)
    res["transductive"] = []
    for s in st:
        pe = s.pop("eval_probs")
        s["window"] = metrics(ytrue, pe.argmax(1)); s["recording"] = recording_metrics(pe, ytrue, recs)
        res["transductive"].append(s)
    np.savez_compressed(os.path.join(a.out, "adapt_predictions.npz"), prob=pe, y=ytrue, rec=recs, start=starts)
    if a.inductive:
        order = sorted(set(recs.tolist()))
        half = {r: k % 2 for k, r in enumerate(order)}
        A = [it for it in items if half[it[0]] == 0]; B = [it for it in items if half[it[0]] == 1]
        comb = [np.zeros((len(items), NUM_CLASSES), np.float32) for _ in range(a.rounds)]
        pos = {it: k for k, it in enumerate(items)}
        for src_items, dst_items in ((A, B), (B, A)):
            stt = adapt(copy.deepcopy(model0), rec, mode, ra, tr, src_items, dst_items, a, dev, amp, log)
            for k, s in enumerate(stt):
                comb[k][[pos[it] for it in dst_items]] = s["eval_probs"]
        res["inductive"] = [{"round": k + 1, "window": metrics(ytrue, comb[k].argmax(1)), "recording": recording_metrics(comb[k], ytrue, recs)}
                            for k in range(a.rounds)]
        np.savez_compressed(os.path.join(a.out, "adapt_predictions_inductive.npz"), prob=comb[-1], y=ytrue, rec=recs, start=starts)
    res["time_s"] = time.time() - t0; res["log"] = logs
    json.dump(res, open(os.path.join(a.out, "result.json"), "w", encoding="utf-8"), indent=1)
    msg = " | ".join(f"r{s['round']} {s['window']['accuracy']:.4f}" for s in res["transductive"])
    if "inductive" in res:
        msg += " | inductive " + " ".join(f"r{s['round']} {s['window']['accuracy']:.4f}" for s in res["inductive"])
    print(f"[done] source {res['source_window']['accuracy']:.4f} -> transductive {msg}", flush=True)


if __name__ == "__main__":
    main()

"""Source training (stages ① + ②). Always saves best.pt + run.json, which ACTS (src/adapt.py) starts from.

--protocol inner : nested selection. Train on the two sessions that are neither --outer nor --val-group; select the
                   checkpoint on --val-group; report validation accuracy. The outer session is never loaded.
--protocol outer : final source model for outer test session --outer (train on the other 3 sessions, 20% of their
                   recordings held out for checkpoint selection) + one evaluation on the outer session
                   (+ early recognition and rotated-test robustness).
"""
import argparse, copy, json, os, time
import numpy as np
import torch
import torch.nn as nn

from .data import Recordings, WindowDataset, split_outer, split_inner, eval_windows, NUM_CLASSES, REFS
from .models import build_model, BACKBONES
from .common import set_seed, loader, predict, metrics, recording_metrics

TILTS = [-20, -10, -5, 5, 10, 20]


def add_args(ap):
    ap.add_argument("--backbone", required=True, choices=list(BACKBONES))
    ap.add_argument("--ref", required=True, choices=REFS)
    ap.add_argument("--horizon", type=int, default=400, help="T-DASC pool horizon in frames (-1 = from stream start)")
    ap.add_argument("--v0", type=float, default=0.15)
    ap.add_argument("--aug", default="base", choices=["base", "tilt"])
    ap.add_argument("--protocol", default="outer", choices=["outer", "inner"])
    ap.add_argument("--outer", type=int, default=0)
    ap.add_argument("--val-group", type=int, default=-1)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--wd", type=float, default=0.05)
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--n-per-rec", type=int, default=16)
    ap.add_argument("--data", default="data/recordings.npz")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--limit", type=int, default=0, help="smoke test only: subsample recordings")


def splits(rec, a):
    if a.protocol == "inner":
        tr, va = split_inner(rec, a.outer, a.val_group); te = np.array([], np.int64)
    else:
        tr, va, te = split_outer(rec, a.outer, a.seed)
    if a.limit:
        cut = lambda s: s[:: max(1, len(s) // a.limit)] if len(s) else s
        tr, va, te = cut(tr), cut(va), cut(te)
    assert np.all(rec.group[tr] != a.outer) and np.all(rec.group[va] != a.outer), "outer session leaked into train/val"
    if len(te):
        assert np.all(rec.group[te] == a.outer)
    return tr, va, te


def main(argv=None):
    ap = argparse.ArgumentParser(); add_args(ap)
    ap.add_argument("--early", type=int, default=0)
    ap.add_argument("--tilt-eval", type=int, default=0)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    os.makedirs(a.out, exist_ok=True)
    if os.path.exists(os.path.join(a.out, "result.json")):
        print("[skip]", a.out); return
    set_seed(a.seed)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu"); amp = dev.type == "cuda"
    model, mode = build_model(a.backbone, NUM_CLASSES); model.to(dev)
    rec = Recordings(a.data)
    tr, va, te = splits(rec, a)
    kw = dict(ref=a.ref, v0=a.v0, horizon=a.horizon)
    ds_tr = WindowDataset(rec, mode, rec_idx=tr, random_windows=True, augment=True, n_per_rec=a.n_per_rec, seed=a.seed, aug=a.aug, **kw)
    ds_va = WindowDataset(rec, mode, items=eval_windows(rec, va, stride=50), **kw)
    dl_tr, dl_va = loader(ds_tr, a.batch, True, a.workers, dev), loader(ds_va, a.batch, False, a.workers, dev)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=a.wd)
    steps = a.epochs * len(dl_tr); warm = 3 * len(dl_tr)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / warm) * 0.5 * (1 + np.cos(np.pi * min(1.0, s / steps))))
    crit = nn.CrossEntropyLoss(label_smoothing=0.1)
    hist, best, best_state, t0 = [], None, None, time.time()
    for ep in range(1, a.epochs + 1):
        model.train(); tl = tc = tn = 0
        for x, yb, _ in dl_tr:
            x, yb = x.to(dev, non_blocking=True), yb.to(dev, non_blocking=True)
            with torch.autocast(device_type=dev.type, dtype=torch.bfloat16, enabled=amp):
                out = model(x); loss = crit(out.float(), yb)
            opt.zero_grad(set_to_none=True); loss.backward(); nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step(); sched.step()
            tl += float(loss) * len(yb); tc += int((out.argmax(-1) == yb).sum()); tn += len(yb)
        pv, yv, _ = predict(model, dl_va, dev, amp)
        vloss = float(-np.log(np.clip(pv[np.arange(len(yv)), yv], 1e-9, 1)).mean()); vacc = float((pv.argmax(1) == yv).mean())
        hist.append({"epoch": ep, "train_loss": tl / tn, "train_acc": tc / tn, "val_loss": vloss, "val_acc": vacc})
        if best is None or (vacc, -vloss) > best[0]:
            best = ((vacc, -vloss), ep); best_state = copy.deepcopy(model.state_dict())
        if ep == 1 or ep % 10 == 0 or ep == a.epochs:
            print(f"[{a.backbone}|{a.ref}|{a.protocol}|o{a.outer}|v{a.val_group}|s{a.seed}] ep {ep} train {tl/tn:.3f}/{tc/tn:.3f} val {vloss:.3f}/{vacc:.3f} ({time.time()-t0:.0f}s)", flush=True)
        if not np.isfinite(tl):
            print("non-finite loss, stopping"); break
    model.load_state_dict(best_state)
    torch.save({"state_dict": best_state}, os.path.join(a.out, "best.pt"))
    json.dump(vars(a), open(os.path.join(a.out, "run.json"), "w"), indent=1)
    res = dict(vars(a))
    res.update({"best_epoch": best[1], "best_val_acc": best[0][0], "n_params": sum(p.numel() for p in model.parameters()),
                "train_time_s": time.time() - t0, "n_train": len(tr), "n_val": len(va), "n_test": len(te), "history": hist,
                "device": torch.cuda.get_device_name(0) if dev.type == "cuda" else "cpu", "torch": torch.__version__})
    if a.protocol == "outer":
        items = eval_windows(rec, te)
        ds_te = WindowDataset(rec, mode, items=items, **kw)
        pt, yt, _ = predict(model, loader(ds_te, a.batch, False, a.workers, dev), dev, amp)
        recs = np.array([r for r, _ in items])
        res["test_window"] = metrics(yt, pt.argmax(1)); res["test_recording"] = recording_metrics(pt, yt, recs)
        res["anchor_sources_test"] = dict(zip(*np.unique([ds_te.anchor_source(i) for i in range(len(items))], return_counts=True))) \
            if a.ref != "median" else None
        if res["anchor_sources_test"]:
            res["anchor_sources_test"] = {k: int(v) for k, v in res["anchor_sources_test"].items()}
        np.savez_compressed(os.path.join(a.out, "test_predictions.npz"), prob=pt, y=yt, rec=recs, start=np.array([s for _, s in items]))
        if a.early:
            res["early"] = {"1.0": res["test_window"]["accuracy"]}
            for frac in (0.25, 0.5, 0.75):
                pp, yp, _ = predict(model, loader(WindowDataset(rec, mode, items=items, prefix=frac, **kw), a.batch, False, a.workers, dev), dev, amp)
                res["early"][str(frac)] = float((pp.argmax(1) == yp).mean())
        if a.tilt_eval:
            res["tilt_eval"] = {"0": res["test_window"]["accuracy"]}
            for deg in TILTS:
                pp, yp, _ = predict(model, loader(WindowDataset(rec, mode, items=items, test_tilt=deg, **kw), a.batch, False, a.workers, dev), dev, amp)
                res["tilt_eval"][str(deg)] = float((pp.argmax(1) == yp).mean())
    json.dump(res, open(os.path.join(a.out, "result.json"), "w", encoding="utf-8"), indent=1)
    msg = f"val {res['best_val_acc']:.4f}" + (f" | test window {res['test_window']['accuracy']:.4f} recording {res['test_recording']['accuracy']:.4f}" if "test_window" in res else "")
    print(f"[done] {a.backbone} {a.ref} {a.protocol} o{a.outer} v{a.val_group} s{a.seed}: {msg}", flush=True)


if __name__ == "__main__":
    main()

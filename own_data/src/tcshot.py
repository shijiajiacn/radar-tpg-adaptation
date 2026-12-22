"""TC-SHOT: temporally consistent source-free test-time adaptation (v6). Same source models, target windows,
transductive / inductive protocol and outputs as src/tta.py (v5 SHOT); only the pseudo-labels differ.

Per round (= one epoch over the target windows, batch 32, no augmentation):
  1. predict all target windows; take penultimate features (input of the frozen last linear layer) and probabilities;
  2. temporal smoothing: average (unit-normalised) features and probabilities over the windows of the SAME recording
     within +/- h positions (h = 0: no smoothing, SHOT's clustering exactly);
  3. SHOT clustering (weighted then hard centroids, cosine) on the smoothed features -> pseudo-labels;
  4. --filter 1: keep only temporally consistent pseudo-labels (same label as the previous and next window of the
     recording) and class-balance them (<= ceil(1.5 x mean count per class), by similarity to the centroid);
  5. train everything except the frozen classifier with SHOT's loss: information maximisation (mean entropy - entropy
     of the mean prediction) + 0.3 x cross-entropy on the kept pseudo-labels (mean over kept windows in the batch).
     AdamW, lr = --lr, weight decay 0.05 (as v5 SHOT). If fewer than 8 windows are kept, the round uses IM only.
Variants (run_v6.py): tcshot = h in {1, 2}, filter 1; tcshot_nofilter = h in {1, 2}, filter 0; tcshot_nosmooth =
h 0, filter 1. (h 0, filter 0 is v5 SHOT.) Target labels are read only to REPORT accuracy / pseudo-label precision.
"""
import argparse, copy, json, os, time
import numpy as np
import torch
import torch.nn.functional as F

from . import v5  # noqa: F401
from .data import Recordings, WindowDataset, eval_windows, NUM_CLASSES
from .models import build_model
from .common import set_seed, loader, predict, metrics, recording_metrics
from . import train as T
from .tta import last_linear, entropy
from .tcshot_core import tc_pseudo


def features_probs(model, ds, a, dev, amp):
    head = last_linear(model)
    feats = []
    hook = head.register_forward_hook(lambda m, i, o: feats.append(i[0].detach().float().cpu()))
    probs, _, idx = predict(model, loader(ds, a.batch, False, a.workers, dev), dev, amp)
    hook.remove()
    Fm = torch.cat(feats).numpy()
    assert len(Fm) == len(probs) and np.array_equal(idx, np.arange(len(idx)))
    return Fm, probs


def run_rounds(model0, rec, mode, ra, items, eval_items, a, dev, amp, log):
    kw = dict(ref=ra["ref"], v0=ra["v0"], horizon=ra["horizon"])
    ds_t = WindowDataset(rec, mode, items=items, **kw)
    ds_e = WindowDataset(rec, mode, items=eval_items, **kw)
    model = copy.deepcopy(model0)
    head = last_linear(model)
    for p in model.parameters():
        p.requires_grad_(True)
    for p in head.parameters():
        p.requires_grad_(False)
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=a.lr, weight_decay=0.05)
    dl = loader(ds_t, a.batch, True, a.workers, dev)
    yt = np.array([rec.label[r] for r, _ in items])
    out = []
    for rnd in range(1, a.rounds + 1):
        model.eval()
        Fm, P = features_probs(model, ds_t, a, dev, amp)
        lab, keep = tc_pseudo(Fm, P, items, NUM_CLASSES, a.h, bool(a.filter))
        use_ce = int(keep.sum()) >= 8
        stat = {"round": rnd, "n_target": len(items), "n_pseudo": int(keep.sum()), "ce_used": use_ce,
                "pseudo_label_precision_for_reporting_only": float((lab[keep] == yt[keep]).mean()) if keep.any() else None,
                "pseudo_label_precision_all_for_reporting_only": float((lab == yt).mean())}
        lab_t, keep_t = torch.as_tensor(lab), torch.as_tensor(keep)
        model.train()
        tl = n = 0
        for x, _, i in dl:
            x = x.to(dev, non_blocking=True)
            with torch.autocast(device_type=dev.type, dtype=torch.bfloat16, enabled=amp):
                logits = model(x).float()
            p = logits.softmax(1)
            pm = p.mean(0)
            loss = entropy(logits).mean() + (pm * torch.log(pm + 1e-5)).sum()
            if use_ce:
                m = keep_t[i].to(dev).float()
                ce = F.cross_entropy(logits, lab_t[i].to(dev), reduction="none")
                loss = loss + 0.3 * (ce * m).sum() / m.sum().clamp(min=1.0)
            opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
            tl += float(loss) * len(x); n += len(x)
        stat["train_loss"] = tl / max(n, 1)
        model.eval()
        pe, ye, _ = predict(model, loader(ds_e, a.batch, False, a.workers, dev), dev, amp)
        stat["eval_probs"] = pe
        stat["eval_acc"] = float((pe.argmax(1) == ye).mean())
        log(f"  {a.method} round {rnd}: pseudo {stat['n_pseudo']}/{len(items)} (prec {stat['pseudo_label_precision_for_reporting_only']}) "
            f"loss {stat['train_loss']:.4f} -> eval acc {stat['eval_acc']:.4f}")
        if not np.isfinite(stat["train_loss"]):
            log("non-finite loss")
        out.append(stat)
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--method", default="tcshot", choices=["tcshot", "tcshot_nofilter", "tcshot_nosmooth"])
    ap.add_argument("--h", type=int, default=2)
    ap.add_argument("--filter", type=int, default=1)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--batch", type=int, default=32)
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
    tr, va, te = T.splits(rec, argparse.Namespace(**ra))
    target = va if ra["protocol"] == "inner" else te
    assert len(target), "empty target"
    if ra["protocol"] == "inner":
        assert np.all(rec.group[target] == ra["val_group"]) and np.all(rec.group[target] != ra["outer"])
    else:
        assert np.all(rec.group[target] == ra["outer"])
    model0, mode = build_model(ra["backbone"], NUM_CLASSES)
    model0.load_state_dict(torch.load(os.path.join(a.src, "best.pt"), map_location="cpu")["state_dict"]); model0.to(dev)
    t0 = time.time(); logs = []
    log = lambda m: (print(m, flush=True), logs.append(m))
    items = eval_windows(rec, target)
    ytrue = np.array([rec.label[r] for r, _ in items]); recs = np.array([r for r, _ in items]); starts = np.array([s for _, s in items])
    p0, _, _ = predict(model0, loader(WindowDataset(rec, mode, items=items, ref=ra["ref"], v0=ra["v0"], horizon=ra["horizon"]),
                                     a.batch, False, a.workers, dev), dev, amp)
    res = {"src": a.src, "method": a.method, "backbone": ra["backbone"], "ref": ra["ref"], "protocol": ra["protocol"],
           "outer": ra["outer"], "val_group": ra["val_group"], "seed": ra["seed"], "lr": a.lr, "h": a.h, "filter": a.filter,
           "rounds": a.rounds, "source_window": metrics(ytrue, p0.argmax(1)), "source_recording": recording_metrics(p0, ytrue, recs)}
    log(f"[{a.method}|h{a.h}|f{a.filter}|{ra['backbone']}|{ra['ref']}|{ra['protocol']}|o{ra['outer']}|v{ra['val_group']}|s{ra['seed']}] "
        f"source acc {res['source_window']['accuracy']:.4f}")
    st = run_rounds(model0, rec, mode, ra, items, items, a, dev, amp, log)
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
            stt = run_rounds(model0, rec, mode, ra, src_items, dst_items, a, dev, amp, log)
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
    print(f"[done] {a.method} source {res['source_window']['accuracy']:.4f} -> {msg}", flush=True)


if __name__ == "__main__":
    main()

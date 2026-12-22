"""Test-time adaptation BASELINES on exactly the same source models, target windows and protocol as ACTS
(src/adapt.py): transductive (adapt on all target windows, evaluate on the same) and inductive (recordings split into
halves A/B by position; adapt on A -> evaluate on B and vice versa). Target labels are only read to REPORT accuracy.

--method tent   TENT (Wang et al., ICLR 2021): minimise the mean prediction entropy, updating only the affine
                parameters of the normalisation layers (BatchNorm / LayerNorm); BatchNorm uses target batch statistics
                during adaptation (its running statistics are updated). Adam, lr = --lr. Source-free.
--method shot   SHOT (Liang et al., ICML 2020): freeze the classifier (last linear layer), update everything else with
                information maximisation (mean entropy - entropy of the mean prediction) + 0.3 x cross-entropy on
                self-supervised pseudo-labels from weighted then hard centroid clustering of the penultimate features
                (cosine distance, recomputed at the start of every epoch). AdamW, lr = --lr, wd 0.05. Source-free.
--method adabn  AdaBN (Li et al., 2016): re-estimate BatchNorm statistics on the target windows (no gradient).
                Only for models with BatchNorm (PCT-4D); 1 round.
Each round = one epoch over the target windows (batch 32, no augmentation); accuracy is reported after every round,
so nested selection can choose the number of rounds exactly as for ACTS.
"""
import argparse, copy, json, os, time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from . import v5  # noqa: F401
from .data import Recordings, WindowDataset, eval_windows, NUM_CLASSES
from .models import build_model
from .common import set_seed, loader, predict, metrics, recording_metrics
from . import train as T

BN = (nn.BatchNorm1d, nn.BatchNorm2d)
NORM = BN + (nn.LayerNorm, nn.GroupNorm)


def has_bn(model):
    return any(isinstance(m, BN) for m in model.modules())


def last_linear(model):
    lin = [m for m in model.modules() if isinstance(m, nn.Linear) and m.out_features == NUM_CLASSES]
    return lin[-1]


def entropy(logits):
    p = logits.softmax(1)
    return -(p * logits.log_softmax(1)).sum(1)


def tent_prepare(model):
    model.eval()
    params = []
    for p in model.parameters():
        p.requires_grad_(False)
    for m in model.modules():
        if isinstance(m, NORM):
            if isinstance(m, BN):
                m.train()
            for p in m.parameters():
                p.requires_grad_(True); params.append(p)
    return params


def shot_pseudo(model, dl, dev, amp):
    """Weighted then hard centroid clustering of penultimate features (SHOT, Sec. 3.3)."""
    head = last_linear(model)
    feats = []
    hook = head.register_forward_hook(lambda m, i, o: feats.append(i[0].detach().float().cpu()))
    probs, _, idx = predict(model, dl, dev, amp)
    hook.remove()
    # the loader is not shuffled, so the hook saw the windows in item order, the same order predict() returns
    Fm = torch.cat(feats).numpy()
    assert len(Fm) == len(probs) and np.array_equal(idx, np.arange(len(idx)))
    Fm = np.concatenate([Fm, np.ones((len(Fm), 1), np.float32)], 1)
    Fm /= np.linalg.norm(Fm, axis=1, keepdims=True) + 1e-12
    W = probs
    for _ in range(2):
        C = (W.T @ Fm) / (W.sum(0)[:, None] + 1e-8)
        C /= np.linalg.norm(C, axis=1, keepdims=True) + 1e-12
        lab = (Fm @ C.T).argmax(1)
        W = np.eye(NUM_CLASSES)[lab]
    return lab


def run_rounds(method, model0, rec, mode, ra, items, eval_items, a, dev, amp, log):
    kw = dict(ref=ra["ref"], v0=ra["v0"], horizon=ra["horizon"])
    ds_t = WindowDataset(rec, mode, items=items, **kw)
    ds_e = WindowDataset(rec, mode, items=eval_items, **kw)
    model = copy.deepcopy(model0)
    out = []
    if method == "adabn":
        for m in model.modules():
            if isinstance(m, BN):
                m.reset_running_stats(); m.momentum = None
        model.eval()
        for m in model.modules():
            if isinstance(m, BN):
                m.train()
        with torch.no_grad():
            for x, _, _ in loader(ds_t, a.batch, False, a.workers, dev):
                with torch.autocast(device_type=dev.type, dtype=torch.bfloat16, enabled=amp):
                    model(x.to(dev, non_blocking=True))
        pe, ye, _ = predict(model, loader(ds_e, a.batch, False, a.workers, dev), dev, amp)
        return [{"round": 1, "eval_probs": pe, "eval_acc": float((pe.argmax(1) == ye).mean())}]
    if method == "tent":
        params = tent_prepare(model)
        opt = torch.optim.Adam(params, lr=a.lr, betas=(0.9, 0.999))
    else:
        head = last_linear(model)
        for p in model.parameters():
            p.requires_grad_(True)
        for p in head.parameters():
            p.requires_grad_(False)
        opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=a.lr, weight_decay=0.05)
    dl = loader(ds_t, a.batch, True, a.workers, dev)
    for rnd in range(1, a.rounds + 1):
        stat = {"round": rnd, "n_target": len(items)}
        if method == "shot":
            lab = torch.as_tensor(shot_pseudo(model, loader(ds_t, a.batch, False, a.workers, dev), dev, amp))
            yt = np.array([rec.label[r] for r, _ in items])
            stat["pseudo_label_precision_for_reporting_only"] = float((lab.numpy() == yt).mean())
            model.train()
        tl = n = 0
        for x, _, i in dl:
            x = x.to(dev, non_blocking=True)
            with torch.autocast(device_type=dev.type, dtype=torch.bfloat16, enabled=amp):
                logits = model(x).float()
            if method == "tent":
                loss = entropy(logits).mean()
            else:
                p = logits.softmax(1)
                pm = p.mean(0)
                loss = entropy(logits).mean() + (pm * torch.log(pm + 1e-5)).sum() \
                    + 0.3 * F.cross_entropy(logits, lab[i].to(dev))
            opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
            tl += float(loss) * len(x); n += len(x)
        if method == "tent":
            model.eval()
            for m in model.modules():
                if isinstance(m, BN):
                    m.train()
        stat["train_loss"] = tl / max(n, 1)
        model.eval()
        pe, ye, _ = predict(model, loader(ds_e, a.batch, False, a.workers, dev), dev, amp)
        if method == "tent":
            for m in model.modules():
                if isinstance(m, BN):
                    m.train()
        stat["eval_probs"] = pe
        stat["eval_acc"] = float((pe.argmax(1) == ye).mean())
        log(f"  {method} round {rnd}: loss {stat['train_loss']:.4f} -> eval acc {stat['eval_acc']:.4f}")
        if not np.isfinite(stat["train_loss"]):
            log("non-finite loss")
        out.append(stat)
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--method", required=True, choices=["tent", "shot", "adabn"])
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
    if a.method == "adabn":
        if not has_bn(model0):
            raise SystemExit(f"adabn not applicable: {ra['backbone']} has no BatchNorm")
        a.rounds = 1
    t0 = time.time(); logs = []
    log = lambda m: (print(m, flush=True), logs.append(m))
    items = eval_windows(rec, target)
    ytrue = np.array([rec.label[r] for r, _ in items]); recs = np.array([r for r, _ in items]); starts = np.array([s for _, s in items])
    p0, _, _ = predict(model0, loader(WindowDataset(rec, mode, items=items, ref=ra["ref"], v0=ra["v0"], horizon=ra["horizon"]),
                                     a.batch, False, a.workers, dev), dev, amp)
    res = {"src": a.src, "method": a.method, "backbone": ra["backbone"], "ref": ra["ref"], "protocol": ra["protocol"],
           "outer": ra["outer"], "val_group": ra["val_group"], "seed": ra["seed"], "lr": a.lr, "rounds": a.rounds,
           "source_window": metrics(ytrue, p0.argmax(1)), "source_recording": recording_metrics(p0, ytrue, recs)}
    log(f"[{a.method}|{ra['backbone']}|{ra['ref']}|{ra['protocol']}|o{ra['outer']}|v{ra['val_group']}|s{ra['seed']}] source acc {res['source_window']['accuracy']:.4f}")
    st = run_rounds(a.method, model0, rec, mode, ra, items, items, a, dev, amp, log)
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
            stt = run_rounds(a.method, model0, rec, mode, ra, src_items, dst_items, a, dev, amp, log)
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

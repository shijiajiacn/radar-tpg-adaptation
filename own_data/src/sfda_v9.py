"""v9 part D: newer source-free / test-time adaptation baselines on exactly the same source models, target windows and
transductive / inductive protocol as src/tta.py (v5) and src/tcshot.py (v6). Target labels only REPORT accuracy.

--method nrc  NRC (Yang et al., NeurIPS 2021): feature / score memory bank of all target windows; for every window,
              its K nearest neighbours (cosine, self excluded) and, for each of them, their KK nearest neighbours.
              Loss = - sum_k w_k <p_i, s_k>  (w = 1 for reciprocal neighbours, else 0.1)
                     - sum_{k,m} 0.1 <p_i, s_km>  (expanded neighbours, i itself excluded)
                     + sum_c pbar_c log pbar_c     (diversity; pbar = batch-mean prediction).
              (K, KK) from {(3, 2), (5, 5)}.
--method aad  AaD (Yang et al., NeurIPS 2022): same bank; Loss = - sum_k <p_i, s_k> over the K nearest neighbours
              + lambda * mean_i sum_{j != i in batch} <p_i, p_j>, lambda = alpha (1 + 10 t / t_max)^(-beta),
              alpha = 1, beta = 5 (fixed), t = optimisation step. K in {3, 5}.
              NRC / AaD: all parameters are trained (classifier included, as in the authors' code); AdamW, lr = --lr,
              weight decay 0.05 (the optimiser of our SHOT / TC-SHOT, so only the objective differs). Bank entries of
              the windows in the batch are refreshed with the batch outputs (detached) at every step; the bank is
              initialised by one pass over all adaptation windows before round 1.
--method sar  SAR (Niu et al., ICLR 2023): entropy minimisation of reliable windows (entropy < 0.4 ln C) with
              sharpness-aware minimisation (rho 0.05, base SGD momentum 0.9, lr = --lr) on the affine parameters of the
              normalisation layers (BatchNorm uses target batch statistics, as TENT); the second SAM pass keeps the
              windows that are reliable in both passes; model recovery: if the exponential moving average (0.9) of the
              second-pass loss drops below 0.2, the model and the optimiser are reset to the source state.
Each round = one epoch over the adaptation windows (batch 32, shuffled, no augmentation); accuracy after every round.
"""
import argparse, copy, json, math, os, time
import numpy as np
import torch
import torch.nn.functional as F

from . import v8  # noqa: F401
from . import v9  # noqa: F401
from .data import Recordings, WindowDataset, eval_windows, NUM_CLASSES
from .models import build_model
from .common import set_seed, loader, predict, metrics, recording_metrics
from . import train as T
from .tta import last_linear, entropy, tent_prepare, BN


# ------------------------------------------------------------------------------------------- losses (pure torch)
def knn(fb, f, k, exclude_self_idx=None):
    """Indices of the k nearest bank rows (cosine) for each row of f; the row's own bank index is excluded."""
    d = f @ fb.T
    if exclude_self_idx is not None:
        d[torch.arange(len(f), device=f.device), exclude_self_idx] = -float("inf")
    return d.topk(k, dim=1).indices


def nrc_loss(p, f, idx, fb, sb, K, KK):
    """p: (B, C) softmax of the batch; f: (B, D) normalised detached features; idx: (B,) bank indices."""
    K, KK = min(K, len(fb) - 1), min(KK, len(fb) - 1)          # only binds for tiny smoke-test banks
    nn_ = knn(fb, f, K, idx)                                      # (B, K)
    s_near = sb[nn_]                                              # (B, K, C)
    nn_nn = (fb[nn_] @ fb.T)                                      # (B, K, N)
    nn_nn.scatter_(2, nn_.unsqueeze(-1), -float("inf"))           # a neighbour is not its own neighbour
    nn_nn = nn_nn.topk(KK, dim=2).indices                         # (B, K, KK)
    recip = (nn_nn == idx.view(-1, 1, 1)).any(-1).float()        # (B, K)
    w = torch.where(recip > 0, torch.ones_like(recip), 0.1 * torch.ones_like(recip))
    w_kk = 0.1 * (nn_nn != idx.view(-1, 1, 1)).float()            # (B, K, KK), i itself excluded
    s_kk = sb[nn_nn]                                              # (B, K, KK, C)
    near = (w * (s_near * p.unsqueeze(1)).sum(-1)).sum(1)
    exp = (w_kk * (s_kk * p.view(len(p), 1, 1, -1)).sum(-1)).sum((1, 2))
    pm = p.mean(0)
    return -(near + exp).mean() + (pm * torch.log(pm + 1e-5)).sum()


def aad_loss(p, f, idx, fb, sb, K, lam):
    nn_ = knn(fb, f, min(K, len(fb) - 1), idx)
    att = (sb[nn_] * p.unsqueeze(1)).sum(-1).sum(1)               # (B,)
    dot = p @ p.T
    disp = (dot.sum(1) - dot.diagonal())                         # sum over j != i
    return -att.mean() + lam * disp.mean()


# ------------------------------------------------------------------------------------------- engine
def bank_pass(model, ds, a, dev, amp):
    head = last_linear(model); feats = []
    hook = head.register_forward_hook(lambda m, i, o: feats.append(i[0].detach().float().cpu()))
    probs, _, idx = predict(model, loader(ds, a.batch, False, a.workers, dev), dev, amp)
    hook.remove()
    Fm = torch.cat(feats)
    assert len(Fm) == len(probs) and np.array_equal(idx, np.arange(len(idx)))
    return F.normalize(Fm, dim=1).to(dev), torch.as_tensor(probs).to(dev)


def run_rounds(method, model0, rec, mode, ra, items, eval_items, a, dev, amp, log):
    kw = dict(ref=ra["ref"], v0=ra["v0"], horizon=ra["horizon"])
    ds_t = WindowDataset(rec, mode, items=items, **kw)
    ds_e = WindowDataset(rec, mode, items=eval_items, **kw)
    model = copy.deepcopy(model0)
    dl = loader(ds_t, a.batch, True, a.workers, dev)
    t_max = max(1, a.rounds * len(dl)); step = 0
    out = []
    if method == "sar":
        state0 = copy.deepcopy(model0.state_dict())
        params = tent_prepare(model)
        opt = torch.optim.SGD(params, lr=a.lr, momentum=0.9)
        E0, rho, ema, n_reset = 0.4 * math.log(NUM_CLASSES), 0.05, None, 0
    else:
        model.eval()
        fb, sb = bank_pass(model, ds_t, a, dev, amp)
        for p in model.parameters():
            p.requires_grad_(True)
        opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=0.05)
        head = last_linear(model); cur = {}
        hook = head.register_forward_hook(lambda m, i, o: cur.__setitem__("f", i[0]))
    for rnd in range(1, a.rounds + 1):
        stat = {"round": rnd, "n_target": len(items)}
        tl = n = 0
        if method == "sar":
            model.eval()
            for m in model.modules():
                if isinstance(m, BN):
                    m.train()
            n_rel = 0
            for x, _, _ in dl:
                x = x.to(dev, non_blocking=True)
                with torch.autocast(device_type=dev.type, dtype=torch.bfloat16, enabled=amp):
                    ent = entropy(model(x).float())
                m1 = ent < E0
                if not m1.any():
                    continue
                opt.zero_grad(set_to_none=True); ent[m1].mean().backward()
                with torch.no_grad():
                    g = [p.grad for p in params if p.grad is not None]
                    gn = torch.norm(torch.stack([q.norm(2) for q in g]), 2) if g else torch.tensor(0.0)
                    eps = [(p, p.grad * (rho / (gn + 1e-12))) for p in params if p.grad is not None]
                    for p, e in eps:
                        p.add_(e)
                opt.zero_grad(set_to_none=True)
                with torch.autocast(device_type=dev.type, dtype=torch.bfloat16, enabled=amp):
                    ent2 = entropy(model(x).float())[m1]
                m2 = ent2 < E0
                if m2.any():
                    loss2 = ent2[m2].mean(); loss2.backward()
                with torch.no_grad():
                    for p, e in eps:
                        p.sub_(e)
                if m2.any():
                    opt.step(); n_rel += int(m2.sum())
                    tl += float(loss2) * int(m2.sum()); n += int(m2.sum())
                    ema = float(loss2) if ema is None else 0.9 * ema + 0.1 * float(loss2)
                    if ema < 0.2:
                        model.load_state_dict(state0); params = tent_prepare(model)
                        opt = torch.optim.SGD(params, lr=a.lr, momentum=0.9); ema = None; n_reset += 1
                opt.zero_grad(set_to_none=True)
            stat.update(n_reliable=n_rel, n_reset=n_reset)
        else:
            model.train()
            for x, _, i in dl:
                x, i = x.to(dev, non_blocking=True), i.to(dev)
                with torch.autocast(device_type=dev.type, dtype=torch.bfloat16, enabled=amp):
                    logits = model(x).float()
                p = logits.softmax(1)
                with torch.no_grad():
                    f = F.normalize(cur["f"].detach().float(), dim=1)
                    fb[i] = f; sb[i] = p.detach()
                if method == "nrc":
                    loss = nrc_loss(p, f, i, fb, sb, a.K, a.KK)
                else:
                    loss = aad_loss(p, f, i, fb, sb, a.K, (1 + 10 * step / t_max) ** (-5.0))
                opt.zero_grad(set_to_none=True); loss.backward(); opt.step(); step += 1
                tl += float(loss) * len(x); n += len(x)
        stat["train_loss"] = tl / max(n, 1)
        model.eval()
        pe, ye, _ = predict(model, loader(ds_e, a.batch, False, a.workers, dev), dev, amp)
        stat["eval_probs"] = pe; stat["eval_acc"] = float((pe.argmax(1) == ye).mean())
        log(f"  {method} round {rnd}: loss {stat['train_loss']:.4f} -> eval acc {stat['eval_acc']:.4f}"
            + (f" (reliable {stat['n_reliable']}, resets {stat['n_reset']})" if method == "sar" else ""))
        if not np.isfinite(stat["train_loss"]):
            log("non-finite loss")
        out.append(stat)
    if method != "sar":
        hook.remove()
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(allow_abbrev=False)
    ap.add_argument("--src", required=True)
    ap.add_argument("--method", required=True, choices=["nrc", "aad", "sar"])
    ap.add_argument("--lr", type=float, required=True)
    ap.add_argument("--K", type=int, default=5)
    ap.add_argument("--KK", type=int, default=5)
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
           "outer": ra["outer"], "val_group": ra["val_group"], "seed": ra["seed"], "lr": a.lr, "K": a.K, "KK": a.KK, "rounds": a.rounds,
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

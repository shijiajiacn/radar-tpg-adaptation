"""v11: ROID (Marsden, Doebler, Yang, "Universal Test-time Adaptation through Weight Ensembling, Diversity Weighting,
and Prior Correction", WACV 2024, doi 10.1109/WACV57701.2024.00254) on exactly the same source models, target windows
and transductive / inductive protocol as src/tta.py, src/tcshot.py and src/sfda_v9.py. Target labels only REPORT
accuracy. Entry: python -m src.roid_v11 (own data, Pantomime folds 0/1); python -m src.roid_v11b (with the v9b
subject-disjoint patch, Pantomime folds 2/3). Same CLI as src/sfda_v9.py except --method.

Per batch (official classification/methods/roid.py, defaults of classification/conf.py):
  weights (no grad): w_div = minmax(1 - cos(p_i, pbar)), w_cert = minmax(-H(p_i)), w = exp(w_div w_cert / tau),
      tau = 1/3; samples with w_div < mean(w_div) are dropped (weight 0); pbar <- 0.9 pbar + 0.1 mean_i p_i (pbar_0 =
      uniform), updated after the weights.
  loss = [sum_kept w * SLR(logits) + sum_kept w * SCE(logits(aug view), logits)] / B ; SLR = -sum_c p_c log(p_c /
      (1 - p_c)) with p clipped at 0.99; SCE = symmetric cross-entropy (a = 0.5), gradient through both views.
  parameters: affine parameters of the normalisation layers (BatchNorm / LayerNorm / GroupNorm; BatchNorm uses target
      batch statistics during adaptation), Adam (betas 0.9, 0.999, weight decay 0), lr = --lr.
  after every step: theta <- 0.99 theta + 0.01 theta_source (weight ensembling) for the updated parameters.
Radar adaptations (fixed before the experiment, see 00_START_HERE_v11.md):
  augmented view = the source-training augmentation of WindowDataset (aug 'base': 10 % point dropout, scale
      U(0.9, 1.1), jitter), instead of image colour / affine / flip transforms;
  batch 32, shuffled, one epoch per round (as every other method here); evaluation with the adapted model frozen
      (model.eval(): BatchNorm running statistics, as TENT / SAR here);
  prior correction (paper eq. 6) with the prior estimated from the adapted model's predictions on the ADAPTATION
      windows, applied to the evaluation probabilities (renormalised). Predictions without prior correction are saved
      as well (adapt_predictions*_nopc.npz, secondary analysis);
  a batch with fewer than 2 kept samples skips the consistency term (BatchNorm cannot run on one sample in train
      mode); the number of such batches is logged (n_consistency_skipped).
"""
import argparse, copy, json, os, time
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset

from . import v8  # noqa: F401
from . import v9  # noqa: F401
from .data import Recordings, WindowDataset, eval_windows, NUM_CLASSES
from .models import build_model
from .common import set_seed, loader, predict, metrics, recording_metrics
from . import train as T
from .tta import tent_prepare, BN
from .roid_core_v11 import TAU, BETA, ALPHA, CLIP, SCE_A, EPS_SLR, prior_correct


class PairDataset(Dataset):
    """(clean window, augmented window, index). The augmented view draws from RandomState((seed, round, index)), so it
    is reproducible and independent of the number of loader workers."""

    def __init__(self, clean, aug, seed, rnd):
        self.clean, self.aug, self.seed, self.rnd = clean, aug, seed, rnd

    def __len__(self):
        return len(self.clean)

    def __getitem__(self, i):
        x, y, _ = self.clean[i]
        self.aug.rng = np.random.RandomState([self.seed, self.rnd, i])
        xa, _, _ = self.aug[i]
        return x, xa, i


def minmax_t(v):
    d = v.max() - v.min()
    return (v - v.min()) / d if float(d) > 0 else torch.zeros_like(v)


def slr_t(logits):
    p = logits.softmax(1).clamp(0.0, CLIP)
    return -(p * torch.log(p / (1.0 - p) + EPS_SLR)).sum(1)


def sce_t(x, x_ema):
    return -(1 - SCE_A) * (x_ema.softmax(1) * x.log_softmax(1)).sum(1) - SCE_A * (x.softmax(1) * x_ema.log_softmax(1)).sum(1)


def roid_step_loss(logits, probs_ema):
    """Sample weights, keep mask and the updated running class vector, all without gradient. Returns (w, keep, pbar_new)."""
    with torch.no_grad():
        p = logits.softmax(1)
        wd = minmax_t(1 - F.cosine_similarity(probs_ema.unsqueeze(0), p, dim=1))
        keep = ~(wd < wd.mean())
        wc = minmax_t((p * logits.log_softmax(1)).sum(1))
        w = torch.exp(wd * wc / TAU); w[~keep] = 0.0
        pbar = BETA * probs_ema + (1 - BETA) * p.mean(0)
    return w, keep, pbar


def train_mode(model):
    model.eval()
    for m in model.modules():
        if isinstance(m, BN):
            m.train()


def run_rounds(model0, rec, mode, ra, items, eval_items, a, dev, amp, log):
    kw = dict(ref=ra["ref"], v0=ra["v0"], horizon=ra["horizon"])
    ds_t = WindowDataset(rec, mode, items=items, **kw)
    ds_a = WindowDataset(rec, mode, items=items, augment=True, aug="base", **kw)
    ds_e = WindowDataset(rec, mode, items=eval_items, **kw)
    model = copy.deepcopy(model0)
    params = tent_prepare(model)
    src = [p.detach().clone() for p in params]
    opt = torch.optim.Adam(params, lr=a.lr, betas=(0.9, 0.999), weight_decay=0.0)
    pbar = torch.full((NUM_CLASSES,), 1.0 / NUM_CLASSES, device=dev)
    same = list(items) == list(eval_items)
    out = []
    for rnd in range(1, a.rounds + 1):
        stat = {"round": rnd, "n_target": len(items)}
        dl = loader(PairDataset(ds_t, ds_a, ra["seed"], rnd), a.batch, True, a.workers, dev)
        train_mode(model)
        tl = n = kept = n_sce_skip = 0
        for x, xa, _ in dl:
            x, xa = x.to(dev, non_blocking=True), xa.to(dev, non_blocking=True)
            B = len(x)
            with torch.autocast(device_type=dev.type, dtype=torch.bfloat16, enabled=amp):
                logits = model(x).float()
            w, keep, pbar = roid_step_loss(logits, pbar)
            if not keep.any():
                continue
            loss = (slr_t(logits)[keep] * w[keep]).sum() / B
            if int(keep.sum()) >= 2:          # BatchNorm in train mode cannot process a single sample
                with torch.autocast(device_type=dev.type, dtype=torch.bfloat16, enabled=amp):
                    la = model(xa[keep]).float()
                loss = loss + (sce_t(la, logits[keep]) * w[keep]).sum() / B
            else:
                n_sce_skip += 1
            opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
            with torch.no_grad():
                for p, p0 in zip(params, src):
                    p.mul_(ALPHA).add_(p0, alpha=1 - ALPHA)
            tl += float(loss) * B; n += B; kept += int(keep.sum())
        stat.update(train_loss=tl / max(n, 1), n_kept=kept, n_consistency_skipped=n_sce_skip)
        model.eval()
        pe, ye, _ = predict(model, loader(ds_e, a.batch, False, a.workers, dev), dev, amp)
        pa = pe if same else predict(model, loader(ds_t, a.batch, False, a.workers, dev), dev, amp)[0]
        stat["eval_probs_nopc"] = pe
        stat["eval_probs"] = prior_correct(pe, pa)
        stat["eval_acc"] = float((stat["eval_probs"].argmax(1) == ye).mean())
        stat["eval_acc_nopc"] = float((pe.argmax(1) == ye).mean())
        log(f"  roid round {rnd}: loss {stat['train_loss']:.4f} kept {kept}/{n} -> eval acc {stat['eval_acc']:.4f} (no PC {stat['eval_acc_nopc']:.4f})")
        if not np.isfinite(stat["train_loss"]):
            log("non-finite loss")
        out.append(stat)
    return out


def save(path, prob, y, rec, start):
    np.savez_compressed(path, prob=prob.astype(np.float32), y=y, rec=rec, start=start)


def main(argv=None):
    ap = argparse.ArgumentParser(allow_abbrev=False)
    ap.add_argument("--src", required=True)
    ap.add_argument("--lr", type=float, required=True)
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
    res = {"src": a.src, "method": "roid", "backbone": ra["backbone"], "ref": ra["ref"], "protocol": ra["protocol"],
           "outer": ra["outer"], "val_group": ra["val_group"], "seed": ra["seed"], "lr": a.lr, "rounds": a.rounds, "batch": a.batch,
           "source_window": metrics(ytrue, p0.argmax(1)), "source_recording": recording_metrics(p0, ytrue, recs)}
    log(f"[roid|{ra['backbone']}|{ra['ref']}|{ra['protocol']}|o{ra['outer']}|v{ra['val_group']}|s{ra['seed']}] source acc {res['source_window']['accuracy']:.4f}")
    st = run_rounds(model0, rec, mode, ra, items, items, a, dev, amp, log)
    res["transductive"] = []
    for s in st:
        pe, pn = s.pop("eval_probs"), s.pop("eval_probs_nopc")
        s["window"] = metrics(ytrue, pe.argmax(1)); s["recording"] = recording_metrics(pe, ytrue, recs)
        s["window_nopc"] = metrics(ytrue, pn.argmax(1))
        res["transductive"].append(s)
    save(os.path.join(a.out, "adapt_predictions.npz"), pe, ytrue, recs, starts)
    save(os.path.join(a.out, "adapt_predictions_nopc.npz"), pn, ytrue, recs, starts)
    if a.inductive:
        order = sorted(set(recs.tolist()))
        half = {r: k % 2 for k, r in enumerate(order)}
        A = [it for it in items if half[it[0]] == 0]; B = [it for it in items if half[it[0]] == 1]
        comb = [np.zeros((len(items), NUM_CLASSES), np.float32) for _ in range(a.rounds)]
        combn = [np.zeros((len(items), NUM_CLASSES), np.float32) for _ in range(a.rounds)]
        pos = {it: k for k, it in enumerate(items)}
        for src_items, dst_items in ((A, B), (B, A)):
            stt = run_rounds(model0, rec, mode, ra, src_items, dst_items, a, dev, amp, log)
            for k, s in enumerate(stt):
                comb[k][[pos[it] for it in dst_items]] = s["eval_probs"]
                combn[k][[pos[it] for it in dst_items]] = s["eval_probs_nopc"]
        res["inductive"] = [{"round": k + 1, "window": metrics(ytrue, comb[k].argmax(1)), "recording": recording_metrics(comb[k], ytrue, recs),
                             "window_nopc": metrics(ytrue, combn[k].argmax(1))} for k in range(a.rounds)]
        save(os.path.join(a.out, "adapt_predictions_inductive.npz"), comb[-1], ytrue, recs, starts)
        save(os.path.join(a.out, "adapt_predictions_inductive_nopc.npz"), combn[-1], ytrue, recs, starts)
    res["time_s"] = time.time() - t0; res["log"] = logs
    json.dump(res, open(os.path.join(a.out, "result.json"), "w", encoding="utf-8"), indent=1)
    msg = " | ".join(f"r{s['round']} {s['window']['accuracy']:.4f}" for s in res["transductive"])
    if "inductive" in res:
        msg += " | inductive " + " ".join(f"r{s['round']} {s['window']['accuracy']:.4f}" for s in res["inductive"])
    print(f"[done] roid source {res['source_window']['accuracy']:.4f} -> {msg}", flush=True)


if __name__ == "__main__":
    main()

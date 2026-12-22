"""Shared helpers: seeding, loaders, prediction, metrics."""
import numpy as np
import torch
from torch.utils.data import DataLoader

from .data import NUM_CLASSES


def set_seed(s):
    import random
    random.seed(s); np.random.seed(s); torch.manual_seed(s); torch.cuda.manual_seed_all(s)


def worker_init(wid):
    info = torch.utils.data.get_worker_info()
    ds = info.dataset
    for k, d in enumerate(getattr(ds, "datasets", [ds])):          # also handles ConcatDataset
        d.rng = np.random.RandomState((torch.initial_seed() + 1000 * k + wid) % 2 ** 32)


def loader(ds, batch, shuffle, workers, dev):
    return DataLoader(ds, batch, shuffle=shuffle, drop_last=shuffle and len(ds) > batch, num_workers=workers,
                      worker_init_fn=worker_init, pin_memory=dev.type == "cuda", persistent_workers=workers > 0)


@torch.no_grad()
def predict(model, dl, dev, amp):
    """Returns softmax probabilities (in dataset order), labels and item indices."""
    model.eval(); P, Y, I = [], [], []
    for x, y, i in dl:
        with torch.autocast(device_type=dev.type, dtype=torch.bfloat16, enabled=amp):
            out = model(x.to(dev, non_blocking=True))
        P.append(torch.softmax(out.float(), -1).cpu()); Y.append(y); I.append(i)
    P, Y, I = torch.cat(P).numpy(), torch.cat(Y).numpy(), torch.cat(I).numpy()
    o = np.argsort(I)
    return P[o], Y[o], I[o]


def metrics(y, p, k=NUM_CLASSES):
    cm = np.zeros((k, k), np.int64); np.add.at(cm, (y, p), 1)
    sup, pred, tp = cm.sum(1), cm.sum(0), np.diag(cm).astype(float)
    present = sup > 0
    rec = np.where(present, tp / np.maximum(sup, 1), np.nan)
    prec = np.where(pred > 0, tp / np.maximum(pred, 1), 0.0)
    r0 = np.nan_to_num(rec)
    f1 = np.where(present & (prec + r0 > 0), 2 * prec * r0 / np.maximum(prec + r0, 1e-12), 0.0)
    n = cm.sum(); acc = tp.sum() / max(n, 1); pe = (sup * pred).sum() / max(n, 1) ** 2
    return {"n": int(n), "accuracy": float(acc), "macro_recall": float(np.nanmean(rec[present])), "macro_f1": float(f1[present].mean()),
            "kappa": float((acc - pe) / (1 - pe)) if pe < 1 else 0.0,
            "per_class_recall": [None if np.isnan(x) else float(x) for x in rec], "confusion": cm.tolist()}


def recording_metrics(probs, y, recs):
    ur = np.unique(recs)
    yr = np.array([y[recs == r][0] for r in ur]); pr = np.array([probs[recs == r].mean(0).argmax() for r in ur])
    return metrics(yr, pr)

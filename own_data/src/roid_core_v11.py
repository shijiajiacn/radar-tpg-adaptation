"""v11: numpy-only parts of ROID (Marsden, Doebler, Yang, WACV 2024, doi 10.1109/WACV57701.2024.00254) used by
src/roid_v11.py and checked in tools/unit_check_v11.py (no torch needed here).

Constants as in the paper and the official code (classification/conf.py):
  TAU = 1/3            temperature of the sample weights      (ROID.TEMPERATURE)
  BETA = 0.9           momentum of the running class-probability vector (ROID.MOMENTUM_PROBS)
  ALPHA = 0.99         weight ensembling with the source weights after every step (ROID.MOMENTUM_SRC)
  CLIP = 0.99          probability clip of the soft likelihood ratio loss
  SCE_A = 0.5          symmetric cross-entropy mixing of the consistency loss
"""
import numpy as np

TAU, BETA, ALPHA, CLIP, SCE_A, EPS_SLR = 1.0 / 3.0, 0.9, 0.99, 0.99, 0.5, 1e-5


def softmax(z):
    z = z - z.max(1, keepdims=True); e = np.exp(z)
    return e / e.sum(1, keepdims=True)


def minmax(v):
    """(v - min) / (max - min); the official code has no epsilon (0/0 for a constant batch). We return zeros for a
    constant batch instead (all samples then get weight exp(0) = 1 before masking)."""
    d = v.max() - v.min()
    return (v - v.min()) / d if d > 0 else np.zeros_like(v)


def weights_and_mask(logits, probs_ema):
    """ROID sample weights. Returns (weights, keep) with keep = diversity weight >= its batch mean (the official
    mask = w_div < mean drops samples), weights = exp(w_div * w_cert / TAU) with both terms min-max normalised."""
    p = softmax(logits)
    cos = (p @ probs_ema) / (np.linalg.norm(p, axis=1) * np.linalg.norm(probs_ema) + 1e-12)
    wd = minmax(1.0 - cos)
    keep = ~(wd < wd.mean())
    wc = minmax((p * np.log(p + 1e-30)).sum(1))          # negative entropy
    w = np.exp(wd * wc / TAU)
    w[~keep] = 0.0
    return w, keep


def slr(logits):
    """Soft likelihood ratio loss per sample: -sum_c p_c log(p_c / (1 - p_c)), p clipped to [0, 0.99] (official code)."""
    p = np.clip(softmax(logits), 0.0, CLIP)
    return -(p * np.log(p / (1.0 - p) + EPS_SLR)).sum(1)


def sce(logits_aug, logits):
    """Symmetric cross-entropy between the augmented and the original view (official SymmetricCrossEntropy, a = 0.5)."""
    la = logits_aug - logits_aug.max(1, keepdims=True); la = la - np.log(np.exp(la).sum(1, keepdims=True))
    lo = logits - logits.max(1, keepdims=True); lo = lo - np.log(np.exp(lo).sum(1, keepdims=True))
    return -(1 - SCE_A) * (np.exp(lo) * la).sum(1) - SCE_A * (np.exp(la) * lo).sum(1)


def roid_loss(logits, logits_aug_kept, probs_ema, batch_size):
    """Total ROID loss of one batch (reference for the torch implementation): (sum_kept w * SLR + sum_kept w * SCE) / B."""
    w, keep = weights_and_mask(logits, probs_ema)
    l = (slr(logits)[keep] * w[keep]).sum()
    if keep.any():
        l += (sce(logits_aug_kept, logits[keep]) * w[keep]).sum()
    return l / batch_size


def smoothed_prior(p_adapt, n_classes):
    """ROID prior estimate (paper eq. 6): p_hat = mean prediction, gamma = max(1/N_b, 1/C) / max_c p_hat_c,
    p_bar = (p_hat + gamma) / (1 + gamma C). v11: p_hat is estimated on the ADAPTATION windows (N_b = their number),
    not on each evaluation batch, because evaluation batches are consecutive windows of the stream and would make the
    correction use future windows (non-causal)."""
    ph = p_adapt.mean(0)
    g = max(1.0 / len(p_adapt), 1.0 / n_classes) / ph.max()
    return (ph + g) / (1.0 + g * n_classes)


def prior_correct(p_eval, p_adapt):
    """Reweight evaluation probabilities by the smoothed prior (the paper reweights predictions; the official code
    multiplies logits, see 00_START_HERE_v11.md) and renormalise."""
    q = p_eval * smoothed_prior(p_adapt, p_eval.shape[1])[None, :]
    return (q / q.sum(1, keepdims=True)).astype(np.float32)

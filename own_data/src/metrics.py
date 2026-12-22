"""Classification metrics computed from integer confusion-matrix counts."""
import math
import numpy as np
from scipy.stats import binomtest


def confusion(y_true, y_pred, k):
    cm = np.zeros((k, k), np.int64)
    for t, p in zip(y_true, y_pred):
        cm[t, p] += 1
    return cm


def metrics_from_cm(cm):
    cm = np.asarray(cm, np.float64)
    n = cm.sum()
    tp = np.diag(cm)
    support = cm.sum(1)
    pred = cm.sum(0)
    recall = np.divide(tp, support, out=np.zeros_like(tp), where=support > 0)
    precision = np.divide(tp, pred, out=np.zeros_like(tp), where=pred > 0)
    f1 = np.divide(2 * precision * recall, precision + recall, out=np.zeros_like(tp), where=(precision + recall) > 0)
    acc = tp.sum() / n
    pe = (support * pred).sum() / n ** 2
    kappa = (acc - pe) / (1 - pe) if pe < 1 else 0.0
    lo, hi = wilson(tp.sum(), n)
    return {
        "n": int(n), "accuracy": float(acc), "acc_ci95": [lo, hi],
        "macro_precision": float(precision.mean()), "macro_recall": float(recall.mean()),
        "macro_f1": float(f1.mean()), "kappa": float(kappa),
        "per_class_recall": recall.tolist(), "per_class_precision": precision.tolist(), "per_class_f1": f1.tolist(),
    }


def wilson(k, n, z=1.959964):
    if n == 0:
        return [0.0, 0.0]
    p = k / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return [float(c - h), float(c + h)]


def mcnemar_exact(correct_a, correct_b):
    """Exact two-sided McNemar test on paired correctness vectors of the same test samples."""
    a = np.asarray(correct_a, bool); b = np.asarray(correct_b, bool)
    n01 = int(np.sum(a & ~b)); n10 = int(np.sum(~a & b))
    if n01 + n10 == 0:
        return {"a_only": n01, "b_only": n10, "p": 1.0}
    return {"a_only": n01, "b_only": n10, "p": float(binomtest(n01, n01 + n10, 0.5).pvalue)}

"""Deployment cost: parameters, FLOPs, network latency (GPU batch 1, CPU 1 and 4 threads), front-end preprocessing
time per window, and ACTS adaptation wall time from the finished runs. Writes <out>.

FLOPs: torch.utils.flop_counter counts matmul / convolution ops. Whether it sees the GRU depends on the platform
(fused cuDNN kernel vs decomposed CPU kernel), so the GRU is also computed analytically (2 FLOPs per multiply-
accumulate) and added only if the counter did not already count it.
"""
import argparse, glob, json, os, time
import numpy as np
import torch

from . import v5  # noqa: F401
from .data import Recordings, WindowDataset, eval_windows, NUM_CLASSES, STEP, W_DEFAULT
from .models import build_model


def gru_flops(model, T):
    if not hasattr(model, "gru"):
        return 0
    g, tot = model.gru, 0
    d = g.hidden_size
    for layer in range(g.num_layers):
        din = g.input_size if layer == 0 else d * (2 if g.bidirectional else 1)
        tot += 3 * (din * d + d * d) * T * (2 if g.bidirectional else 1)
    return 2 * tot


def time_it(fn, n, sync=False):
    for _ in range(max(3, n // 10)):
        fn()
    ts = []
    for _ in range(n):
        if sync:
            torch.cuda.synchronize()
        t = time.perf_counter(); fn()
        if sync:
            torch.cuda.synchronize()
        ts.append(time.perf_counter() - t)
    return float(np.median(ts) * 1000)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/recordings.npz")
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--out", default="results_v5/latency.json")
    a = ap.parse_args()
    rec = Recordings(a.data)
    items = eval_windows(rec, np.where(rec.group == 3)[0])[: a.n]
    res = {"window_frames": W_DEFAULT, "num_classes": NUM_CLASSES, "backbones": {}, "frontend_ms_per_window": {}}
    for ref in ("median", "anchor", "tdasc", "pca"):
        for mode in ("seq", "pts"):
            ds = WindowDataset(rec, mode, ref, items=items)
            t = time.perf_counter()
            for i in range(len(items)):
                ds[i]
            res["frontend_ms_per_window"][f"{ref}|{mode}"] = 1000 * (time.perf_counter() - t) / len(items)
    from torch.utils.flop_counter import FlopCounterMode
    for b in ("PN-GRU", "PCT-4D"):
        model, mode = build_model(b, NUM_CLASSES)
        model.eval()
        x = WindowDataset(rec, mode, "tdasc", items=items[:1])[0][0][None]
        r = {"params": int(sum(p.numel() for p in model.parameters())), "input_shape": list(x.shape)}
        fc = FlopCounterMode(display=False)
        with torch.no_grad(), fc:
            model(x)
        r["flops_counted"] = int(fc.get_total_flops())
        r["flops_gru_analytic"] = gru_flops(model, W_DEFAULT // STEP if mode == "seq" else 0)
        gru_counted = 0
        if hasattr(model, "gru"):                    # does the counter already see the GRU on this platform?
            fg = FlopCounterMode(display=False)
            with torch.no_grad(), fg:
                model.gru(torch.zeros(1, W_DEFAULT // STEP, model.gru.input_size))
            gru_counted = int(fg.get_total_flops())
        r["flops_gru_counted_by_counter"] = gru_counted
        r["flops_total"] = r["flops_counted"] + (r["flops_gru_analytic"] if gru_counted < 0.5 * r["flops_gru_analytic"] else 0)
        with torch.no_grad():
            for th in (1, 4):
                torch.set_num_threads(th)
                r[f"cpu_{th}thread_ms"] = time_it(lambda: model(x), 50)
            if torch.cuda.is_available():
                m, xg = model.cuda(), x.cuda()
                r["gpu_ms_batch1"] = time_it(lambda: m(xg), a.n, sync=True)
                r["gpu_name"] = torch.cuda.get_device_name(0)
        res["backbones"][b] = r
        print(b, r, flush=True)
    torch.set_num_threads(max(1, os.cpu_count() // 2))
    acts = [json.load(open(f)) for f in glob.glob("runs/main_acts/*/result.json")]
    if acts:
        res["acts_time_s"] = {b: {"median_time_s": float(np.median([x["time_s"] for x in acts if x["backbone"] == b])),
                                  "median_rounds": float(np.median([x["rounds"] for x in acts if x["backbone"] == b])),
                                  "note": "time_s covers 1 transductive + 2 inductive adaptations of the run (3 x rounds rounds)"}
                              for b in ("PN-GRU", "PCT-4D")}
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    json.dump(res, open(a.out, "w"), indent=1)
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()

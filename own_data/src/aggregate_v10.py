"""v10 analysis: multi-gesture streams. Reads runs_v10/<regime>/<method>/<backbone>__<ref>__o<f>__s<s>/ and the
streams files; writes results_v10/RESULTS_V10.md, results_v10/per_run_v10.csv and results_v10/units_v10.json.
Pure numpy / scipy (no torch). Usage (inside radar_gesture_v4):  python -m src.aggregate_v10

Window label = majority gesture of the window's frames (src/streams_v10.py). Primary metric: window accuracy over ALL
windows of the test-scene streams, inductive predictions, causal smoothing k = 5 (mean probability of the current and
the 4 previous windows of the same stream, across gesture switches, as in deployment). Unit = (test scene, seed):
mean over the 2 backbones x 2 references, 20 units.
Pre-registered (00_START_HERE_v10.md):
  P10-1 short regime: TC-SHOT is non-inferior to SHOT: lower end of the 95 % percentile bootstrap CI of the mean unit
        difference (10,000 resamples of the 20 units, RandomState(0)) > -1.0 pp.
  P10-2 long regime: TC-SHOT > SHOT: mean unit difference > 0 and two-sided Wilcoxon signed-rank p < 0.05.
Secondary (reported, not corrected): TC-SHOT vs NRC and vs source in both regimes; accuracy on windows that span a
switch / do not; command-level metrics (k = 5, a command after 3 identical consecutive smoothed predictions); flip rate
of the source predictions vs the TC-SHOT - SHOT gain (Spearman over the 80 runs); the transductive results.
"""
import csv, itertools, json, os
import numpy as np
from scipy.stats import wilcoxon, spearmanr

from .streams_v10 import Streams, causal_smooth, stream_decisions, W, STRIDE, FRAME_S

BACKBONES, REFS, SCENES, SEEDS = ["PN-GRU", "PCT-4D"], ["median", "tdasc"], [0, 1, 2, 3], [0, 1, 2, 3, 4]
METHODS = ["source", "shot", "nrc", "tcshot"]
REGIMES = ["short", "long"]
STREAM_FILE = "data/streams_v10_{}.npz"
NI_MARGIN = -1.0


def run_dir(regime, m, b, r, f, s):
    return f"runs_v10/{regime}/{m}/{b}__{r}__o{f}__s{s}"


def load_pred(regime, m, b, r, f, s, inductive=True):
    d = run_dir(regime, m, b, r, f, s)
    fn = "test_predictions.npz" if m == "source" else ("adapt_predictions_inductive.npz" if inductive else "adapt_predictions.npz")
    z = np.load(os.path.join(d, fn), allow_pickle=False)
    return z["prob"].astype(np.float64), z["rec"].astype(np.int64), z["start"].astype(np.int64)


def evaluate(P, rec, start, S, f):
    """All metrics of one run. Returns dict."""
    assert len(P) == len(rec) == len(start)
    assert np.all(S.group[np.unique(rec)] == f), "predictions are not on the streams of the test scene"
    assert set(np.unique(rec).tolist()) == set(np.flatnonzero(S.group == f).tolist()), "not all test streams present"
    out = {}
    y_all, mixed_all = np.zeros(len(P), np.int64), np.zeros(len(P), bool)
    for r in np.unique(rec):
        i = np.flatnonzero(rec == r)
        y_all[i], mixed_all[i] = S.window_labels(r, start[i])
    for k in (1, 5):
        pred = np.zeros(len(P), np.int64)
        hit, lat, n_iss, wrong_iss, wrong_t, steps = [], [], 0, 0, 0, 0
        for r in np.unique(rec):
            i = np.flatnonzero(rec == r); i = i[np.argsort(start[i], kind="stable")]
            Ps = causal_smooth(P, i, k); pr = Ps.argmax(1); pred[i] = pr
            dd = stream_decisions(pr, start[i] + W - 1, S, r)
            hit += dd["seg_hit"]; lat += dd["latency_s"]; n_iss += dd["n_issued"]; wrong_iss += dd["wrong_issued"]
            wrong_t += dd["wrong_time"]; steps += dd["n_steps"]
        ok = pred == y_all
        minutes = steps * STRIDE * FRAME_S / 60.0
        out[f"k{k}"] = {"acc": float(ok.mean()), "acc_pure": float(ok[~mixed_all].mean()),
                        "acc_mixed": float(ok[mixed_all].mean()) if mixed_all.any() else float("nan"),
                        "seg_recognized": float(np.mean(hit)), "latency_s": float(np.median(lat)) if lat else float("nan"),
                        "wrong_cmd_per_min": wrong_iss / minutes, "cmd_per_min": n_iss / minutes,
                        "wrong_time": wrong_t / steps}
    out["n_windows"], out["mixed_share"] = int(len(P)), float(mixed_all.mean())
    return out


def flip_rate(P, rec, start):
    pr = P.argmax(1); n = d = 0
    for r in np.unique(rec):
        i = np.flatnonzero(rec == r); i = i[np.argsort(start[i], kind="stable")]
        d += int(np.sum(pr[i][1:] != pr[i][:-1])); n += len(i) - 1
    return d / max(n, 1)


def boot_ci(x, n=10000, seed=0):
    rng = np.random.RandomState(seed)
    m = x[rng.randint(0, len(x), (n, len(x)))].mean(1)
    return float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def wil(x):
    return float(wilcoxon(x).pvalue) if np.any(x != 0) else float("nan")


def main():
    os.makedirs("results_v10", exist_ok=True)
    rows, R = [], {}
    for regime in REGIMES:
        S = Streams(STREAM_FILE.format(regime)); assert S.regime == regime
        for m, b, r, f, s in itertools.product(METHODS, BACKBONES, REFS, SCENES, SEEDS):
            P, rec, st = load_pred(regime, m, b, r, f, s)
            e = evaluate(P, rec, st, S, f)
            if m == "source":
                e["flip"] = flip_rate(P, rec, st)
            else:
                Pt, rt, stt = load_pred(regime, m, b, r, f, s, inductive=False)
                e["trans_k5_acc"] = evaluate(Pt, rt, stt, S, f)["k5"]["acc"]
            R[(regime, m, b, r, f, s)] = e
            rows.append({"regime": regime, "method": m, "backbone": b, "ref": r, "scene": f, "seed": s,
                         **{f"{kk}_{q}": v for kk in ("k1", "k5") for q, v in e[kk].items()},
                         "trans_k5_acc": e.get("trans_k5_acc", ""), "flip": e.get("flip", ""), "mixed_share": e["mixed_share"]})
    with open("results_v10/per_run_v10.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)

    def unit(regime, m, key, k="k5"):
        return np.array([np.nanmean([R[(regime, m, b, r, f, s)][k][key] if key != "trans" else R[(regime, m, b, r, f, s)]["trans_k5_acc"]
                                  for b in BACKBONES for r in REFS]) for f in SCENES for s in SEEDS])

    L = ["# v10 results: multi-gesture streams (own data, LOSO source models of v8, configurations selected in v8 / v9)", "",
         "Unit = (test scene, seed), mean over 2 backbones x 2 references (20 units). Inductive, causal smoothing k = 5 unless noted.", ""]
    J = {"units": {}}
    for regime in REGIMES:
        z = np.load(STREAM_FILE.format(regime), allow_pickle=False)
        segl = (z["seg_hi"] - z["seg_lo"] + 1) * FRAME_S
        L += [f"## Regime {regime}", "",
              f"{len(z['label'])} streams, {len(segl)} segments, segment length median {np.median(segl):.1f} s "
              f"(range {segl.min():.1f}-{segl.max():.1f} s); windows spanning a switch: "
              f"{100 * np.mean([R[(regime, 'source', b, r, f, s)]['mixed_share'] for b in BACKBONES for r in REFS for f in SCENES for s in SEEDS]):.2f} %", "",
              "| Method | Acc k=5 % | Acc k=1 % | Acc pure % | Acc spanning switch % | Segments recognized % | Latency s (median) | Wrong commands / min | Time with wrong command % | Transductive acc k=5 % |",
              "|---|---|---|---|---|---|---|---|---|---|"]
        for m in METHODS:
            u = lambda key, k="k5": 100 * unit(regime, m, key, k).mean()
            tr = f"{100 * unit(regime, m, 'trans').mean():.2f}" if m != "source" else "-"
            L.append(f"| {m} | {u('acc'):.2f} | {u('acc', 'k1'):.2f} | {u('acc_pure'):.2f} | {u('acc_mixed'):.2f} | {u('seg_recognized'):.2f} | "
                     f"{np.nanmean(unit(regime, m, 'latency_s')):.2f} | {unit(regime, m, 'wrong_cmd_per_min').mean():.3f} | {u('wrong_time'):.2f} | {tr} |")
        L.append("")
        L.append("Per configuration (Acc k=5 %, mean over 4 scenes x 5 seeds):")
        L.append("")
        L.append("| Backbone | Ref | " + " | ".join(METHODS) + " |"); L.append("|---|---|" + "---|" * len(METHODS))
        for b, r in itertools.product(BACKBONES, REFS):
            L.append(f"| {b} | {r} | " + " | ".join(f"{100 * np.mean([R[(regime, m, b, r, f, s)]['k5']['acc'] for f in SCENES for s in SEEDS]):.2f}" for m in METHODS) + " |")
        L.append("")
        L.append("Per test scene (Acc k=5 %, mean over 4 configurations x 5 seeds):")
        L.append("")
        L.append("| Scene | " + " | ".join(METHODS) + " |"); L.append("|---|" + "---|" * len(METHODS))
        for f in SCENES:
            L.append(f"| H{f + 1} | " + " | ".join(f"{100 * np.mean([R[(regime, m, b, r, f, s)]['k5']['acc'] for b in BACKBONES for r in REFS for s in SEEDS]):.2f}" for m in METHODS) + " |")
        L.append("")
        tc = unit(regime, "tcshot", "acc")
        for base in ("shot", "nrc", "source"):
            d = 100 * (tc - unit(regime, base, "acc")); lo, hi = boot_ci(d)
            J["units"][f"{regime}|tcshot-{base}|acc_k5"] = d.tolist()
            L.append(f"- TC-SHOT - {base}: {d.mean():+.2f} pp, 95% bootstrap CI [{lo:+.2f}, {hi:+.2f}], better in {int(np.sum(d > 0))}/20 units, "
                     f"Wilcoxon p = {wil(d):.3g}")
        for key, nm, sc in (("acc_mixed", "accuracy on windows spanning a switch", 100), ("seg_recognized", "segments recognized", 100),
                            ("wrong_cmd_per_min", "wrong commands per minute", 1), ("latency_s", "latency (s)", 1)):
            for base in ("shot", "nrc"):
                d = sc * (unit(regime, "tcshot", key) - unit(regime, base, key))
                L.append(f"- {nm}: TC-SHOT - {base} = {d.mean():+.3f}{' pp' if sc == 100 else ''} (p = {wil(d):.3g})")
        fl = np.array([R[(regime, "source", b, r, f, s)]["flip"] for b in BACKBONES for r in REFS for f in SCENES for s in SEEDS])
        g = np.array([R[(regime, "tcshot", b, r, f, s)]["k5"]["acc"] - R[(regime, "shot", b, r, f, s)]["k5"]["acc"]
                      for b in BACKBONES for r in REFS for f in SCENES for s in SEEDS])
        rho, p = spearmanr(fl, g)
        L.append(f"- flip rate of the source predictions (mean {100 * fl.mean():.2f} %) vs TC-SHOT - SHOT gain over 80 runs: Spearman rho = {rho:.3f} (p = {p:.3g})")
        L.append("")
    d1 = np.array(J["units"]["short|tcshot-shot|acc_k5"]); lo1, hi1 = boot_ci(d1)
    d2 = np.array(J["units"]["long|tcshot-shot|acc_k5"]); p2 = wil(d2)
    P1 = lo1 > NI_MARGIN; P2 = d2.mean() > 0 and p2 < 0.05
    L += ["## Pre-registered tests", "",
          f"- P10-1 (short, non-inferiority, margin {NI_MARGIN} pp): mean {d1.mean():+.2f} pp, 95% CI [{lo1:+.2f}, {hi1:+.2f}] -> {'SUPPORTED' if P1 else 'NOT SUPPORTED'}",
          f"- P10-2 (long, superiority): mean {d2.mean():+.2f} pp, Wilcoxon p = {p2:.3g} -> {'SUPPORTED' if P2 else 'NOT SUPPORTED'}", ""]
    J.update({"P10-1": {"mean": float(d1.mean()), "ci": [lo1, hi1], "supported": bool(P1)},
              "P10-2": {"mean": float(d2.mean()), "p": p2, "supported": bool(P2)}})
    open("results_v10/RESULTS_V10.md", "w", encoding="utf-8").write("\n".join(L) + "\n")
    json.dump(J, open("results_v10/units_v10.json", "w"), indent=1)
    print("\n".join(L))


if __name__ == "__main__":
    main()

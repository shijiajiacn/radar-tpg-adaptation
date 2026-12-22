"""Derived numbers for the v13 write-in: TC-SHOT - SHOT for PN-GRU with the fixed recipe (v8 part B runs, same pooling as
aggregate_v13: mean over pc_median / pc_tdasc per scene-seed unit), and the range factor equivalent to an SNR loss of D dB
for an unchanged target under the R^4 radar equation (10^(D/40)). Usage: python scripts/v13_derived.py > scripts/v13_derived.out"""
import numpy as np
R8 = "v8res/runs_v8"


def acc(p, k=5):
    z = np.load(p, allow_pickle=False); P, y, rec, st = z["prob"], z["y"], z["rec"], z["start"]; ok = 0
    for u in np.unique(rec):
        i = np.where(rec == u)[0]; i = i[np.argsort(st[i], kind="stable")]
        for j in range(len(i)):
            ok += int(P[i[max(0, j - k + 1):j + 1]].mean(0).argmax() == y[i[j]])
    return ok / len(y)


def pth(m, rep, f, s):
    return f"{R8}/b_src/{rep}__o{f}__s{s}/test_predictions.npz" if m == "source" else f"{R8}/b_adapt/{m}__{rep}__o{f}__s{s}/adapt_predictions_inductive.npz"


U = {m: np.array([np.mean([acc(pth(m, rep, f, s)) for rep in ("pc_median", "pc_tdasc")]) for f in range(4) for s in range(5)]) for m in ("source", "shot", "tcshot")}
print("PN-GRU fixed recipe (pc_median+pc_tdasc), % :", {m: round(100 * v.mean(), 2) for m, v in U.items()})
print("PN-GRU fixed recipe TC-SHOT - SHOT pp: %.2f" % (100 * (U["tcshot"] - U["shot"]).mean()))
for d in (2, 4, 6):
    print(f"SNR loss {d} dB -> range factor 10^(D/40) = {10 ** (d / 40):.3f} ({100 * (10 ** (d / 40) - 1):.1f}% more range)")

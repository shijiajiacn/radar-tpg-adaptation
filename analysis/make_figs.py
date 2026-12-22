"""Figures for paper_tits from the verified prediction streams (v8res, v9res, v9bres). Run from the repo root.
Fig. flip_gain:        flip rate of the source model vs TC-SHOT - SHOT gain; (a) 12 transfer pairs, (b) LOSO runs,
                       (c) Pantomime runs. Single hue (blue 450), Spearman rho in each panel.
Fig. transfer_heatmap: single-scene transfer accuracy, source / SHOT / TC-SHOT, PN-GRU, mean over both references and
                       3 seeds; sequential blue ramp, values printed in every cell."""
import itertools, json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from scipy.stats import spearmanr

V8, V9, PM9, PM9B = "v8res/runs_v8", "v9res/own/runs_v9", "v9res/pantomime/runs_v9", "v9bres/pantomime/runs_v9b"
BB, RF = ("PN-GRU", "PCT-4D"), ("median", "tdasc")
BLUE = "#257de0"; INK = "#191919"; INK2 = "#666666"; GRID = "#e7e7e7"; AXIS = "#c2c2c2"
RAMP = ["#cce3fd", "#b6d5f8", "#9dc8f7", "#84b9f3", "#6aabf1", "#519ced", "#338ced", "#257de0", "#2370cd", "#1b64be",
        "#1757ac", "#0f4a96", "#0e3d7e"]
plt.rcParams.update({"font.family": "serif", "font.size": 8, "axes.edgecolor": AXIS, "axes.labelcolor": INK2,
                     "xtick.color": INK2, "ytick.color": INK2, "axes.titlesize": 8, "axes.titlecolor": INK,
                     "pdf.fonttype": 42})


def load(p):
    z = np.load(p, allow_pickle=False); return z["prob"].astype(float), z["y"], z["rec"], z["start"]


def orders(rec, st):
    for r in np.unique(rec):
        i = np.where(rec == r)[0]; yield i[np.argsort(st[i], kind="stable")]


def sm_acc(p, k=5):
    P, y, rec, st = load(p); ok = 0
    for i in orders(rec, st):
        c = np.vstack([np.zeros((1, P.shape[1])), np.cumsum(P[i], 0)])
        ok += sum((c[j + 1] - c[max(0, j - k + 1)]).argmax() == y[i[j]] for j in range(len(i)))
    return ok / len(y)


def flip(p):
    P, y, rec, st = load(p); pr = P.argmax(1); f = n = 0
    for i in orders(rec, st):
        q = pr[i]; f += (q[1:] != q[:-1]).sum(); n += len(q) - 1
    return f / n


# ---------------------------------------------------------------- collect
E = {}
for r, i, j, s in itertools.product(RF, range(4), range(4), range(3)):
    if i == j: continue
    src = f"{V9}/e_src/PN-GRU__{r}__t{i}__o{j}__s{s}/test_predictions.npz"
    sh, tc = (f"{V9}/e_adapt/{m}__PN-GRU__{r}__t{i}__o{j}__s{s}/adapt_predictions_inductive.npz" for m in ("shot", "tcshot"))
    E[(r, i, j, s)] = dict(flip=flip(src), source=sm_acc(src), shot=sm_acc(sh), tcshot=sm_acc(tc))
L8 = []
for b, r, f, s in itertools.product(BB, RF, range(4), range(5)):
    src = f"{V8}/a_main_src/{b}__{r}__o{f}__s{s}/test_predictions.npz"
    g = sm_acc(f"{V8}/a_main_tta/tcshot__{b}__{r}__o{f}__s{s}/adapt_predictions_inductive.npz") - \
        sm_acc(f"{V8}/a_main_tta/shot__{b}__{r}__o{f}__s{s}/adapt_predictions_inductive.npz")
    L8.append((flip(src), g, f))
LP = []
for b, f, s in itertools.product(BB, range(4), range(5)):
    base = PM9 if f < 2 else PM9B
    src = f"{base}/f_main_src/{b}__median__o{f}__s{s}/test_predictions.npz"
    g = sm_acc(f"{base}/f_main/tcshot__{b}__median__o{f}__s{s}/adapt_predictions_inductive.npz") - \
        sm_acc(f"{base}/f_main/shot__{b}__median__o{f}__s{s}/adapt_predictions_inductive.npz")
    LP.append((flip(src), g, f))
pairs = [(i, j) for i in range(4) for j in range(4) if i != j]
PF = np.array([np.mean([E[(r, i, j, s)]["flip"] for r in RF for s in range(3)]) for i, j in pairs])
PG = np.array([np.mean([E[(r, i, j, s)]["tcshot"] - E[(r, i, j, s)]["shot"] for r in RF for s in range(3)]) for i, j in pairs])
json.dump(dict(pairs=[f"H{i+1}->H{j+1}" for i, j in pairs], flip=PF.tolist(), gain=PG.tolist()),
          open("paper_tits/figures/flip_gain_pairs.json", "w"), indent=1)


# ---------------------------------------------------------------- figure 1: flip rate vs gain
def style(ax):
    ax.grid(True, color=GRID, lw=0.5); ax.set_axisbelow(True)
    for sp in ("top", "right"): ax.spines[sp].set_visible(False)
    ax.axhline(0, color=AXIS, lw=0.8, zorder=1)


fig, axs = plt.subplots(1, 3, figsize=(7.16, 2.35), gridspec_kw=dict(width_ratios=[1.25, 1, 1]))
ax = axs[0]; style(ax)
ax.scatter(100 * PF, 100 * PG, s=28, color=BLUE, edgecolor="white", linewidth=1.0, zorder=3)
for (i, j), x, y in zip(pairs, PF, PG):
    if j == 3 or y > 2.5 or y < 0:
        ax.annotate(f"H{i+1}$\\to$H{j+1}", (100 * x, 100 * y), xytext=(4, -3) if j == 3 else (5, -9), textcoords="offset points",
                    fontsize=6.5, color=INK2)
rho, p = spearmanr(PF, PG)
ax.set_title(f"(a) Single-scene transfer, 12 pairs\n$\\rho$ = {rho:.2f}, p = {p:.3f}", loc="left")
ax.set_xlabel("Source flip rate (%)"); ax.set_ylabel("TC-SHOT $-$ SHOT (pp)")
for ax, L, title in ((axs[1], L8, "(b) Leave-one-scene-out, 80 runs"), (axs[2], LP, "(c) Pantomime, 40 runs")):
    style(ax); a = np.array(L)
    ax.scatter(100 * a[:, 0], 100 * a[:, 1], s=12, color=BLUE, alpha=0.75, edgecolor="white", linewidth=0.6, zorder=3)
    rho, p = spearmanr(a[:, 0], a[:, 1])
    ps = f"{p:.1e}".replace("e-0", "e-").split("e"); ps = f"{ps[0]}$\\times10^{{{ps[1]}}}$"
    ax.set_title(f"{title}\n$\\rho$ = {rho:.2f}, p = {ps}", loc="left")
    ax.set_xlabel("Source flip rate (%)")
fig.tight_layout(w_pad=1.2)
fig.savefig("paper_tits/figures/flip_gain.pdf"); fig.savefig("paper_tits/figures/flip_gain.png", dpi=200)

# ---------------------------------------------------------------- figure 2: transfer heatmaps
cmap = LinearSegmentedColormap.from_list("blue", RAMP)
fig, axs = plt.subplots(1, 3, figsize=(7.16, 2.45))
for ax, (m, name) in zip(axs, (("source", "Source"), ("shot", "SHOT"), ("tcshot", "TC-SHOT"))):
    M = np.full((4, 4), np.nan)
    for i, j in pairs:
        M[i, j] = 100 * np.mean([E[(r, i, j, s)][m] for r in RF for s in range(3)])
    im = ax.imshow(M, cmap=cmap, vmin=30, vmax=100)
    for i, j in pairs:
        v = M[i, j]; ax.text(j, i, f"{v:.1f}", ha="center", va="center", fontsize=7.5, color="white" if v >= 70 else INK)
    for d in range(4):
        ax.text(d, d, "–", ha="center", va="center", color=INK2)
    mean = np.nanmean(M)
    ax.set_title(f"{name} (mean {mean:.1f}%)", loc="left")
    ax.set_xticks(range(4)); ax.set_yticks(range(4))
    ax.set_xticklabels([f"H{k+1}" for k in range(4)]); ax.set_yticklabels([f"H{k+1}" for k in range(4)])
    ax.set_xlabel("Test scene"); ax.tick_params(length=0)
    for sp in ax.spines.values(): sp.set_visible(False)
    ax.set_xticks(np.arange(-.5, 4), minor=True); ax.set_yticks(np.arange(-.5, 4), minor=True)
    ax.grid(which="minor", color="white", lw=2); ax.tick_params(which="minor", length=0)
axs[0].set_ylabel("Training scene")
cb = fig.colorbar(im, ax=axs, fraction=0.02, pad=0.02); cb.set_label("Accuracy (%)", color=INK2); cb.outline.set_visible(False)
fig.savefig("paper_tits/figures/transfer_heatmap.pdf", bbox_inches="tight"); fig.savefig("paper_tits/figures/transfer_heatmap.png", dpi=200, bbox_inches="tight")
print("pair-level rho", round(spearmanr(PF, PG)[0], 3), "| transfer means (source, shot, tcshot):",
      [round(100 * np.mean([E[(r, i, j, s)][m] for (i, j) in pairs for r in RF for s in range(3)]), 2) for m in ("source", "shot", "tcshot")])

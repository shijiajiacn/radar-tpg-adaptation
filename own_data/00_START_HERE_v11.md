# v11: ROID (WACV 2024) as an additional recent baseline (supplementary experiment for the T-ITS paper)

## Why

The newest comparison method in the paper is SAR (ICLR 2023). Reviewers of T-ITS will ask for a 2024 method. v11 adds
**ROID**: Marsden, Döbler and Yang, "Universal Test-time Adaptation through Weight Ensembling, Diversity Weighting,
and Prior Correction", WACV 2024, pp. 2543-2553, doi 10.1109/WACV57701.2024.00254. Its official code is
`mariodoebler/test-time-adaptation` (classification/methods/roid.py). ROID needs no source data and no
image-specific component except the augmented view of its consistency loss, so it applies to radar point clouds.

ROID runs on **the same source models, windows, nested selection and inductive protocol** as every other method in
the paper: the 80 v8 final source models on our data, and the v9 / v9b Pantomime models.

## The method as implemented (`src/roid_v11.py`, `src/roid_core_v11.py`)

Per batch of 32 shuffled adaptation windows, following the official code and its default configuration:
- **Weights** (no gradient):
  - `w_div = minmax(1 - cos(p_i, pbar))` and `w_cert = minmax(-H(p_i))`;
  - `w = exp(w_div * w_cert / tau)` with `tau = 1/3`;
  - windows with `w_div < mean(w_div)` are dropped (weight 0);
  - `pbar <- 0.9 pbar + 0.1 mean(p)`, starting from uniform and updated after the weights.
- **Loss**: `[sum_kept w * SLR + sum_kept w * SCE(aug view, clean view)] / 32`.
  - SLR is the soft likelihood ratio, `-sum_c p_c log(p_c / (1 - p_c))`, with p clipped at 0.99.
  - SCE is the symmetric cross-entropy (a = 0.5), with the gradient flowing through both views.
- **Parameters**: the affine parameters of the normalisation layers, i.e. LayerNorm for PN-GRU and BatchNorm for
  PCT-4D (BatchNorm uses target batch statistics during adaptation). The same parameters as TENT and SAR in the paper.
  Optimiser: Adam, betas (0.9, 0.999), weight decay 0.
- **Weight ensembling**: after every step, `theta <- 0.99 theta + 0.01 theta_source`.
- **Prior correction** (paper eq. 6): the evaluation probabilities are multiplied by the smoothed prior and renormalised.

Radar-specific choices (fixed now, before any run):
1. **Augmented view.** The source-training augmentation of `WindowDataset` with `aug='base'`: 10 % point dropout,
   scale U(0.9, 1.1) and jitter. It replaces ROID's image colour, affine and flip transforms. The random state is
   `(seed, round, window index)`, so the view is reproducible.
2. **Adapt-once protocol, as for all methods.** One round is one epoch over the adaptation windows; rounds 1-3 are
   candidates. Evaluation uses the frozen adapted model (BatchNorm running statistics, as TENT and SAR here).
3. **Prior estimate.** The prior is estimated from the adapted model's predictions on the **adaptation windows**, not
   on each evaluation batch. Evaluation batches are consecutive windows of one stream, so a per-batch prior would use
   future windows (non-causal) and act as a hidden temporal smoother. The paper reweights predictions
   (probabilities); the official code multiplies logits. We follow the paper. Predictions without prior correction
   are saved as well (`*_nopc.npz`) for a secondary analysis.
4. **Edge cases.** A constant batch gives zero min-max weights instead of NaN. A batch with fewer than 2 kept windows
   skips the consistency term, because BatchNorm cannot run on one sample in train mode. Such batches are counted in
   `result.json` (`n_consistency_skipped`).

Grid for nested selection: lr in {2.5e-4, 1e-3} × rounds {1, 2, 3}, plus "no adaptation". This is the size of the
grids of the other baselines; 1e-3 is ROID's default. The selection rule is exactly that of v8 part A and v9 part D:
mean transductive accuracy, with prior correction, on the 3 inner validation scenes, which are treated as unlabelled
targets. On ties the first candidate wins.

## Pre-registered evaluation (fixed before any v11 run)

Metric: inductive window accuracy with causal smoothing k = 5 (mean probability of the current and the 4 previous
windows of the same recording), the unit of the paper.

| ID | Data | Test | Decision |
|---|---|---|---|
| P11 | own data, LOSO | TC-SHOT (v8 runs) − ROID (with prior correction); unit = (test scene, seed), mean over 2 backbones × 2 references → 20 paired values | two-sided Wilcoxon signed-rank: BETTER if mean > 0 and p < 0.05; WORSE if mean < 0 and p < 0.05; otherwise NO SIGNIFICANT DIFFERENCE |

Expected direction: BETTER. The other methods that update only normalisation parameters (TENT, SAR) are clearly below
TC-SHOT on our data. The test is two-sided, and every outcome goes into the paper.

Secondary (reported without correction):
- Own data: ROID − source, − SHOT, − SAR, − NRC; ROID with vs without prior correction; TC-SHOT − ROID without prior
  correction; per-configuration and per-scene tables; worst scene; selected configurations.
- Pantomime (4 environments × 5 seeds, mean over 2 backbones; office / open with the v9 models, industrial /
  restaurant with the subject-disjoint v9b models): TC-SHOT − ROID, ROID − source, ROID − SHOT, ROID − SAR, prior
  correction on vs off.

## Install and run (inside radar_gesture_v4, next to run_v8.py / run_v9.py / run_v9b.py)

Copy `run_v11.py`, `00_START_HERE_v11.md`, `src/*.py` and `tools/*.py` from this overlay into the package, keeping the
folders. No existing file is overwritten: every v11 file is new. The check stage copies the three engine files
(`src/roid_core_v11.py`, `src/roid_v11.py`, `src/roid_v11b.py`) into `../radar_gesture_pantomime/src/`.

```
python run_v11.py --stage check      # files, data sha256 (own + Pantomime), v8 / v9 / v9b checkpoints and reference runs
python run_v11.py --stage unit       # torch implementation = numpy reference, parameter sets, augmented view (own + Pantomime)
python run_v11.py --stage smoke      # 2 own-data and 2 Pantomime runs, 1 round, verified against the reference windows
python run_v11.py --stage all --jobs 3
python run_v11.py --stage pack       # -> v11_results.zip
```

| Stage | Expected | Jobs |
|---|---|---|
| check | `CHECK V11 PASSED` (prints MD5 of the v11 files) | - |
| unit | `UNIT CHECK V11 PASSED` and `UNIT CHECK V11 PASSED (Pantomime)` | - |
| smoke | 4 lines "windows ... identical to the reference", then `SMOKE TEST V11 PASSED` | 4 |
| r_select | own-data selection; `results_v11/selection_roid.json` | 96 |
| r_main | `80 adapted, 0 'no adaptation' ...` (any split of the 80 is possible) | 80 |
| pm_select | Pantomime selection; `results_v11/selection_roid_pm.json` | 48 |
| pm_main | `40 adapted, ...` | 40 |
| analysis | `results_v11/RESULTS_V11.md`, `per_run_v11.csv`, `units_v11.json` | - |

Estimated time on the RTX 3090 with `--jobs 3`: 1-2 h.

## Rules

- Do not change the method, constants, grid, selection rule, smoothing or evaluation. Do not touch `runs_v8/`,
  `runs_v9/`, `runs_v9b/`, `results_v8/`, `results_v9/` or `results_v9b/`.
- If a stage fails, fix only what is needed to run it. Record every change in `CHANGES_v11.md` (file, reason, diff),
  together with the MD5 lines printed by the check stage and the console output of check, unit and smoke. Do not
  rerun or hand-pick runs.
- Return `v11_results.zip` via the transfer folder. If it is larger than 8 MiB, split it into 8 MiB parts and include
  `SHA256SUMS`.

# v14: confirmation on recordings never used in development

Written and pre-registered on 2026-12-21, before any v14 run. Executor: the RTX 3090 machine (WSL). Read the whole
file first.

## 1. Purpose

TCG-Radar-v1.0 (handoff of 2026-12-21) added 147 recordings to the 523 used in the paper:

- GR: 48 recordings, 16 in each of H2, H3 and H4, 2 per class;
- ZHJ: 99 recordings, all in H4, with no "pull over" and no "slow down".

None of them was used in any development, selection or tuning step. v14 asks whether the paper's main findings carry
over to them **without any new training or selection**:

- the 80 final v8 source models are reused as they are;
- SHOT and TC-SHOT use the configurations already selected in v8 for the same cell.

Each target set is adapted from the v8 model whose held-out scene is the set's scene. The target scene and the target
recordings are therefore both unseen by the model.

| Target set | Recordings | Scene | v8 source models (outer) |
|---|---|---|---|
| gr_h2 | 16 | H2 | o1 |
| gr_h3 | 16 | H3 | o2 |
| gr_h4 | 16 | H4 | o3 |
| zhj_h4 | 99 | H4 | o3 |

The protocol is otherwise the v8 protocol:

- 4-s windows (100 frames), stride 25 frames;
- inductive halves;
- causal smoothing k = 5;
- 2 backbones (PN-GRU, PCT-4D) × 2 front ends (median, T-DASC) × 5 seeds.

## 2. Pre-registered tests (do not change)

**Unit.** Inductive window accuracy with k = 5, averaged over the 4 cells, one value per (target set, seed). That gives
4 × 5 = 20 paired values. Tests are two-sided Wilcoxon signed-rank tests.

**Verdicts for N1 and N2:**

- BETTER: mean > 0 and p < 0.05.
- WORSE: mean < 0 and p < 0.05.
- Otherwise: NO SIGNIFICANT DIFFERENCE.

| Test | Comparison | Correction |
|---|---|---|
| **N1** | TC-SHOT − SHOT | Holm over N1, N2 |
| **N2** | TC-SHOT − source | Holm over N1, N2 |
| **N3** | Out-of-sample flip-rate diagnostic: Spearman ρ between the flip rate of the source predictions and the TC-SHOT − SHOT gain, over the 80 runs (4 sets × 4 cells × 5 seeds) | none |

**Verdicts for N3:**

- SUPPORTED: ρ > 0 and p < 0.05.
- CONTRADICTED: ρ < 0 and p < 0.05.
- Otherwise: NOT SUPPORTED.

**Secondary, descriptive only:**

- results per target set and per source (GR, ZHJ);
- results per cell;
- k = 1;
- A-grade recordings only;
- SHOT − source;
- the v8 results on the original recordings of H2–H4, for context.

Every result is reported, whatever its direction. Nothing is re-run to change an outcome. If a run fails, re-run it
unchanged and log it.

## 3. Installation

1. Unzip `v14_overlay.zip` into the own-data package `/home/jt/projects/deep-learning/radar_gesture_v4`, next to
   `run_v8.py`. It only adds these files:
   - `run_v14.py`;
   - `00_START_HERE_v14.md`;
   - `src/v14.py`, `src/tta_v14.py`, `src/tcshot_v14.py`, `src/srcpred_v14.py`, `src/aggregate_v14.py`;
   - `tools/unit_check_v14.py`.
2. Record the MD5 of these files (the `check` stage prints them).
3. Do not touch anything else. Do not modify any file under `/mnt/f/Ours/TCG-Radar-v1.0`; it is only read.
4. If `recordings_670.npz` is elsewhere, pass `--tcg <path>` to `check` and `prep`.

## 4. Commands

Run these in tmux, from the package root, with `PY=/home/jt/projects/deep-learning/.venv/bin/python`.

| # | Command | What it does | Time |
|---|---|---|---|
| 1 | `$PY run_v14.py --stage check` | Checks files, the 60 v8 source models (o1–o3), the `recordings_v5.npz` hash and the TCG path | < 1 min |
| 2 | `$PY run_v14.py --stage prep` | Checks the `recordings_670.npz` sha256 (`4ed17d65…8d3c`); checks that its first 523 rows equal `recordings_v5.npz` (points, labels, scenes, class names); writes `data/recordings_v14_{gr_h2,gr_h3,gr_h4,zhj_h4}.npz` and `results_v14/prep.json` | ≈ 1 min |
| 3 | `$PY run_v14.py --stage unit` | Checks the target files (counts, scenes, none in `recordings_v5.npz`) and the `--target` patch; a scene mismatch must be refused | ≈ 1 min |
| 4 | `$PY run_v14.py --stage smoke --jobs 3` | Runs source predictions, SHOT and TC-SHOT (1 round) on gr_h2 with one real model, then deletes the smoke output | ≈ 2 min |
| 5 | `$PY run_v14.py --stage all --jobs 3` | `n_src` (80 source-prediction runs), `n_adapt` (160 adaptation runs, or the stored source predictions where v8 selected no adaptation) and `analysis` | ≈ 1–2 h |
| 6 | `$PY run_v14.py --stage pack` | Writes `v14_results.zip` (no data, no checkpoints) | < 1 min |

**Stop and report if any of these fails:**

- `check`, `prep`, `unit` or `smoke`;
- the counts are not 16 / 16 / 16 / 99;
- the hash differs.

Do not work around a failure by editing the code.

## 5. Return (to the transfer folder 中转)

1. `v14_results.zip`. If it is larger than about 90 MB, split it into 8 MiB parts and add the SHA-256 of every part.
2. A separate copy of `results_v14/RESULTS_V14.md`.
3. `CHANGES_v14.md`, containing:
   - the environment (GPU, driver, CUDA, PyTorch, Python);
   - the MD5 list;
   - the output of `prep`, `unit` and `smoke`;
   - the exact commands;
   - the elapsed time per stage (`results_v14/stages.log`);
   - the `--jobs` value used;
   - every failure and re-run;
   - every code change (or "none").

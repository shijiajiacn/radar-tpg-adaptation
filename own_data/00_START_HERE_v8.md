# v8 experiment package: read this first

**Purpose.** v8 produces the final numbers for the T-ITS paper. All runs use the rebuilt dataset `recordings_v5.npz`, which has:
- 523 recordings, 8 gestures × 4 scenes, all cells filled;
- byte-identical duplicates removed;
- no missing velocities and no truncated recordings;
- every recording traceable to its raw ADC file.

v8 has three parts. Every primary comparison is pre-registered in `src/aggregate_v8.py`.

| Part | What | Runs |
|---|---|---|
| **A** | Final pipeline on v5 data: nested source selection (median / T-DASC × PN-GRU / PCT-4D), final source models (4 held-out scenes × 5 seeds), nested selection + final runs of AdaBN, TENT, SHOT, TC-SHOT and both TC-SHOT ablations | ≈ 1,400 |
| **B** | Representation study: point cloud (PN-GRU, median / T-DASC), range–Doppler (RD-GRU), range–azimuth (RA-GRU), fusion of points and RD (Fuse-GRU). One fixed training recipe for all, then SHOT and TC-SHOT with one fixed configuration | 300 |
| **C** | Calibration budget: adapt once on the first 1 / 2 / 5 / 10 min of the new scene, evaluate on the rest | 80 |

## 0. Hard rules

1. **Install the overlay into the own-data package** `radar_gesture_v4`, which already holds the v5 / v6 / v7 overlays and the v6 dtype fix. None of the v8 files exists there yet.
   - Before copying, record the MD5 of every existing `.py` file in `CHANGES_v8.md`.
   - Do not overwrite any existing file.
   - Never modify `runs/`, `runs_v5/`, `runs_v6/`, `runs_v7/` or `data/recordings.npz`.
2. **Use only `data/recordings_v5.npz`.** It is a copy of `rebuild_v5_out/recordings_v5.npz`. The `check` stage verifies its SHA-256 (`c01057a2…93ef9`). Load it with `allow_pickle=False` only.
3. **Do not change anything that defines the experiment:**
   - the grids, rounds, fixed configurations, seeds or splits;
   - the window sampling;
   - the pre-registered comparisons.

   If a code fix is needed, make it before the formal runs and record it in `CHANGES_v8.md`: what was changed, why, and the failing log. A fix found after formal runs have started must be reported, and the affected runs must be re-run from scratch.
4. **The test scene is never touched during selection.** Inner selection uses the other three scenes only; the code asserts this. Target labels are read only to report accuracy.
5. **Do not ship checkpoints.** The `pack` stage excludes `best.pt`.

## 1. Install

```bash
cd /home/jt/projects/deep-learning/radar_gesture_v4
md5sum src/*.py run_*.py > ../md5_before_v8.txt
unzip -n ../v8_overlay.zip -d /tmp/v8 && cp -n -r /tmp/v8/v8_overlay/* .      # -n: never overwrite
cp ../rebuild_v5_out/recordings_v5.npz data/recordings_v5.npz
```

Files added:
- `run_v8.py`
- `src/v8.py`
- `src/train_v8.py`, `src/tta_v8.py`, `src/tcshot_v8.py`
- `src/calib_v8.py`
- `src/aggregate_v8.py`
- `tools/unit_check_v8.py`

## 2. Stages (run in this order; every stage is resumable)

| # | Command | What it does | Estimated time |
|---|---|---|---|
| 1 | `python run_v8.py --stage check` | Required files, data SHA-256, CUDA | seconds |
| 2 | `python run_v8.py --stage prep_cube --cube-src ../rebuild_v5_out/cube` | Packs the per-file radar cubes into `data/cube_v8/` (`rd.npy`, `ra.npy` as float16 memmaps, plus `index.npz`). Needs about 4 GB of disk. | 10–20 min |
| 3 | `python run_v8.py --stage unit` | CPU checks. Must print `UNIT CHECK V8 PASSED` (see below). | 1–3 min |
| 4 | `python run_v8.py --stage smoke --jobs 3` | One tiny run of every code path; must print `SMOKE TEST V8 PASSED` | 10–20 min |
| 5 | `python run_v8.py --stage a_select_src --jobs 3` | 192 short source runs (nested selection) | several h |
| 6 | `python run_v8.py --stage a_main_src --jobs 3` | 80 final source models, with tilt and early-recognition evaluation | several h |
| 7 | `python run_v8.py --stage a_select_tta --jobs 3` | 696 adaptation runs on the inner scenes | 1–3 h |
| 8 | `python run_v8.py --stage a_main_tta --jobs 3` | ≈ 440 final adaptation runs, transductive + inductive | 1–3 h |
| 9 | `python run_v8.py --stage b_src --jobs 3` | 100 source models (5 representations × 4 × 5) | several h |
| 10 | `python run_v8.py --stage b_adapt --jobs 3` | 200 runs: SHOT and TC-SHOT with fixed configurations | 1–2 h |
| 11 | `python run_v8.py --stage c_calib --jobs 3` | 80 calibration-budget runs | 1 h |
| 12 | `python run_v8.py --stage analysis` | Writes `results_v8/RESULTS_V8.md` and `tables_v8.csv` | minutes |
| 13 | `python run_v8.py --stage pack` | Writes `v8_results.zip` | minutes |

**What the unit check covers:**
- the cube index matches every recording;
- evaluation windows are identical across all representations;
- the point part of the fusion input equals the PN-GRU input exactly;
- shapes, standardisation and finiteness;
- model forward passes;
- calibration prefixes.

**Running the stages.** Stages 5–12 can be run in one go with `--stage all`. Use `--jobs 3`, as in v6 and v7. If GPU memory allows, 4 is fine; report what you used. The estimated times are rough, so please record the actual elapsed time of every stage. Point the cube location with `V8_CUBE` only if `data/cube_v8` cannot be used, and record it.

## 3. Design notes (fixed, do not tune)

- **Window and evaluation.**
  - Window: W = 100 frames (4 s).
  - Evaluation windows: stride 25, the same items for every representation.
  - Inductive protocol: recordings alternate into halves A and B.
  - Smoothing: causal, k = 5.
- **Selection rules (Part A).** Same as v4–v6:
  - source: mean inner-validation accuracy over the 3 non-test scenes;
  - adaptation: mean transductive accuracy on the 3 inner scenes treated as unlabelled, with "no adaptation" as a candidate.
- **Part B.**
  - Every representation uses the same training recipe: lr 1e-3, wd 0.05, 60 epochs, augmentation `base`, v0 0.15, horizon 400.
  - Fixed adaptation configurations, the ones most often selected for PN-GRU in v5 / v6:
    - SHOT: lr 3e-4, 3 rounds;
    - TC-SHOT: h = 2, filter on, lr 3e-4, 3 rounds.
  - Cube windows: 2 × 50 frames averaged in pairs to 50 steps, then standardised per window.
  - Training augmentation for the cube representations: random window position / length plus 10% random step masking.
- **Part C.**
  - Source models: the Part-A final T-DASC models of both backbones.
  - Stream order of the test scene: `RandomState(1000 + seed)`.
  - Prefix = shortest set of recordings reaching T minutes.
  - Evaluation set = the recordings after the 10-min prefix, the same for every T.
  - Adaptation configurations: the same fixed ones as Part B.

## 4. Return

Put the following into the transfer folder (中转):
1. `v8_results.zip`. If it is larger than about 90 MB, split it into 8 MiB parts as before and add the SHA-256 of every part.
2. A separate copy of `results_v8/RESULTS_V8.md`.
3. `CHANGES_v8.md`, which must contain:
   - environment (GPU, driver, CUDA, PyTorch, Python);
   - MD5 list before installation;
   - unit-check and smoke-test output;
   - the exact commands;
   - elapsed time per stage;
   - `--jobs` used;
   - every failure and re-run (keep failed logs);
   - every code change (or "none").

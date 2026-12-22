# START HERE — handoff to the agent that runs this package (v5: baselines and robustness for the T-ITS revision)

This file is the complete briefing. The sender will add nothing. Read it fully, then execute everything end to end on
the same RTX 3090 server. Contact the user only if you are truly blocked (see section 7).

---------------------------------------------------------------------------------------------------------------------
## 1. What this is

You already ran two packages on this server and their folders (with all checkpoints) must still be there:
- `radar_gesture_v4` — own traffic-police gesture data (8 classes, 4 sessions); pipeline T-DASC → network → ACTS.
- `radar_gesture_mmfi_b` — MM-Fi external validation (13 actions, 4 environments).

v5 answers the four questions reviewers will ask, using the FINISHED source models (no retraining of them):
1. **Is ACTS better than standard test-time adaptation?** Baselines on exactly the same source models, target windows
   and nested protocol: TENT, SHOT, AdaBN (PCT-4D only; PN-GRU has no BatchNorm), plain pseudo-labelling (ACTS without
   its temporal / class-balance / anchor components), and ACTS without source replay (source-free). Both datasets.
2. **Does the Doppler anchor beat simple alignment under mounting shift?** New front-end baselines on own data:
   PCA canonicalisation (`pca`) and median centring with strong tilt augmentation (`median-tilt20`), plus a
   systematic mounting-shift grid (elevation −20…20°, azimuth −15/0/15°) for median, median-tilt20, pca, per-window
   anchor and T-DASC.
3. **What happens on a moving vehicle?** Doppler simulation of ego-motion (0.5 / 1 / 2 m/s) with and without
   ego-speed compensation (speed error 0 / 0.1 / 0.3 m/s). Own data, evaluation only.
4. **Deployment cost:** parameters, FLOPs, latency (GPU batch 1, CPU 1 / 4 threads), front-end time, ACTS time.

The v5 files are an OVERLAY: they are copied into both package folders and only ADD files (`run_v5.py`,
`src/v5.py`, `src/train_v5.py`, `src/adapt_v5.py`, `src/tta.py`, `src/robust_eval.py`, `src/latency.py`,
`src/aggregate_v5.py`, `tools/unit_check_v5.py`). No existing file is modified. New runs go to `runs_v5/`, new
results to `results_v5/`. Existing `runs/` and `results/` are only READ.

---------------------------------------------------------------------------------------------------------------------
## 2. Integrity rules (non-negotiable)

1. Never edit, hand-round, re-select, cherry-pick or delete results (old or new). Every number must come from the
   scripts. Never modify or delete anything in the existing `runs/` or `results/` folders.
2. Do not change any hyperparameter, grid, seed, fold, epoch count, condition list or model code — not to help any
   method (ours or a baseline) and not to "fix" a disappointing result. All choices are made by nested selection.
3. If something crashes, fix ONLY the bug (environment, import, dtype, device, out-of-memory, path). Record every change
   in `CHANGES_v5.md` (file, change, reason, affected runs). If a fix changes what a model computes, delete the affected
   `runs_v5` folders and re-run them.
4. A baseline beating ACTS, or PCA / augmentation matching T-DASC, is a valid result. Report it as it is.
5. Report every failed, skipped or re-run job explicitly.

---------------------------------------------------------------------------------------------------------------------
## 3. Install the overlay

```bash
unzip v5_overlay.zip                                   # -> v5_overlay/
cp -r v5_overlay/run_v5.py v5_overlay/src v5_overlay/tools <path>/radar_gesture_v4/
cp -r v5_overlay/run_v5.py v5_overlay/src v5_overlay/tools <path>/radar_gesture_mmfi_b/
```
`cp -r src` merges: the overlay contains no file name that already exists in the packages, so nothing is replaced.
Before copying, record `md5sum src/*.py` in each package into `CHANGES_v5.md`; after copying, confirm that the
md5 of every pre-existing file is unchanged. Use the same Python environment as before. Use tmux/screen.

---------------------------------------------------------------------------------------------------------------------
## 4. Run — own data first (`cd <path>/radar_gesture_v4`)

| # | Command | What it does | Runs | Rough time |
|---|---|---|---|---|
| 1 | `python run_v5.py --stage check` | all needed checkpoints present; must print `CHECK PASSED` | — | seconds |
| 2 | `python run_v5.py --stage smoke --jobs 4` | tiny end-to-end test incl. unit checks; must print `SMOKE TEST PASSED` | ~40 tiny | 10–20 min |
| 3 | `python run_v5.py --stage select_tta --jobs 4` | nested selection of the 5 baselines | 792 | 2–4 h |
| 4 | `python run_v5.py --stage main_tta --jobs 3` | baselines on the 80 final source models | ≤ 360 | 3–5 h |
| 5 | `python run_v5.py --stage select_pca --jobs 4` | nested selection (aug) for the PCA front end | 48 | 0.5–1 h |
| 6 | `python run_v5.py --stage main_pca --jobs 3` | final PCA + median-tilt20 source models | 80 | 4–6 h |
| 7 | `python run_v5.py --stage robust --jobs 3` | mounting grid (200 models) + ego-motion (120 models) | 320 evals | 2–4 h |
| 8 | `python run_v5.py --stage latency` | deployment cost → `results_v5/latency.json` | — | 5 min |
| 9 | `python run_v5.py --stage analysis` | → `results_v5/RESULTS_V5.md`, `results_v5/tables_v5.csv` | — | 5 min |

## 5. Then MM-Fi (`cd <path>/radar_gesture_mmfi_b`)

| # | Command | Runs | Rough time |
|---|---|---|---|
| 1 | `python run_v5.py --stage check` | — | seconds |
| 2 | `python run_v5.py --stage smoke --jobs 4` | ~20 tiny | 5–10 min |
| 3 | `python run_v5.py --stage select_tta --jobs 4` | 792 | 1.5–3 h |
| 4 | `python run_v5.py --stage main_tta --jobs 3` | ≤ 360 | 2–4 h |
| 5 | `python run_v5.py --stage analysis` | — | 2 min |
(`select_pca`, `main_pca`, `robust`, `latency` are own-data only and refuse to run here.)

Notes
- Every stage is resumable: re-running skips finished runs (folders with `result.json`).
- Out of GPU memory: lower `--jobs` and re-run the stage. Never change batch size, epochs or any setting.
- After step 3 of each dataset, write a remaining-time estimate into `CHANGES_v5.md`.
- In `main_tta`, a configuration whose nested selection chose "no adaptation" (rounds 0) is written directly from the
  source model's saved predictions (`no_adaptation_selected: true`); this is intended, exactly as for ACTS.
- `smoke` creates and deletes `runs_v5/smoke`. Do not run the two packages' heavy stages at the same time.

---------------------------------------------------------------------------------------------------------------------
## 6. Packaging and reply

In EACH package folder:
```bash
pip freeze > results_v5/pip_freeze.txt
python - <<'EOF'
import os, zipfile
keep = {"result.json", "run.log", "run.json", "test_predictions.npz", "adapt_predictions.npz", "adapt_predictions_inductive.npz"}
name = os.path.basename(os.getcwd()) + "_v5_results.zip"
with zipfile.ZipFile(name, "w", zipfile.ZIP_DEFLATED) as z:
    for root in ("results_v5", "runs_v5"):
        for dp, _, fs in os.walk(root):
            for f in fs:
                if root == "results_v5" or f in keep:
                    z.write(os.path.join(dp, f))
    if os.path.exists("CHANGES_v5.md"):
        z.write("CHANGES_v5.md")
print(name, os.path.getsize(name) // 1024, "KB")
EOF
```
Put both zips (`radar_gesture_v4_v5_results.zip`, `radar_gesture_mmfi_b_v5_results.zip`) and copies of both
`results_v5/RESULTS_V5.md` (renamed with the package name as prefix) into the user's "中转" transfer folder.
Reply with, pasting text unchanged: 1. status per dataset and stage (failures, re-runs, anything missing and why);
2. environment and wall-clock time per stage; 3. both `RESULTS_V5.md` complete; 4. both `CHANGES_v5.md`.
Do not interpret, summarise or embellish the numbers.

---------------------------------------------------------------------------------------------------------------------
## 7. If `check` fails (missing checkpoints)

`check` lists what is missing. The v5 study needs the original `best.pt` files of `runs/select_src` (the selected
configurations), `runs/main_src` and the inductive prediction files of `runs/main_acts`. Do NOT retrain them silently:
retrained models would differ from the reported v4 / B′ results. Report the list to the user and stop.

---------------------------------------------------------------------------------------------------------------------
## 8. Clarifications

- Baseline protocol = ACTS protocol: source model of the inner fold → adaptation on the unlabelled inner validation
  session → score after each round; the configuration (lr, τ) and number of rounds (or none) with the best mean over
  the 3 inner validation sessions is selected; the outer test session is never used for any choice. Final runs report
  transductive and inductive accuracy; the analysis uses inductive, with and without causal smoothing (k = 5).
- Grids: TENT lr ∈ {1e-4, 1e-3}; SHOT lr ∈ {1e-4, 3e-4}; AdaBN none; PL and ACTS-noreplay τ ∈ {0.6, 0.7, 0.8} ×
  lr ∈ {1e-4, 3e-4} with 4 epochs per round (as ACTS); rounds 1–3 for all (AdaBN 1).
- `pca` front end: window centred at its mean and rotated into its principal axes (closest proper rotation to the radar
  axes). `median-tilt20`: median front end trained with ±20° elevation / ±10° azimuth mounting augmentation.
  Both use the same training recipe as v4 (60 epochs, lr 1e-3); `pca` selects aug ∈ {base, tilt} by nested selection.
- Ego-motion is a Doppler-only simulation (positions unchanged; the intended use case is a stopped or creeping vehicle).
- `--jobs` only affects parallelism and never the results.

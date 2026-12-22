# START HERE — handoff to the agent that runs this package (v7: TC-SHOT under realistic deployment)

This file is the complete briefing. The sender will add nothing. Read it fully, then execute everything end to end on
the same RTX 3090 server. Contact the user only if you are truly blocked (see section 7).

---------------------------------------------------------------------------------------------------------------------
## 1. What this is

You already ran v5 and v6 in both package folders on this server; everything must still be there:
- `radar_gesture_v4` (own data, 8 gestures, 4 scenes);
- `radar_gesture_mmfi_b` (MM-Fi).

Each folder holds `runs/`, `results/`, `runs_v5/`, `results_v5/`, `runs_v6/`, `results_v6/`, `src/tta.py`,
`src/tcshot.py`, `src/tcshot_core.py` (including your v6 dtype fix — keep it), `run_v5.py` and `run_v6.py`.

v6 showed that TC-SHOT beats SHOT on own data. v7 answers three questions reviewers will ask. No new data and no
source-model retraining are needed.

- **E1 — gestures that change** (own data). Every recording holds one gesture, so temporal smoothing may profit from
  that. In v7 the recordings of the target session are stitched into ONE continuous stream, so pseudo-labelling and
  evaluation smoothing cross gesture changes. Two stitchings:
  - `rec`: whole recordings in random order;
  - `seg8`: 8-window pieces of all recordings in random order, a stress test with about 47% of windows within 2 s of
    a change.

  TC-SHOT and TC-SHOT without filter are re-selected (nested) and re-run with stitching.
- **E2 — online deployment** (both datasets). Prequential: the test session is one continuous stream, arriving in
  chunks of 60 windows. Each chunk is predicted first, then the model adapts for one epoch on the last 600 windows.
  Methods: source, online SHOT, online TC-SHOT. Hyperparameters come from the v5 / v6 nested selections; nothing is
  chosen on the test stream.
- **E3 — shift severity** (own data). The test session is additionally rotated (mounting elevation / azimuth
  (10,0), (20,0), (20,15) deg). SHOT and TC-SHOT adapt with their v5 / v6 selected settings, seeds 0–1.

**Pre-registered primary comparisons** are fixed in the docstring at the top of `src/aggregate_v7.py`. Any verdict,
including WORSE or NO SIGNIFICANT DIFFERENCE, is a valid result and must be reported as it is.

The v7 files are an OVERLAY that only ADDS files:
- `run_v7.py`
- `src/stitch.py`, `src/v7patch.py`, `src/v7run.py`, `src/online.py`, `src/aggregate_v7.py`
- `tools/unit_check_v7.py`

The overlay deliberately does NOT contain `src/tcshot_core.py`: it uses the server copy that carries your v6 fix. No
existing file is modified. New runs go to `runs_v7/`, results to `results_v7/`. Everything else is only READ.

---------------------------------------------------------------------------------------------------------------------
## 2. Integrity rules (non-negotiable)

1. **Never touch results.** Never edit, hand-round, re-select, cherry-pick or delete results (old or new). Every number
   must come from the scripts. Never modify or delete anything in `runs/`, `results/`, `runs_v5/`, `results_v5/`,
   `runs_v6/`, `results_v6/`.
2. **Never change settings.** Do not change any hyperparameter, grid, seed, fold, chunk or buffer size, stitching rule,
   rotation list, round count, loss weight or model code — not to help TC-SHOT and not to "fix" a disappointing result.
3. **Fix only bugs.** If something crashes, fix ONLY the bug (environment, import, dtype, device, out-of-memory, path).
   - Record every change in `CHANGES_v7.md`: file, change, reason, affected runs.
   - If a fix changes what a model computes, delete the affected `runs_v7` folders and re-run them.
   - The v5 cuDNN TENT fix and the v6 dtype fix stay as they are.
4. **Report everything.** Report every failed, skipped or re-run job explicitly.
5. **Stop on "no adaptation".** If a stage stops with "'no adaptation' selected … report this to the user and stop",
   do exactly that.

---------------------------------------------------------------------------------------------------------------------
## 3. Install the overlay

```bash
unzip v7_overlay.zip                                   # -> v7_overlay/
cd <path>/radar_gesture_v4     && md5sum src/*.py run_v5.py run_v6.py run_all.py > md5_before_v7.txt
cd <path>/radar_gesture_mmfi_b && md5sum src/*.py run_v5.py run_v6.py run_all.py > md5_before_v7.txt
cp -r <path>/v7_overlay/run_v7.py <path>/v7_overlay/src <path>/v7_overlay/tools <path>/radar_gesture_v4/
cp -r <path>/v7_overlay/run_v7.py <path>/v7_overlay/src <path>/v7_overlay/tools <path>/radar_gesture_mmfi_b/
```

1. `cp -r src` merges the folders: no overlay file name exists in the packages yet.
2. In each package, paste the full content of `md5_before_v7.txt` into `CHANGES_v7.md`. In v6 this section stayed
   empty; please include it this time.
3. Confirm with `md5sum -c md5_before_v7.txt` that every pre-existing file is unchanged.
4. Use the same Python environment as before, inside tmux or screen.

---------------------------------------------------------------------------------------------------------------------
## 4. Run — own data first (`cd <path>/radar_gesture_v4`)

| # | Command | What it does | Runs | Rough time |
|---|---|---|---|---|
| 1 | `python run_v7.py --stage check` | prints `CHECK PASSED`, `CHECK V6 PASSED`, then `CHECK V7 PASSED` | — | seconds |
| 2 | `python run_v7.py --stage smoke --jobs 4` | unit checks and tiny runs of E1 / E2 / E3, plus equivalence checks (see below) | ~30 tiny | 5–15 min |
| 3 | `python run_v7.py --stage e1_select --jobs 4` | E1 nested selection (2 stitchings × 2 methods) | 768 | 1–2 h |
| 4 | `python run_v7.py --stage e1_main --jobs 3` | E1 final runs | 320 | 1–1.5 h |
| 5 | `python run_v7.py --stage e2 --jobs 3` | E2 online (source, SHOT, TC-SHOT) | 240 | 0.5–1.5 h |
| 6 | `python run_v7.py --stage e3 --jobs 3` | E3 rotations (SHOT, TC-SHOT) | 192 | 0.5–1 h |
| 7 | `python run_v7.py --stage analysis` | → `results_v7/RESULTS_V7.md`, `primary.json`, `tables_v7.csv` | — | 5–15 min |

Step 2 must print `ALL V7 CHECKS PASSED` and `SMOKE TEST V7 PASSED`. Its equivalence checks are:
- online "source" reproduces the stored source accuracy;
- the v7 mounting patch reproduces v5 `robust_eval` at 20°/15°.

## 5. Then MM-Fi (`cd <path>/radar_gesture_mmfi_b`)

| # | Command | Runs | Rough time |
|---|---|---|---|
| 1 | `python run_v7.py --stage check` | — | seconds |
| 2 | `python run_v7.py --stage smoke --jobs 4` | ~12 tiny | 5 min |
| 3 | `python run_v7.py --stage e2 --jobs 3` | 240 | 0.5–1.5 h |
| 4 | `python run_v7.py --stage analysis` | — | 2 min |

`e1_select`, `e1_main` and `e3` are own-data only and refuse to run on MM-Fi.

Notes:
- Every stage is resumable: re-running skips finished runs (folders with `result.json`).
- If the GPU runs out of memory, or there is a transient CUDA / cuDNN runtime error, re-run the stage with a lower
  `--jobs`. Record it and archive the failed logs. Never change batch size or any other setting.
- After step 3 on own data, write a remaining-time estimate into `CHANGES_v7.md`.
- `smoke` creates and deletes `runs_v7/smoke`. Do not run the heavy stages of the two packages at the same time.

---------------------------------------------------------------------------------------------------------------------
## 6. Packaging and reply

In EACH package folder:
```bash
pip freeze > results_v7/pip_freeze.txt
python - <<'EOF'
import os, zipfile
keep = {"result.json", "run.log", "v7.json", "adapt_predictions_inductive.npz", "online_predictions.npz"}
name = os.path.basename(os.getcwd()) + "_v7_results.zip"
with zipfile.ZipFile(name, "w", zipfile.ZIP_DEFLATED) as z:
    for root in ("results_v7", "runs_v7"):
        for dp, _, fs in os.walk(root):
            for f in fs:
                if root == "results_v7" or f in keep:
                    z.write(os.path.join(dp, f))
    for f in ("CHANGES_v7.md", "md5_before_v7.txt"):
        if os.path.exists(f):
            z.write(f)
print(name, os.path.getsize(name) // 1024, "KB")
EOF
```

1. Put both zips into the user's "中转" transfer folder. If a zip is larger than 90 MB, split it with `split -b 90m`
   (as before) and say so.
2. Add copies of both `results_v7/RESULTS_V7.md`, renamed with the package name as prefix.
3. Reply with the following, pasting the text unchanged:
   1. status per dataset and stage (failures, re-runs, anything missing and why);
   2. environment and wall-clock time per stage;
   3. both `RESULTS_V7.md`, complete;
   4. both `CHANGES_v7.md`.

Do not interpret, summarise or embellish the numbers.

---------------------------------------------------------------------------------------------------------------------
## 7. If `check` fails

`check` lists what is missing. Do NOT retrain or re-run anything from v4, B′, v5 or v6 silently. Report the list to the
user and stop.

---------------------------------------------------------------------------------------------------------------------
## 8. Clarifications

**Stitching** (`src/stitch.py`) is deterministic.
- The seed is the source model's seed, together with the set of target recordings.
- Windows themselves are unchanged; only their ORDER and NEIGHBOURHOOD change. A window never mixes two recordings.
- With stitching on, TC-SHOT's smoothing and filter treat the whole target set as one stream. Inductive halves are
  stitched separately.
- The analysis evaluates every method (source, SHOT, TC-SHOT) on the same stitched evaluation streams.

**E1 selection** uses exactly the v6 rule and grids, with stitching active in the inner validation runs.

**E2** uses `--chunk 60 --buffer 600` for all methods.
- SHOT online uses the lr from `results_v5/selection_tta.json`.
- TC-SHOT online uses lr and h from `results_v6/selection.json`.
- The optimiser persists along the stream.

**E3** rotations are applied to every non-augmented window and to its T-DASC pool, so the source predictions and the
adaptation data are rotated too. The patch is the same rotation as v5 `robust_eval`. (0, 0) is taken from the existing
v5 / v6 runs.

**Target labels** are used only to report accuracy and pseudo-label precision.

**`--jobs`** affects parallelism only, never the results.

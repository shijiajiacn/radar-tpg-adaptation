# START HERE — handoff to the agent that runs this package (v6: TC-SHOT)

This file is the complete briefing. The sender will add nothing. Read it fully, then execute everything end to end on
the same RTX 3090 server. Contact the user only if you are truly blocked (see section 7).

---------------------------------------------------------------------------------------------------------------------
## 1. What this is

You already ran v5 in both package folders on this server; everything from v5 must still be there:
- `radar_gesture_v4` — own data (8 classes, 4 sessions): `runs/`, `results/`, `runs_v5/`, `results_v5/`, `src/tta.py`, `run_v5.py`.
- `radar_gesture_mmfi_b` — MM-Fi (13 actions, 4 environments): the same.

v5 showed that SHOT (source-free test-time adaptation) beats our ACTS. v6 tests ONE new method, decided in advance:
**TC-SHOT** = SHOT whose pseudo-labels use the temporal structure of the radar stream:
1. features and predictions are averaged over the neighbouring windows (±h) of the same recording before SHOT's
   clustering;
2. only temporally consistent pseudo-labels are kept (same label as the previous and next window), class-balanced.

Two ablations: `tcshot_nofilter` (step 1 only) and `tcshot_nosmooth` (step 2 only). TC-SHOT with h = 0 and no
filter is exactly v5 SHOT (checked in the smoke test). Same finished source models, same target windows, same
nested protocol and same outputs as v5. No source model is retrained.

The **primary comparison is fixed in advance** (`src/aggregate_v6.py`, top docstring): TC-SHOT minus SHOT, k = 5,
pooled over both backbones and both front ends, 20 pairs, Wilcoxon. A verdict of "WORSE" or "NO SIGNIFICANT DIFFERENCE"
is a valid result and must be reported as it is.

The v6 files are an OVERLAY that only ADDS files: `run_v6.py`, `src/tcshot.py`, `src/tcshot_core.py`,
`src/aggregate_v6.py`, `tools/unit_check_v6.py`. No existing file is modified. New runs go to `runs_v6/`, results to
`results_v6/`. Existing `runs/`, `results/`, `runs_v5/`, `results_v5/` are only READ.

---------------------------------------------------------------------------------------------------------------------
## 2. Integrity rules (non-negotiable)

1. Never edit, hand-round, re-select, cherry-pick or delete results (old or new). Every number must come from the
   scripts. Never modify or delete anything in `runs/`, `results/`, `runs_v5/`, `results_v5/`.
2. Do not change any hyperparameter, grid, seed, fold, round count, loss weight, smoothing radius, filter rule or model
   code — not to help TC-SHOT and not to "fix" a disappointing result. All choices are made by nested selection.
3. If something crashes, fix ONLY the bug (environment, import, dtype, device, out-of-memory, path). Record every change
   in `CHANGES_v6.md` (file, change, reason, affected runs). If a fix changes what a model computes, delete the affected
   `runs_v6` folders and re-run them.
   - The v5 cuDNN fix (native GRU for eval-mode backward) concerned TENT only. TC-SHOT, like SHOT, trains in
     `model.train()` mode, so it should not be needed. If the same cuDNN error appears anyway, apply the same kind of
     fix and record it.
4. Report every failed, skipped or re-run job explicitly.

---------------------------------------------------------------------------------------------------------------------
## 3. Install the overlay

```bash
unzip v6_overlay.zip                                   # -> v6_overlay/
cd <path>/radar_gesture_v4     && md5sum src/*.py run_v5.py run_all.py > /tmp/md5_own_before.txt
cd <path>/radar_gesture_mmfi_b && md5sum src/*.py run_v5.py run_all.py > /tmp/md5_mmfi_before.txt
cp -r <path>/v6_overlay/run_v6.py <path>/v6_overlay/src <path>/v6_overlay/tools <path>/radar_gesture_v4/
cp -r <path>/v6_overlay/run_v6.py <path>/v6_overlay/src <path>/v6_overlay/tools <path>/radar_gesture_mmfi_b/
```

- `cp -r src` merges: no overlay file name exists in the packages already.
- Paste both "before" md5 lists into each package's `CHANGES_v6.md`. Then confirm with `md5sum -c` that every
  pre-existing file is unchanged.
- Use the same Python environment as v5, inside tmux or screen.

---------------------------------------------------------------------------------------------------------------------
## 4. Run — own data first (`cd <path>/radar_gesture_v4`)

| # | Command | What it does | Runs | Rough time |
|---|---|---|---|---|
| 1 | `python run_v6.py --stage check` | prints `CHECK PASSED` and then `CHECK V6 PASSED` | — | seconds |
| 2 | `python run_v6.py --stage smoke --jobs 4` | unit checks + tiny end-to-end + SHOT equivalence; must print `ALL V6 CHECKS PASSED` and `SMOKE TEST V6 PASSED` | ~20 tiny | 5–15 min |
| 3 | `python run_v6.py --stage select --jobs 4` | nested selection | 480 | 1–2.5 h |
| 4 | `python run_v6.py --stage main --jobs 3` | final runs | ≤ 240 | 1–2.5 h |
| 5 | `python run_v6.py --stage analysis` | → `results_v6/RESULTS_V6.md`, `results_v6/primary.json`, `results_v6/tables_v6.csv` | — | 2 min |

## 5. Then MM-Fi (`cd <path>/radar_gesture_mmfi_b`)

Run the same five commands in the same order. Expect similar or shorter times.

Notes:
- Every stage is resumable: re-running skips finished runs (folders with `result.json`).
- If the GPU runs out of memory, lower `--jobs` and re-run the stage. Never change batch size or any other setting.
- If a stage fails because of a transient CUDA or cuDNN runtime error, re-run that stage at lower `--jobs` (as in v5).
  Record it in `CHANGES_v6.md` and archive the failed logs.
- After step 3 of each dataset, write a remaining-time estimate into `CHANGES_v6.md`.
- In `main`, a configuration whose nested selection chose "no adaptation" (rounds 0) is written from the source
  model's saved predictions (`no_adaptation_selected: true`). This is intended, exactly as in v5.
- `smoke` creates and deletes `runs_v6/smoke`. Do not run the heavy stages of the two packages at the same time.

---------------------------------------------------------------------------------------------------------------------
## 6. Packaging and reply

In EACH package folder:
```bash
pip freeze > results_v6/pip_freeze.txt
python - <<'EOF'
import os, zipfile
keep = {"result.json", "run.log", "adapt_predictions.npz", "adapt_predictions_inductive.npz"}
name = os.path.basename(os.getcwd()) + "_v6_results.zip"
with zipfile.ZipFile(name, "w", zipfile.ZIP_DEFLATED) as z:
    for root in ("results_v6", "runs_v6"):
        for dp, _, fs in os.walk(root):
            for f in fs:
                if root == "results_v6" or f in keep:
                    z.write(os.path.join(dp, f))
    if os.path.exists("CHANGES_v6.md"):
        z.write("CHANGES_v6.md")
print(name, os.path.getsize(name) // 1024, "KB")
EOF
```

Put both zips (`radar_gesture_v4_v6_results.zip`, `radar_gesture_mmfi_b_v6_results.zip`) into the user's "中转"
transfer folder. If a zip is larger than the transfer limit, split it with `split -b 90m` and say so. Also add copies of
both `results_v6/RESULTS_V6.md`, renamed with the package name as prefix.

Reply with the following, pasting text unchanged:
1. Status per dataset and stage: failures, re-runs, anything missing and why.
2. Environment and wall-clock time per stage.
3. Both `RESULTS_V6.md`, complete.
4. Both `CHANGES_v6.md`.

Do not interpret, summarise or embellish the numbers.

---------------------------------------------------------------------------------------------------------------------
## 7. If `check` fails

`check` lists what is missing. v6 needs:
- the v4 / B′ checkpoints (`runs/select_src`, `runs/main_src`) and `runs/main_acts` predictions;
- `results_v5/selection_tta.json` and the v5 `runs_v5/main_tta/shot__*` and `tent__*` predictions;
- `src/tta.py` from v5.

Do NOT retrain or re-run anything silently. Report the list to the user and stop.

---------------------------------------------------------------------------------------------------------------------
## 8. Clarifications

**Protocol:** identical to v5 SHOT.
- The source model of the inner fold is adapted on the unlabelled inner validation session.
- The score after each round is recorded.
- The configuration and number of rounds (or "none") with the best mean over the 3 inner validation sessions are
  selected.
- The outer test session is never used for any choice.
- Final runs report transductive and inductive accuracy. The analysis uses inductive accuracy, with and without causal
  smoothing (k = 5).

**Grids:**

| Method | Settings |
|---|---|
| `tcshot` | h ∈ {1, 2} × lr ∈ {1e-4, 3e-4}, filter on |
| `tcshot_nofilter` | h ∈ {1, 2} × lr ∈ {1e-4, 3e-4}, filter off |
| `tcshot_nosmooth` | h = 0, filter on, lr ∈ {1e-4, 3e-4} |

All methods use rounds 1–3 (one epoch over the target windows per round), the SHOT loss (information maximisation +
0.3 × pseudo-label cross-entropy), AdamW with weight decay 0.05, and a frozen classifier.

**Target labels:** used only to report accuracy and pseudo-label precision. Never used for training or for selection.

**`--jobs`:** affects parallelism only, never the results.

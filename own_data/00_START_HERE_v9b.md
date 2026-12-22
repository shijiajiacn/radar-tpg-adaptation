# v9b: subject-disjoint Pantomime folds (supplement to v9)

## Why
In v9 part F (leave-one-environment-out on Pantomime), users **1002** and **1009** recorded in both
`supp_exp/industrial` and `supp_exp/restaurant`. With industrial held out, the source model had trained on the same two
people in the restaurant (and vice versa), so those two folds were not subject-disjoint. Office and open share no user
with any other environment and are not re-run.

v9b re-trains the final Pantomime source models for **outer = industrial (2) and restaurant (3)** without any training
or checkpoint-selection recording of a user who appears in the test environment, then re-runs all seven adaptation
methods on them. Nothing else changes:
- same split rule and RandomState(seed) as v9; the shared-user recordings are simply removed afterwards (42 per fold:
  2 users x 21 gestures); the **test sets are identical** to v9;
- same source configuration (`results_v9/selection_src.json`) and same adaptation configurations
  (`results_v9/selection_tta.json`) as v9. The nested selection splits of these two folds never put a user on both
  sides (the unit stage verifies it), so the v9 selections stay valid;
- same seeds 0-4, epochs 60, methods, rounds, evaluation.

Known and accepted (not re-run): for outer office / open, two of the inner selection splits validate on industrial
(restaurant) while training on restaurant (industrial), so those selection scores share users. This affects only
configuration choice, not the test sets; the unit stage prints it as a caveat.

## Pre-registered (fixed before any v9b run)
**P7b**: Pantomime TC-SHOT - SHOT, subject-disjoint; unit = (environment, seed), mean over PN-GRU and PCT-4D -> 20
values; office and open from v9 `runs_v9`, industrial and restaurant from v9b `runs_v9b`. Inductive window accuracy,
causal smoothing k = 5, two-sided Wilcoxon; BETTER / WORSE (p < 0.05) / NO SIGNIFICANT DIFFERENCE.
Everything else in RESULTS_V9B.md is secondary.

## Install
Server: RTX 3090 WSL machine, own-data package `/home/jt/projects/deep-learning/radar_gesture_v4` (holds run_v8.py,
run_v9.py) and the Pantomime package `../radar_gesture_pantomime` created by v9 (holds `runs_v9/`, `results_v9/`,
`data/pantomime_v9.npz`).

1. Unzip `v9b_overlay.zip` into `radar_gesture_v4/` (adds `run_v9b.py`, `src/v9b.py`, `src/train_v9b.py`,
   `src/tta_v9b.py`, `src/tcshot_v9b.py`, `src/sfda_v9b.py`, `src/aggregate_v9b.py`, `tools/unit_check_v9b.py`,
   this file). No existing file is overwritten; check with `unzip -l` first. Record MD5s of all files in CHANGES_v9b.md.
2. The `check` stage copies the five `src/*v9b*.py` files into `../radar_gesture_pantomime/src/` (new files only).

## Run (inside radar_gesture_v4, same venv and environment variables as v9)
```
../.venv/bin/python -u run_v9b.py --stage check
../.venv/bin/python -u run_v9b.py --stage unit
../.venv/bin/python -u run_v9b.py --stage smoke
../.venv/bin/python -u run_v9b.py --stage all --jobs 3
../.venv/bin/python -u run_v9b.py --stage pack
```

| stage | what | jobs |
|---|---|---|
| check | files, pantomime_v9.npz SHA-256 = 7e2c3607…2f83, v9 runs present; copies v9b files to the Pantomime package | - |
| unit | users per environment = 26 / 16 / 4 / 4; only industrial-restaurant share users (1002, 1009); disjoint split: test unchanged, 0 removed for office/open, 42 removed for industrial/restaurant, all 21 classes kept; inner splits of folds 2/3 subject-disjoint | - |
| smoke | 1-epoch tiny source (outer restaurant) per backbone + every method 1 round; confirms the split message in run.log | 2 + 13 |
| src | final source models, outer 2 and 3, 2 backbones x 5 seeds, `--disjoint-users 1` | 20 |
| tta | 7 methods with v9 selections (AdaBN PCT-4D only); "no adaptation" selections copied from the new source runs | 130 (10 copies) |
| analysis | `results_v9b/RESULTS_V9B.md`, `tables_v9b.csv` | - |
| pack | `v9b_results.zip` (run.json, result.json, run.log, prediction npz of runs_v9b; results_v9b; CHANGES_v9b.md) | - |

Expected GPU time about 1-1.5 h (v9's 40 Pantomime source runs took 78 min at 3 parallel).

## Hard rules
- Do not change the split rule, seeds, configurations, epochs or evaluation. Do not touch `runs_v9/` or `results_v9/`.
- **Stop and report** (do not work around) if: the check or unit stage fails; the unit stage finds shared users other
  than industrial-restaurant 1002/1009; any source run.log lacks the line `[v9b] disjoint users: removed`; RESULTS_V9B.md
  reports missing files or evaluation-window mismatches.
- Any code change: describe it in CHANGES_v9b.md with the reason and a diff, rerun the affected jobs from scratch, keep
  failed logs.

## Return to 中转
- `RESULTS_V9B.md`
- `CHANGES_v9b.md`: MD5s, every command with time and exit code, full output of check / unit / smoke, any change
- `v9b_results.zip` (split into 8 MiB parts with SHA256SUMS if larger than 8 MiB)

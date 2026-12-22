# v11b: learning-rate sensitivity of the ROID baseline

Written 2026-12-12, after the v11 results were verified and before any v11b run.

## Why

The v11 results show that TC-SHOT beats ROID on own-data LOSO (P11: +6.73 pp, 19 of 20 units, p = 3.8e-6). However,
ROID chose the largest learning rate of its grid (1e-3) in 13 of the 14 own-data cells where it adapted, and the inner
validation accuracy rose with the learning rate. A reviewer could therefore argue that the baseline was under-tuned.

v11b extends the grid upwards and repeats the same nested selection:

- **New learning rates:** 4e-3 (`c2`) and 1e-2 (`c3`), each with rounds 1–3.
- **Selection:** the v11 rule, applied to the union grid {2.5e-4, 1e-3, 4e-3, 1e-2} × rounds {1, 2, 3} plus
  'no adaptation'.

Nothing else changes: same method, code and constants (the v11 files are only used, never modified), and the same
source models, windows, smoothing and evaluation.

The c0 and c1 selection runs are reused from v11 (`runs_v11/{r,pm}_select`). The check stage requires that they exist,
and the selection stage requires that their candidate scores reproduce `results_v11/selection_roid*.json` exactly.

Final runs depend on whether the extended grid changes a cell's choice:

| Cell's choice on the extended grid | Final runs |
|---|---|
| Same as in v11 (same lr and rounds, or 'none' in both) | The v11 final runs are reused |
| Different | The 5 seeds are run into `runs_v11/{r,pm}_main_ext/` |

## Pre-registered analysis (fixed now; P11 itself is not changed or replaced)

| ID | Comparison | Data | Test | Decision rule |
|---|---|---|---|---|
| S11b | TC-SHOT − ROID (extended-grid selection) | own data, LOSO, 20 units (scene, seed), mean over 2 backbones × 2 references | two-sided Wilcoxon signed-rank | BETTER if mean > 0 and p < 0.05; WORSE if mean < 0 and p < 0.05; otherwise NO SIGNIFICANT DIFFERENCE |

S11b is reported whatever the outcome. If it is not BETTER, the paper will state that the P11 advantage depends on the
learning-rate range of the baseline.

Secondary comparisons (no multiplicity correction):

- ROID with the extended grid against: v11 ROID, SHOT, NRC, and the source model;
- TC-SHOT − ROID (extended grid) without prior correction;
- the inner validation score of every (lr, rounds) candidate, averaged over cells;
- how often each learning rate is chosen;
- the same comparisons on Pantomime.

If 1e-2 (the new top of the grid) is chosen in most cells, this will be reported as a limitation; no further
extension will be run.

## Install and run (inside radar_gesture_v4, where the v11 files and runs already are)

Copy `run_v11b.py`, `00_START_HERE_v11b.md` and `src/aggregate_v11b.py` into the package, keeping the folders. Every
v11b file is new, so nothing is overwritten. No engine file changes: `src/roid_v11.py` must be the v11 file including the
cuDNN fix recorded in `CHANGES_v11.md`, MD5 `ea94f6f8613e9f8562fbf986f7bb1cbf`, both here and in
`../radar_gesture_pantomime/src/`. The check stage verifies this.

```
python run_v11b.py --stage check      # v11 file MD5s (own + Pantomime), v11 selection and final runs present
python run_v11b.py --stage smoke      # lr 1e-2, 3 rounds: 2 own-data + 2 Pantomime runs, verified against the reference windows
python run_v11b.py --stage all --jobs 3
python run_v11b.py --stage pack       # -> v11b_results.zip
```

| Stage | Expected | Jobs |
|---|---|---|
| check | `CHECK V11B PASSED` (prints the MD5 of aggregate_v11b.py) | - |
| smoke | 4 lines "windows ... identical to the reference", then `SMOKE TEST V11B PASSED` | 4 |
| r_select | prints "unchanged from v11 in N"; writes `results_v11b/selection_roid_ext.json` | 96 |
| r_main | 5 × (16 − N) runs; other cells reuse `runs_v11/r_main` | 0–80 |
| pm_select | writes `results_v11b/selection_roid_ext_pm.json` | 48 |
| pm_main | 5 × (8 − N) runs | 0–40 |
| analysis | `results_v11b/RESULTS_V11B.md`, `per_run_v11b.csv`, `units_v11b.json` | - |

Estimated time on the RTX 3090 with `--jobs 3`: 1–2 h (v11 took about 35 min for 96 own-data selection jobs).

No unit stage is needed: v11b runs the unchanged v11 engine, which passed the v11 unit stage. The smoke stage
exercises the new, largest learning rate.

## Rules

- Do not change the method, constants, grid, selection rule, smoothing or evaluation.
- Do not modify or delete anything in `runs_v8/`, `runs_v9/`, `runs_v9b/`, `runs_v11/r_select`, `runs_v11/r_main`,
  `runs_v11/pm_select`, `runs_v11/pm_main`, or any `results_v8/9/9b/11` folder. v11b only adds the new `c2`/`c3`
  selection runs, `*_main_ext/` and `results_v11b/`.
- If a stage fails, fix only what is needed to run it. Record every change in `CHANGES_v11b.md` (file, reason, diff),
  together with the console output of check and smoke. Do not rerun or hand-pick runs.
- Return `v11b_results.zip` via the transfer folder. If it is larger than 8 MiB, split it into 8 MiB parts and include
  `SHA256SUMS`.

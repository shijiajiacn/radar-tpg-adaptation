# v12: learning-rate sensitivity of TC-SHOT, SHOT, TENT and SAR

Written 2026-12-12, after the verified v11b results and before any v12 run.

## Why

In v11b we gave the ROID baseline two larger learning rates, because nested selection had chosen the largest value of
its grid in 13 of 14 adapted cells. The same thing happened to other methods in the original runs (own-data LOSO
selections):

| Method | Largest learning rate of its grid | How often it was chosen |
|---|---|---|
| TC-SHOT | 3e-4 | 14 of 16 cells |
| SHOT | 3e-4 | 6 of 16 cells |
| TENT | 1e-3 | 10 of 13 adapted cells |
| SAR | 1e-3 | 6 of 8 adapted cells |
| AaD | 3e-4 | 3 of 16 cells (rarely; grid unchanged) |
| NRC | 3e-4 | 4 of 16 cells (rarely; grid unchanged) |

Because only ROID's grid was extended, a reviewer can rightly ask whether TC-SHOT, SHOT, TENT or SAR would also change
with larger learning rates. v12 gives each of these four methods two larger learning rates and repeats the identical
nested selection on the union grid. The old configurations keep their indices; the new ones are appended, so that ties
still go to the old ones. 'No adaptation' remains a candidate.

| Method | Old grid | Appended |
|---|---|---|
| SHOT | lr {1e-4, 3e-4} | lr {1e-3, 3e-3} |
| TC-SHOT | h {1, 2} × lr {1e-4, 3e-4} | h {1, 2} × lr {1e-3, 3e-3} |
| TENT | lr {1e-4, 1e-3} | lr {3e-3, 1e-2} |
| SAR | lr {2.5e-4, 1e-3} | lr {4e-3, 1e-2} (as ROID in v11b) |

- **Grid scope:** rounds 1–3 are candidates for every configuration. The TC-SHOT ablation variants (without filter,
  without smoothing) are not re-tuned.
- **Unchanged:** engines (`src/tta_v8.py`, `src/tcshot_v8.py`, `src/sfda_v9.py`; on Pantomime `*_v9.py` and, for
  industrial / restaurant, `*_v9b.py`), source models, windows, smoothing and evaluation.
- **Reused selection runs:** the old ones are read in place (`runs_v8/a_select_tta`, `runs_v9/d_select`; on Pantomime
  `runs_v9/f_select`). The selection stage asserts that they reproduce the old selection files exactly.
- **Final runs:** a cell whose union-grid choice equals its old choice reuses the old final runs (`runs_v8/a_main_tta`,
  `runs_v9/d_main`; Pantomime `runs_v9/f_main`, `runs_v9b/f_main`). For any other cell, all seeds are run into
  `runs_v12/{r,pm}_main/`. On Pantomime they use the same source models and entry modules as the paper: v9 for office
  and open, v9b (subject-disjoint) for industrial and restaurant.

## Pre-registered analysis (fixed now; P1–P11 and S11b are not changed or replaced)

All tests use own-data LOSO and 20 units (test scene, seed), each the mean over 2 backbones × 2 references. "_ext"
means the method was selected on its extended grid. Each test is two-sided Wilcoxon. Each sensitivity test keeps the
multiplicity correction of the primary it re-tests, so that an unchanged result gives an unchanged verdict.

| ID | Comparison | Re-tests | Correction |
|---|---|---|---|
| S12a | TC-SHOT_ext − SHOT_ext | P1 | none (single test, as P1) |
| S12b | TC-SHOT_ext − ROID_ext (ROID_ext from v11b) | P11 / S11b | none (single test) |
| S12c | TC-SHOT_ext − AaD, TC-SHOT_ext − SAR_ext, TC-SHOT_ext − NRC | P5 | Holm over these three, as P5 |

Decision rule: BETTER if mean > 0 and (corrected) p < 0.05; WORSE if mean < 0 and (corrected) p < 0.05; otherwise NO
SIGNIFICANT DIFFERENCE. Every result is reported whatever the outcome.

If a verdict differs from that of the primary it re-tests, the paper will say so explicitly. For example, if S12a is
not BETTER, the paper will state that the P1 advantage of TC-SHOT over SHOT depends on the learning-rate grid.

Secondary (no multiplicity correction):

- each method's extended version minus its paper version;
- TC-SHOT_ext − TENT_ext;
- per method, the inner validation score for each learning rate and how often each learning rate is chosen;
- the same comparisons on Pantomime, including TC-SHOT_ext − SHOT_ext (re-tests P7) and TC-SHOT_ext − ROID_ext.

If a new largest learning rate is again chosen in most cells, this will be reported as a limitation; no further
extension will be run.

## Install and run (inside radar_gesture_v4)

Copy `run_v12.py`, `00_START_HERE_v12.md` and `src/aggregate_v12.py` into the package, keeping the folders. Every file is
new, so nothing is overwritten. v12 also needs:

- the v11 and v11b aggregators (`src/aggregate_v11.py`, `src/aggregate_v11b.py`) and `results_v11b/`;
- `run_v8.py`, `run_v9.py` and `run_v9b.py`;
- all v8 / v9 / v9b / v11 / v11b runs.

The check stage verifies these.

```
python run_v12.py --stage check      # old selection runs, old final runs, selection files; prints engine MD5s
python run_v12.py --stage smoke      # largest new lr of every method, 3 rounds: 4 own-data + 4 Pantomime runs
python run_v12.py --stage all --jobs 3
python run_v12.py --stage pack       # -> v12_results.zip
```

| Stage | Expected | Jobs |
|---|---|---|
| check | `CHECK V12 PASSED` (prints MD5s of the engines and of aggregate_v12.py) | - |
| smoke | 8 lines "windows ... identical to the reference", then `SMOKE TEST V12 PASSED` | 8 |
| r_select | one line per method: "new configuration chosen in ..., unchanged in ..."; `results_v12/selection_v12.json` | 480 |
| r_main | runs only for changed cells (5 seeds each); others reuse the old runs | 0–320 |
| pm_select | the same for Pantomime; `results_v12/selection_v12_pm.json` | 240 |
| pm_main | runs only for changed cells | 0–160 |
| analysis | `results_v12/RESULTS_V12.md`, `per_run_v12.csv`, `units_v12.json` | - |

Estimated time on the RTX 3090 with `--jobs 3`: 3–5 h. SAR runs are the slowest; in v9 an SAR selection run took about
100 s.

There is no unit stage, because no engine changes. The smoke stage exercises the largest new learning rate of every
method on both backbones (PN-GRU for SHOT and TENT, PCT-4D for TC-SHOT and SAR on own data) and checks that the
probabilities are finite.

## Rules

- Do not change the methods, constants, grids, selection rule, smoothing or evaluation.
- Do not modify or delete anything in `runs_v8/`, `runs_v9/`, `runs_v9b/`, `runs_v11/` or any `results_v8/9/9b/11/11b`
  folder. v12 only adds `runs_v12/` (own and Pantomime) and `results_v12/`.
- If a stage fails, fix only what is needed to run it. Record every change in `CHANGES_v12.md` (file, reason, diff),
  together with the console output of check and smoke. If a run with a new learning rate fails numerically, do not
  drop it or re-run it with other settings; record it in `CHANGES_v12.md` and ask before continuing.
- Return `v12_results.zip` via the transfer folder. If it is larger than 8 MiB, split it into 8 MiB parts and include
  `SHA256SUMS`.

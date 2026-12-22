# v13: deployment-oriented supplementary experiments (no new recordings)

Written 2026-12-12, after the verified v12 results and before any v13 run.

## Why

A T-ITS reviewer will ask three things that the current experiments do not answer:

1. **Decision latency.** The paper uses 4-s windows. A local re-analysis of the saved v8 streams showed that issuing
   the decision at the first window (4 s) instead of after three stable windows (about 6 s) costs almost nothing
   (TC-SHOT wrong decisions 9.05% vs 8.74%). Shorter windows could cut latency further, but no model has been trained
   on them.
2. **Weaker echoes** (longer range, rain or a smaller reflecting surface) were never tested. Collecting new data is not
   possible.
3. **Generality across networks.** TC-SHOT has been tested on our two backbones only, not on architectures from
   earlier radar gesture work.

v13 adds three parts. All of them use the unchanged `recordings_v5.npz`, the unchanged adaptation engines and the
configurations selected in v8. No method, grid, selection rule, smoothing step or evaluation step changes.

| Part | What | Source models | Adaptation configuration |
|---|---|---|---|
| W | 2-s windows (50 frames, 25 steps; stride stays 1 s) | new: 2 backbones × 2 references × 4 scenes × 5 seeds, with the source configuration (augmentation, v0) selected in v8 for that cell | SHOT and TC-SHOT, using the configuration (incl. rounds, incl. "no adaptation") selected in v8 for that cell |
| S | SNR-loss stress test: every target-scene detection whose CFAR SNR is below (dataset minimum + D) dB is removed, D = 2, 4, 6 dB. This keeps 67.5 / 43.9 / 27.2% of the detections, as if every echo were D dB weaker. | the v8 final models (no retraining; source scenes are untouched) | as in Part W |
| B | two baseline networks from earlier radar gesture work, re-implemented: **mmTPG-R** (per-frame 2D image + ResNet18 + GRU, after mm-TPG) and **Tesla-R** (temporal k-NN graph + TeslaConv attention, after Tesla-Rapture) | new: 2 networks × 2 references × 4 scenes × 5 seeds. Recipe of v8 part B (augmentation `base`, v0 = 0.15, 60 epochs), identical to the PN-GRU reference runs `runs_v8/b_src/pc_*` | fixed configurations of v8 parts B / C (SHOT lr 3e-4, TC-SHOT h = 2 with filter, lr 3e-4, 3 rounds) |

Notes:

- **Part W** does not re-run source or adaptation selection for 2-s windows; it reuses the 4-s selections. This is a
  disclosed simplification, and it can only disadvantage the 2-s models.
- **Part S** is a simulation. Removing weak detections does not model multipath, clutter or a change in the angle
  profile. The paper will call it an "SNR-loss stress test", not a range or weather test. The evaluation windows are
  identical to the undegraded runs: each recording keeps its original first and last frame.
- **Part B fidelity.** Neither paper specifies its network completely. Every detail we had to choose is marked
  ASSUMED in `src/models_v13.py`, and the paper will list those choices.
  - Both networks receive our per-window inputs (spatial reference, features x, y, z, v, t), so only the network
    differs.
  - Tesla-R normalises the graph features per window instead of per batch, so that a window's prediction does not
    depend on the other windows of its batch.
  - The Pantomime network is not included: we could not obtain its paper.

## Pre-registered analysis (fixed now; P1–P11, S11b, S12a–c are not changed)

Unit: inductive window accuracy with causal smoothing k = 5. There is one value per (test scene, seed) pair, giving
20 paired values, each the mean over the cells listed. All tests are two-sided Wilcoxon signed-rank.

Decision rule: BETTER if mean > 0 and (corrected) p < 0.05; WORSE if mean < 0 and (corrected) p < 0.05; otherwise NO
SIGNIFICANT DIFFERENCE. Every result is reported whatever the outcome.

| ID | Comparison | Pooled over | Correction |
|---|---|---|---|
| W1 | 2 s: TC-SHOT − SHOT | 2 backbones × 2 references | none |
| W2 | 2 s: TC-SHOT − source | same | none |
| S1 | D = 2, 4, 6 dB: TC-SHOT − SHOT | same | Holm over the three D |
| S2 | D = 2, 4, 6 dB: TC-SHOT − source | same | Holm over the three D |
| B1 | mmTPG-R, Tesla-R: TC-SHOT − SHOT | 2 references | Holm over the two networks |
| B2 | mmTPG-R, Tesla-R: SHOT − source and TC-SHOT − source | 2 references | Holm over the four tests |

How the paper will report the outcome:

- If W1 or any S1 test is not BETTER, the paper will say that the advantage of TC-SHOT over SHOT was not confirmed
  under that condition.
- If B1 is not BETTER for a network, the paper will say that the advantage did not transfer to that architecture.
- The paper will also report whether the label-free flip-rate indicator still tracks the TC-SHOT − SHOT gain.

Secondary (descriptive, no correction):

- k = 1 accuracies;
- 2 s vs 4 s accuracy;
- SHOT − source under each condition;
- accuracy loss vs D;
- decision latency and wrong-decision rate for k ∈ {1, 3, 5}, M ∈ {1, 3}, at 2 s and 4 s;
- source accuracy of each baseline network vs PN-GRU with the same recipe;
- Spearman correlation between the flip rate of the source predictions and the TC-SHOT − SHOT gain.

## Install and run (inside radar_gesture_v4)

Copy `run_v13.py`, `00_START_HERE_v13.md`, `src/*.py` and `tools/unit_check_v13.py` into the package, keeping the
folders. Every file is new, so nothing is overwritten. v13 also needs `run_v8.py` (it is imported), the v8 overlay,
`results_v8/`, and `runs_v8/a_main_src`, `runs_v8/a_main_tta` and `runs_v8/b_src`/`b_adapt`. torchvision must be
importable; it is already installed in the venv.

```
python run_v13.py --stage check      # files, v8 runs, data sha256; prints MD5s of the v13 files
python run_v13.py --stage prep       # data/recordings_v5_snr{2,4,6}.npz + results_v13/prep.json (about 1 min)
python run_v13.py --stage unit       # baselines forward/backward, Tesla-R causal graph, window patch, SNR files
python run_v13.py --stage smoke      # 1-epoch runs of every new path; checks windows and finiteness
python run_v13.py --stage all --jobs 3
python run_v13.py --stage pack       # -> v13_results.zip
```

| Stage | Expected | Jobs |
|---|---|---|
| check | `CHECK V13 PASSED` | - |
| prep | three lines "SNR loss D dB: kept 67.5 / 43.9 / 27.2% ..." (sha256 of the three files in prep.json) | - |
| unit | parameter counts of mmTPG-R and Tesla-R, then `UNIT CHECK V13 PASSED` | - |
| smoke | "w_PN-GRU / w_PCT-4D: ... windows with W = 50", "s_src: windows identical to v8 ...", then `SMOKE TEST V13 PASSED` | 14 |
| w_src | 2-s source models | 80 |
| w_adapt | SHOT / TC-SHOT on them (cells where v8 chose "no adaptation" copy the source predictions) | ≤ 160 |
| s_src | source predictions on the degraded target scenes | 240 (fast) |
| s_adapt | SHOT / TC-SHOT on the degraded target scenes | ≤ 480 |
| b_src | baseline source models | 80 |
| b_adapt | SHOT / TC-SHOT on them | 160 |
| analysis | `results_v13/RESULTS_V13.md`, `tables_v13.csv` | - |

Time is not yet measured. Tesla-R training is probably the slowest step, and the smoke stage prints minutes per run.
If one Tesla-R or mmTPG-R training run takes more than 45 min, stop and report before running b_src. Do not change
the networks to make them faster.

## Rules

- Do not change the methods, constants, grids, selection files, smoothing, evaluation or the ASSUMED network details.
- Do not modify or delete anything in `runs_v8/` … `runs_v12/` or any old `results_*` folder. v13 only adds
  `runs_v13/`, `results_v13/` and the three `data/recordings_v5_snr*.npz` files.
- If a stage fails, fix only what is needed to run it. Record every change in `CHANGES_v13.md` (file, reason, diff),
  together with the console output of check, unit and smoke. If a run fails numerically (non-finite loss or
  probabilities), do not drop it or re-run it with other settings; record it and ask before continuing.
- Return `v13_results.zip` via the transfer folder. If it is larger than 8 MiB, split it into 8 MiB parts and include
  `SHA256SUMS`. Do not include the `data/recordings_v5_snr*.npz` files; their sha256 values in prep.json are enough.

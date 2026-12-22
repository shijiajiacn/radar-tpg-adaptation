# v10: multi-gesture streams (supplementary experiment for the T-ITS paper)

## Why

Every recording of `recordings_v5.npz` contains one gesture repeated for about 40 s. Real traffic direction
switches between gestures, and TC-SHOT relies on temporal consistency along the stream. Reviewers will ask whether
TC-SHOT still helps, or hurts, when the gesture changes. v10 answers this with the **existing v8 source models and the
existing v8 / v9 selected configurations**. Nothing is trained; only the target streams change.

## What v10 does

1. Builds two deterministic stream sets from `data/recordings_v5.npz` (`tools/build_streams_v10.py`, `src/streams_v10.py`).
   Both use every frame of every recording exactly once, and streams never mix scenes:
   - `short`: each recording is cut into consecutive 8-16 s pieces (200-400 frames; a remainder under 200 frames is
     merged into the last piece). This gives 84 streams and 1,648 segments.
   - `long`: each segment is a whole recording. This gives 76 streams and 523 segments.

   Within a scene, the segments are put in random order so that two consecutive segments never have the same gesture.
   The order is cut into streams of about 240 s (at least 120 s), and frames are renumbered so each stream is continuous.
   The check stage compares the array-content digests of your build with the values fixed in `run_v10.py`, which I
   computed before any v10 run.
2. **source**: stores the predictions of each final v8 source model on the streams of its test scene. That is
   `runs_v8/a_main_src/<backbone>__<ref>__o<scene>__s<seed>`, with 2 backbones x 2 references x 4 scenes x 5 seeds,
   and both regimes, for 160 jobs.
3. **SHOT, TC-SHOT, NRC**: reruns the unchanged engines (`src/tta.py`, `src/tcshot.py`, `src/sfda_v9.py`) on the
   same streams. Each uses exactly the configuration and number of rounds selected in v8 or v9:
   `results_v8/selection_tta.json` for SHOT and TC-SHOT, `results_v9/selection_d.json` for NRC. Runs are
   transductive + inductive (alternating streams), 480 jobs in total.

   The only change to the engines is `src/v10.py`. The entry points `src/*_v10.py` take `--streams FILE`, and the
   engine reads that file instead of `recordings_v5.npz`. The engine's own split then returns the streams of the test
   scene, so TC-SHOT's temporal neighbours run along the streams, across gesture switches.
4. **analysis** (`src/aggregate_v10.py`) recomputes every metric from the saved predictions and the segment table.

The accuracies the engines print, and store in `result.json`, use a placeholder label (the first gesture of the
stream) and are **not** meaningful. Do not report them.

## Pre-registered evaluation (fixed before any v10 run)

- Window label: the majority gesture of the window's 100 frames.
- Primary metric: window accuracy over **all** windows of the test-scene streams. It uses the inductive predictions
  and causal smoothing over k = 5 windows of the same stream; the smoothing crosses gesture switches, as it would in
  deployment.
- Unit: (test scene, seed), averaged over 2 backbones x 2 references, giving 20 units.

| ID | Regime | Test | Supported if |
|---|---|---|---|
| P10-1 | short | TC-SHOT − SHOT, non-inferiority | lower end of the 95 % percentile bootstrap CI of the mean unit difference (10,000 resamples, RandomState(0)) > −1.0 pp |
| P10-2 | long | TC-SHOT − SHOT, superiority | mean unit difference > 0 and two-sided Wilcoxon p < 0.05 |

Secondary (reported without correction):
- TC-SHOT vs NRC and vs source, in both regimes.
- Accuracy on windows that span a switch, and on windows that do not.
- Command-level metrics. A command is issued after 3 identical consecutive smoothed predictions. The metrics are:
  segments recognised, latency from segment start, wrong commands per minute, and share of time with a wrong
  active command.
- Spearman correlation between the source flip rate and the TC-SHOT − SHOT gain (80 runs per regime).
- Transductive accuracy.

Whatever the outcome, the result goes into the paper.

## Install and run (inside radar_gesture_v4, next to run_v8.py / run_v9.py)

Copy `run_v10.py`, `00_START_HERE_v10.md`, `src/*.py` and `tools/*.py` from this overlay into the package, keeping the
folders. No existing file is overwritten: every v10 file is new.

```
python run_v10.py --stage check      # files, data sha256, v8 source runs, selections; builds + verifies the streams
python run_v10.py --stage unit       # stream builder, labels, command logic, Recordings / T.splits / entry patch
python run_v10.py --stage smoke      # 1 source run x {source, SHOT, TC-SHOT, NRC}, 1 round, short streams
python run_v10.py --stage all --jobs 3
python run_v10.py --stage pack       # -> v10_results.zip
```

| Stage | Expected | Jobs |
|---|---|---|
| check | `CHECK V10 PASSED`; `results_v10/streams_digest.json` | - |
| unit | `UNIT CHECK V10 PASSED` | - |
| smoke | `SMOKE TEST V10 PASSED` (each output on the 21 short streams of scene H1) | 4 |
| src | source predictions | 160 |
| tta | `480 adapted, 0 'no adaptation' ...` | 480 |
| analysis | `results_v10/RESULTS_V10.md`, `per_run_v10.csv`, `units_v10.json` | - |

Estimated time on the RTX 3090 with `--jobs 3`: 2-3 h.

## Rules

- Do not change the stream builder, seeds, configurations, smoothing, labels or evaluation. Do not touch `runs_v8/`,
  `runs_v9/`, `results_v8/` or `results_v9/`.
- If a stage fails, fix only what is needed to run it. Record every change in `CHANGES_v10.md` (file, reason, diff).
  Do not rerun or hand-pick runs.
- Return `v10_results.zip` via the transfer folder. If it is larger than 8 MiB, split it into 8 MiB parts and include
  `SHA256SUMS`.

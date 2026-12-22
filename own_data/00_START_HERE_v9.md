# v9 experiment package: read this first

**Purpose.** v9 adds the experiments a T-ITS reviewer is most likely to ask for, on top of the verified v8 results. Every primary comparison is pre-registered in `src/aggregate_v9.py`.

| Part | Question | Runs |
|---|---|---|
| **D** | Is TC-SHOT better than newer source-free methods (AaD, NRC, SAR)? They use the same v8 source models and the same windows. | 720 |
| **E** | What if the system is trained in **one** scene only? Single-scene transfer matrix (12 ordered scene pairs) plus SHOT / TC-SHOT. | 216 |
| **F** | Does TC-SHOT hold on a **public** dataset? Pantomime, 21 gestures, leave-one-environment-out over office / open / industrial / restaurant. Uses the median front end (Pantomime has no Doppler, so T-DASC is not possible). | 832 |
| **G** | v8 showed that a 1–2 min random stream prefix is not enough, because it contains only 2–3 gestures. Does a short **gesture routine** (every gesture for T/8 min, labels never given to the model) fix this? | 80 |

## 0. Hard rules

1. **Install into the own-data package** `radar_gesture_v4`. It already holds v5–v8, `runs_v8/` and `results_v8/`, which v9 reads.
   - Do not overwrite any existing file.
   - Never modify `runs/`, `runs_v5/` … `runs_v8/`, `results_v8/`, `data/recordings_v5.npz`, or the Pantomime download.
2. **Data.**
   - Own data: `data/recordings_v5.npz` only. Its SHA-256 is checked.
   - Pantomime: the copy already extracted in v4 at `data/external/pantomime/extracted/dataset_5_11_2020`. Do not download anything.
3. **Pickles are never loaded with plain pickle.** `tools/build_pantomime_v9.py` uses a restricted unpickler that allows only numpy array reconstruction and lists. Do not widen this allowlist. If files fail, report them; the build stops by itself if more than 1% fail.
4. **Do not change anything that defines the experiment:**
   - grids, rounds, fixed configurations, seeds;
   - splits and domains;
   - window rules;
   - the pre-registered comparisons.

   A necessary code fix must be made **before** the formal runs and recorded in `CHANGES_v9.md` (what, why, failing log). If a problem is found after formal runs have started, report it and re-run the affected runs from scratch.
5. **The test scene / environment is never touched during selection.** Target labels are read only to report accuracy.
6. **Do not ship checkpoints.** The `pack` stage excludes `best.pt`.

## 1. Install

```bash
cd /home/jt/projects/deep-learning/radar_gesture_v4
find . -name "*.py" -not -path "./runs*" | sort | xargs md5sum > ../md5_before_v9.txt
unzip -n ../v9_overlay.zip -d /tmp/v9 && cp -n -r /tmp/v9/v9_overlay/* .      # -n: never overwrite
```

Files added:
- `run_v9.py`
- `src/v9.py`, `src/train_v9.py`, `src/tta_v9.py`, `src/tcshot_v9.py`
- `src/sfda_v9.py`, `src/calib_v9.py`, `src/aggregate_v9.py`
- `tools/build_pantomime_v9.py`, `tools/setup_pantomime_v9.py`, `tools/unit_check_v9.py`

## 2. Stages (run in this order; every stage is resumable)

All commands are run from `radar_gesture_v4`. Pantomime stages work inside `../radar_gesture_pantomime` automatically.

| # | Command | What it does | Rough time |
|---|---|---|---|
| 1 | `python run_v9.py --stage check` | Files, data SHA-256, all 272 v8 checkpoints present, Pantomime folder present, CUDA | seconds |
| 2 | `python run_v9.py --stage unit` | Must print `UNIT CHECK V9 PASSED` (see below) | 1–2 min |
| 3 | `python run_v9.py --stage smoke --jobs 3` | Tiny run of every own-data code path; must print `SMOKE TEST V9 PASSED` | 10 min |
| 4 | `python run_v9.py --stage pm_build` | Converts Pantomime into `data/pantomime_v9.npz`, plus `data/pantomime_v9_summary.json` (counts, frames per trial, conditions, failures). **Read the summary** (see §3). | 5–20 min |
| 5 | `python run_v9.py --stage pm_setup` | Creates `../radar_gesture_pantomime` (the code of this package, with Pantomime constants in `src/data.py`) | seconds |
| 6 | `python run_v9.py --stage pm_unit` | Must print `UNIT CHECK V9 PASSED (pantomime)` | 1 min |
| 7 | `python run_v9.py --stage pm_smoke --jobs 3` | Must print `PANTOMIME SMOKE TEST V9 PASSED` | 10–20 min |
| 8 | `python run_v9.py --stage d_select --jobs 3` | 480 inner adaptation runs (AaD / NRC / SAR) | 2–4 h |
| 9 | `python run_v9.py --stage d_main --jobs 3` | 240 final runs on the v8 source models | 1–3 h |
| 10 | `python run_v9.py --stage e_src --jobs 3` | 72 single-scene source models (PN-GRU, median / T-DASC, 3 seeds) | 1–2 h |
| 11 | `python run_v9.py --stage e_adapt --jobs 3` | 144 SHOT / TC-SHOT runs | 1 h |
| 12 | `python run_v9.py --stage g_calib --jobs 3` | 80 gesture-routine runs | 0.5–1 h |
| 13 | `python run_v9.py --stage f_select_src --jobs 3` | 48 inner Pantomime source runs | 1–3 h |
| 14 | `python run_v9.py --stage f_main_src --jobs 3` | 40 final Pantomime source models | 3–8 h |
| 15 | `python run_v9.py --stage f_select_tta --jobs 3` | 444 inner Pantomime adaptation runs | 4–8 h |
| 16 | `python run_v9.py --stage f_main_tta --jobs 3` | 260 final Pantomime adaptation runs | 2–5 h |
| 17 | `python run_v9.py --stage analysis` | Writes `results_v9/RESULTS_V9.md` and `tables_v9.csv` | minutes |
| 18 | `python run_v9.py --stage pack` | Writes `v9_results.zip` (own + pantomime) | minutes |

**What the unit checks cover:**
- single-scene splits are isolated;
- the gesture routine contains all 8 gestures, budgets are nested, and reserved recordings are excluded from evaluation;
- **NRC and AaD losses are compared with an independent loop implementation.** This needs PyTorch and was not run before shipping, so a failure here is a real finding: report it and do not continue.
- Pantomime: all 4 environments have the same classes, evaluation windows are one per trial and aligned to trial boundaries, and input tensors are finite.

**Running the stages.** Stages 8–17 can be run in one go with `--stage all`, but only after stages 1–7 have passed. Use `--jobs 3`, as before; 4 is fine if GPU memory allows, but report what you used. The times above are rough guesses (Pantomime is larger than our data); record the actual elapsed time of every stage.

## 3. Pantomime: what to look at after `pm_build` (report it in `CHANGES_v9.md`)

The build stops by itself if:
- the folder depth is not `environment/distance/angle/speed/user/gesture/trial.pkl`;
- the 4 environments do not contain the same gesture set;
- more than 1% of files fail.

Copy these items from the summary into `CHANGES_v9.md`:
- `classes`: expected 21 gesture folders. If it is not 21 but the build passed, continue and report the number.
- `frames_per_trial` and `trials_per_recording`;
- `recordings_per_domain_class`, `trials_per_domain` and `conditions_per_domain`;
- `median_c0_by_domain_distance_folder`. Column 0 should be the range-like axis (about 1 m in the "1" folders). If it is clearly not about the folder distance, **stop and report**: the axis mapping would be wrong.
- `n_failed` and `failed_examples`.

## 4. Design notes (fixed, do not tune)

- **Part D.**
  - Uses the v8 inner models for selection and the v8 final models for the final runs; the windows are identical to v8.
  - Selection rule as v8: mean transductive accuracy on the 3 inner scenes over configuration × rounds 1–3, with "no adaptation" as a candidate.
  - Grids:

    | Method | Learning rate | Neighbourhood |
    |---|---|---|
    | AaD | {1e-4, 3e-4} | K ∈ {3, 5}; α = 1, β = 5 |
    | NRC | {1e-4, 3e-4} | (K, KK) ∈ {(3, 2), (5, 5)} |
    | SAR | {2.5e-4, 1e-3} | — (SGD + SAM, ρ = 0.05, E0 = 0.4 ln C, reset at EMA < 0.2) |

  - TC-SHOT numbers come from `runs_v8/a_main_tta`.
- **Part E.**
  - Train on scene i only (80/20 split per class), test on scene j.
  - Training recipe as v8 Part B (augmentation base, lr 1e-3, 60 epochs).
  - SHOT: lr 3e-4, 3 rounds. TC-SHOT: h = 2, filter on, lr 3e-4, 3 rounds.
- **Part F.**
  - Domains: 0 = office (primary), 1 = open (primary), 2 = industrial (supp), 3 = restaurant (supp). supp/open, occluded and multi_people are not used.
  - A recording is all trials of one (environment, distance, angle, speed, user, gesture), concatenated in trial order.
  - Every trial is mapped onto 50 frame slots, so one evaluation window = one trial (stride 50).
  - Points are [x = c1, y = c0, z = c2, v = 0].
  - Methods: source, AdaBN (PCT-4D only), TENT, SHOT, TC-SHOT, AaD, NRC, SAR, all selected with the v8 nested rule.
- **Part G.**
  - Uses the v8 final T-DASC models.
  - For every gesture, the first T/8 min of 2 reserved recordings are used, in a random gesture order (`RandomState(2000 + seed)`).
  - Budgets: T ∈ {1, 2, 5} min.
  - Evaluation: all other recordings of the scene, the same set for every T.

## 5. Return

Put the following into the transfer folder (中转):
1. `v9_results.zip`. If it is larger than about 90 MB, split it into 8 MiB parts and add the SHA-256 of every part.
2. A separate copy of `results_v9/RESULTS_V9.md` and of `data/pantomime_v9_summary.json`.
3. `CHANGES_v9.md`, which must contain:
   - environment (GPU, driver, CUDA, PyTorch, Python);
   - MD5 list before installation;
   - output of check, unit, smoke, pm_build (summary), pm_unit and pm_smoke;
   - the exact commands;
   - elapsed time per stage;
   - `--jobs` used;
   - every failure and re-run (keep failed logs);
   - every code change (or "none").

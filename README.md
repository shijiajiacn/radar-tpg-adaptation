# Label-free cross-scene adaptation of mmWave radar traffic-police gesture recognition

Code for the paper *"TC-SHOT: Temporally Consistent Source-Free Adaptation for Cross-Scene Traffic Police Gesture
Recognition Using Millimeter-Wave Radar"* (submitted to IEEE Transactions on Intelligent Transportation Systems).
by Jiajia Shi, Qingbo Xia, Weiping Ding, Quan Shi, Zhihuo Xu, Liu Chu and Robin Braun.

The dataset, TCG-Radar v1.0, is released separately on Zenodo under CC BY 4.0: https://doi.org/10.5281/zenodo.25526994.
The raw ADC files are not part of that release; `raw_adc_manifest.csv` in the record lists their sizes and checksums.

## Contents

| Folder | What |
|---|---|
| `processing_chain/` | Python port of the original MATLAB chain: raw ADC (TI IWR6843ISK + DCA1000EVM) → range/Doppler FFT → SOCA-CFAR → azimuth FFT → elevation MUSIC → point clouds; builds `recordings_v5.npz` and the radar cubes. `tools/selftest.py` checks it against a fixture frame. |
| `own_data/` | Own-data experiments (base package plus the versioned overlays v5–v14, merged; file names carry the version, so nothing overlaps): data loading, spatial references (median, T-DASC), backbones (PN-GRU, PCT-4D, RD/RA/fusion GRUs, re-implemented mmTPG-R and Tesla-R), adaptation methods (AdaBN, TENT, SHOT, NRC, AaD, SAR, ROID, TC-SHOT and ablations), orchestrators `run_v8.py` … `run_v14.py`, aggregators `src/aggregate_v*.py` and the analysis plans `00_START_HERE_v*.md`. |
| Pantomime | The same pipeline on the public Pantomime dataset (leave-one-environment-out, subject-disjoint) is set up from `own_data/tools/setup_pantomime_v9.py` and `build_pantomime_v9.py`, then run with `run_v9.py` / `run_v9b.py`. The Pantomime data must be obtained from its authors (Zenodo record 4459969). |
| `analysis/` | Scripts that produced derived numbers and figures of the paper, the decision-latency analysis, the number checker, and `independent_recompute/`, the independent scripts that recomputed every pre-registered test from the saved prediction streams. |

## Install

```bash
python -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt      # versions used for the paper (PyTorch with CUDA on an RTX 3090)
```

## Reproduce

1. **Point clouds.** Download `recordings_v5.npz` (sha256 `c01057a2…993ef9`) from the data record. It was built from the raw
   ADC files with `processing_chain/run_rebuild.py` (see its `00_START_HERE.md`); those files are not in the record.
2. **Experiments.** Copy `recordings_v5.npz` to `own_data/data/`. Then run each stage, from `check` to `analysis`, in
   order:

   ```bash
   cd own_data
   python run_v8.py --stage check
   python run_v8.py --stage all --jobs 3    # repeat for run_v9.py ... run_v14.py
   ```

   Each `00_START_HERE_v*.md` lists the stages, the expected output and the pre-registered tests.
3. **Without retraining.** The data record also contains every prediction stream and result file used in the paper
   (`predictions_and_results.tar`) and the final source models. The aggregators and the scripts in `analysis/`
   recompute all tables from them.

## Paper ↔ experiment map

| Paper | Experiment |
|---|---|
| LOSO main results, P1; representation study, P2/P3; random-prefix calibration, P4; mounting tilt; decision errors | v8 |
| NRC/AaD/SAR, P5; single-scene transfer, P6; Pantomime, P7; gesture routine, P8 | v9 (Pantomime subject-disjoint folds: v9b) |
| Streams with gesture switches, P9/P10 | v10 |
| ROID, P11; extended ROID grid, S11b | v11, v11b |
| Learning-rate sensitivity, S12a–c | v12 |
| 2-s windows, SNR-loss stress test, re-implemented networks, P12–P14 | v13 |
| Recordings never used in development (147 added recordings), P15–P16 | v14 (needs `recordings_670.npz` of the dataset release) |

## Notes

- Ranges are on the axis of the original processing scripts; the volunteers appear at 7–8 m. The `chain` field inside
  `recordings_v5.npz` still says "likely range-mirrored, unconfirmed"; that note predates the paper and is
  superseded by it.
- Versions v5–v7 are earlier development stages. Their code is kept because v8 and later build on it (`src/tta.py`, `src/tcshot.py`, …); none of their results is used in the paper.
- Each `run_v*.py` must be run from `own_data/`, with `data/recordings_v5.npz` in place; outputs go to `runs_v*/` and `results_v*/` (ignored by git).

## License

The code is released under the MIT License (see `LICENSE`). The dataset has its own licence, stated in its record. The re-implemented baselines follow the published descriptions of mm-TPG and
Tesla-Rapture; no code of those works is included.

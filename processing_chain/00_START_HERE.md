# Rebuild package (recordings_v5): read this first

**Purpose.** Regenerate the gesture point clouds directly from the raw ADC, using the full original MATLAB chain ported to Python. Raw ADC is the 528 BINs in `/mnt/e/xqb/Datapreprocessing/dataset/data`.

The ported chain is:
1. MTI;
2. range/Doppler FFT;
3. SOCA CFAR;
4. TDM phase compensation;
5. azimuth FFT;
6. elevation MUSIC;
7. x, y, z.

The package then does five things:
- checks the result against the v4 `recordings.npz`, frame by frame and point by point;
- builds a cleaned dataset `recordings_v5.npz` (format compatible with v4);
- saves per-frame radar-cube representations for the later "point cloud vs radar cube" experiments;
- adds the 40 recordings that v4 never included (靠边停车 H2/H3);
- recovers the missing velocities and drops the byte-identical duplicates.

CPU only, no training.

**Local evidence before shipping.** On the fixture frame (right turn / H1 / 1, frame 115), the ported chain reproduces all 13 original PCD points, x, y, z and v, to 1e-15. The ADC check package already showed that the range–Doppler cells match on 427 held-out recordings (median frame F1 = 1.0).

## 0. Hard rules

1. **The raw tree is read-only.** Code opens BINs with `rb` only. `--out` must be on the Linux disk, outside the raw tree; the script refuses otherwise. It needs about 5–8 GB.
2. **Never modify `radar_gesture_v4/data/recordings.npz`.** It is only a reference. Load it with `allow_pickle=False`, as the code already does.
3. **Do not change any of the following:**
   - the CFAR variants;
   - the alpha grid (11.000–13.500, step 0.005);
   - the plateau-midpoint selection rule;
   - the range crop (bins 72–95);
   - the duplicate rule (keep the lowest recording number in each SHA-256 group);
   - the pre-registered criteria in §3.

   Any needed code fix goes into `CHANGES_rebuild.md` before formal runs, with the reason and the failing log kept.
4. **Do not return the `cube/` folder.** It is large and stays on the server. Return only the two zips from §4.

## 1. Files

| File | Role |
|---|---|
| `run_rebuild.py` | Entry point. Stages: `selftest`, `calibrate`, `rebuild`, `compare`, `assemble`, `summary`, `pack`; `all` runs calibrate → pack. |
| `src/adc.py` | Decoder (I − jQ) and constants. Identical to the ADC check package. |
| `src/chain.py` | Full port of `main4xyzvxunhuan.m` and its sub-functions. |
| `src/stages.py` | The stages. |
| `tools/selftest.py` | Fixture reproduction and a synthetic end-to-end run of all stages. |

**Notes on the port** (all kept as in the MATLAB source on purpose):
- `applyVmaxExtend` is 0 because the 3T4R virtual array has no redundant element.
- Azimuth uses the last array column, as the MATLAB loop leaves it.
- The frequency grid is `linspace(-π, π, 180)`.
- The Doppler compensation index is 1-based.
- A frame is dropped where MATLAB's try/catch would drop it, i.e. when no spectral peak is found.

## 2. Run

```bash
cd rebuild_v5data
../.venv/bin/python run_rebuild.py --stage selftest            # must end with SELFTEST PASSED
OUT=/home/jt/projects/deep-learning/rebuild_v5_out              # Linux disk, not /mnt/e
../.venv/bin/python run_rebuild.py --stage rebuild --limit 2 --out /tmp/rb_smoke \
    --raw-root /mnt/e/xqb/Datapreprocessing/dataset/data       # smoke only; needs a calibration first, see below
```

**Smoke test.** First run `calibrate` with `--out /tmp/rb_smoke`. Then run `rebuild --limit 2`. Check that two `cube/*.npz` files appear, then delete `/tmp/rb_smoke`.

**Formal run:**

```bash
../.venv/bin/python -u run_rebuild.py --stage all --out "$OUT" \
    --raw-root /mnt/e/xqb/Datapreprocessing/dataset/data \
    --npz ../radar_gesture_v4/data/recordings.npz --workers 6 2>&1 | tee rebuild.log
```

**Timing.**
- calibrate: a few minutes.
- rebuild: one sequential read of about 233 GB, roughly 35–60 min on the HDD. CPU is about 5–15 ms per frame per worker. With 6 workers it should stay disk-bound; lower `--workers` if the HDD thrashes.
- compare and assemble: about 10–20 min.

**What each stage does.**

**calibrate.** It uses all v4 right turn / H1 recordings and all point-cloud frames with finite values. For each CFAR variant (`SOCA_cm` = column-major split of the training window as MATLAB stores it; `SOCA_doppler`) and each alpha, it counts the frames whose detected cell set equals the old cell set exactly. It picks the variant with the most exact frames, and the midpoint of its maximal alpha plateau.

**rebuild.** For every BIN and every complete frame it saves `cube/NNNN.npz` with:
- `frames` and `status`:
  - 0 = all-zero frame;
  - 1 = no detection;
  - 2 = dropped by the MATLAB try/catch rule;
  - 3 = points written.
- `points` [M, 8]: x, y, z, v, frame, snr_db, amp_db, range_bin.
- `rd_db` [F, 24, 96]: float16 range–Doppler map after MTI, range bins 72–95.
- `ra_db` [F, 24, 64]: float16 range–azimuth map. It uses the 8-element azimuth row, is TDM-compensated and is summed over Doppler.

It also computes the whole-file SHA-256 in the same pass.

**compare.** For each of the 486 v4 recordings, frame by frame, it computes:
- cell-set F1;
- exact-frame fraction;
- presence agreement: v4 has a PCD frame if and only if the rebuild has points;
- x, y, z and v differences on exactly matched frames.

Frames with non-finite v4 values cannot be scored and are counted separately.

**assemble.** It writes `recordings_v5.npz`:
- **Recordings included:** every raw recording, minus SHA-256 duplicates.
- **Same arrays as v4:** `points` (x, y, z, v, frame), `rec_ptr`, `classes` (same order as v4), `label`, `group`, `rec_id`.
- **Added arrays:**
  - `point_snr_db`, `point_amp_db`, `point_range_bin`;
  - `sha256`, `source_file`, `cube_id`;
  - `v4_index` (−1 = not in v4), `v4_source_confirmed`;
  - `full_frames`;
  - `chain`, a JSON string.
- **Coordinates** are exactly the old MATLAB/PCD axis convention. The range axis is probably mirrored, but this is not yet confirmed and is deliberately not changed here.

**summary** writes `RESULTS_REBUILD.md`.

## 3. Pre-registered criteria (do not change)

- **Chain reproduced:** over the 486 v4 recordings, the median of the per-recording median frame F1 is at least 0.9, and the median xyz difference on matched frames is below 1e-4 m.
- **Per recording, SOURCE_CONFIRMED:** median frame F1 ≥ 0.9. This replaces the weaker frame-retrieval test for the 41 NOT_PAIRED and 2 UNTESTABLE recordings of the ADC check.

Report every number as it comes out. Failures are valid results.

## 4. Return to 中转

1. `rebuild_results.zip`. It holds:
   - all CSV, JSON and MD files;
   - the execution log;
   - `CHANGES_rebuild.md`.
2. `recordings_v5.zip`, the cleaned dataset. It should be well under 100 MB; if it is larger, split it into 8 MiB parts as before.
3. A separate copy of `RESULTS_REBUILD.md`.

`CHANGES_rebuild.md` must contain:
- the environment;
- the self-test output;
- the exact commands;
- the elapsed time per stage;
- free disk space before and after;
- every failure or code change (or "none").

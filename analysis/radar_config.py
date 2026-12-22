"""Radar configuration as used by the verified Python chain (experiments/rebuild_v5data/src/adc.py, from ConfigureParameter.m)."""
C = 299792458.0; N = 96; FS, SLOPE, START, RAMP, IDLE = 2.95e6, 54.725e12, 60.75e9, 60e-6, 30e-6
B = N / FS * SLOPE; DR = C / (2 * B); TF = (RAMP + IDLE) * 3 * N; FC = RAMP * SLOPE / 2 + START + N / FS; DV = (C / FC) / (2 * TF)
print(f"start {START/1e9:.2f} GHz; slope {SLOPE/1e12:.3f} MHz/us; ramp {RAMP*1e6:.0f} us; idle {IDLE*1e6:.0f} us; fs {FS/1e6:.2f} Msps; samples {N}; loops {N} x 3 TX")
print(f"sampled bandwidth {B/1e9:.5f} GHz -> {B/1e9:.2f}; ramp sweep {RAMP*SLOPE/1e9:.2f} GHz")
print(f"range bin {DR:.5f} m -> {100*DR:.1f} cm; max range {N*DR:.3f} m -> {N*DR:.1f}")
print(f"velocity bin {DV:.5f} m/s -> {DV:.3f}; max |v| {N/2*DV:.3f} m/s -> {N/2*DV:.2f}; chirp-loop time {TF*1e3:.2f} ms")
print("master thesis of the data collector (2026): radar 1 m above ground; volunteers 5-8 m; interferer 0.8 m/s; bandwidth 1.8 GHz; frame period 40 ms")

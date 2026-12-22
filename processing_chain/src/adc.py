"""ADC decoding and a Python re-implementation of the local MATLAB chain (main4xyzvxunhuan.m):
AdcDataRead -> slow-time first difference (MTI) -> rdFFT (MATLAB hanning, 4/N scaling, fftshift on Doppler)
-> incoherent_accumulation (sum |.| over 12 channels / sqrt(12)) -> 2-D CFAR (variants, threshold swept).
Conventions follow ZHJ_ADC_HANDOFF_FOR_CLAUDE.md section 2-3 (I - jQ, 1-based frame numbers)."""
import numpy as np

C = 299792458.0
N = 96                      # fast-time samples = loops per TX = range bins = Doppler bins
FS, SLOPE, START, RAMP, IDLE = 2.95e6, 54.725e12, 60.75e9, 60e-6, 30e-6
VALID_B = N / FS * SLOPE
DR = C / (2 * VALID_B)                              # 0.08416969 m
FC = RAMP * SLOPE / 2 + START + N / FS              # kept exactly as ConfigureParameter.m (unit slip, negligible)
TF = (RAMP + IDLE) * 3 * N                          # 25.92 ms
DV = (C / FC) / (2 * TF)                            # 0.09268907 m/s
FRAME_BYTES = N * 3 * 4 * N * 4                     # 442368
MW = 0.5 * (1 - np.cos(2 * np.pi * np.arange(1, N + 1) / (N + 1)))   # MATLAB hanning(N), no zero end-points


def decode(buf):
    """One frame of raw bytes -> complex64 [96 loops, 3 TX slots, 4 RX, 96 fast-time], I - jQ."""
    w = np.frombuffer(buf, dtype="<i2").astype(np.float32).reshape(-1, 4)
    return (w[:, :2] - 1j * w[:, 2:]).astype(np.complex64).reshape(N, 3, 4, N)


def encode(iq):
    """Inverse of decode (used only by the self-test)."""
    s = np.asarray(iq).reshape(-1, 2)
    return np.concatenate([np.rint(s.real), np.rint(-s.imag)], axis=1).astype("<i2").tobytes()


def read_frame(path, f1):
    """1-based frame f1 -> bytes, or None if the file has no complete frame f1."""
    with open(path, "rb") as fh:
        fh.seek((f1 - 1) * FRAME_BYTES)
        b = fh.read(FRAME_BYTES)
    return b if len(b) == FRAME_BYTES else None


def matlab_cube(iq):
    """[loop, tx, rx, fast] -> MATLAB RawData layout [fast, loop, channel], channel = tx*4 + rx."""
    return iq.reshape(N, 12, N).transpose(2, 0, 1)


def mti(x):
    y = x.copy()
    y[:, :-1] = x[:, 1:] - x[:, :-1]                # last loop kept, as in the MATLAB in-place loop
    return y


def rd(x):
    r = np.fft.fft(x * MW[:, None, None], axis=0) * 4 / N
    return np.fft.fftshift(np.fft.fft(r * MW[None, :, None], axis=1), axes=1) * 4 / N


def acc_map(buf):
    """Raw frame bytes -> accumulated magnitude map [96 range bins, 96 Doppler idx]; Doppler bin k = idx - 48."""
    return np.abs(rd(mti(matlab_cube(decode(buf))))).sum(2) / np.sqrt(12)


def static_profile(buf):
    """Range profile without MTI: mean |range FFT|^2 over loops and channels, dB."""
    r = np.fft.fft(matlab_cube(decode(buf)) * MW[:, None, None], axis=0)
    return 10 * np.log10((np.abs(r) ** 2).mean(axis=(1, 2)) + 1e-12)


def motion_profile(buf):
    r = np.fft.fft(mti(matlab_cube(decode(buf))) * MW[:, None, None], axis=0)
    return 10 * np.log10((np.abs(r) ** 2).mean(axis=(1, 2)) + 1e-12)


# ---------------- CFAR ----------------
TRAIN, GUARD = (8, 4), (8, 4)   # (range, Doppler) cells on each side, as in main4xyzvxunhuan.m
VARIANTS = ("CA", "SOCA_range", "SOCA_doppler")


def _kernels():
    dr = np.arange(N); dr = np.where(dr > N // 2, dr - N, dr)
    R, D = np.meshgrid(dr, dr, indexing="ij")
    big = (np.abs(R) <= TRAIN[0] + GUARD[0]) & (np.abs(D) <= TRAIN[1] + GUARD[1])
    small = (np.abs(R) <= GUARD[0]) & (np.abs(D) <= GUARD[1])
    tr = big & ~small
    masks = {"all": tr, "r-": tr & (R < 0), "r+": tr & (R > 0), "d-": tr & (D < 0), "d+": tr & (D > 0)}
    return {k: (np.conj(np.fft.fft2(m.astype(float))), m.sum()) for k, m in masks.items()}


KER = _kernels()


def noise_estimates(A):
    """Circular (wrap-around, as CFAR_2D.m's repmat padding) training-cell means for each variant."""
    FA = np.fft.fft2(A)
    mean = {k: np.fft.ifft2(FA * K).real / n for k, (K, n) in KER.items()}
    return {"CA": mean["all"], "SOCA_range": np.minimum(mean["r-"], mean["r+"]),
            "SOCA_doppler": np.minimum(mean["d-"], mean["d+"])}


def pcd_cells(pts):
    """Old point rows [x, y, z, v, ...] -> set of (range bin, Doppler idx) cells and max grid residuals."""
    r = np.linalg.norm(pts[:, :3].astype(np.float64), axis=1)
    rb, db = r / DR, pts[:, 3].astype(np.float64) / DV
    ri, di = np.rint(rb).astype(int), np.rint(db).astype(int) + N // 2
    res = (float(np.abs(rb - np.rint(rb)).max()), float(np.abs(db - np.rint(db)).max())) if len(pts) else (0.0, 0.0)
    return set(zip(ri.tolist(), di.tolist())), res

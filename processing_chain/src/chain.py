"""Full Python port of main4xyzvxunhuan.m from the raw frame to the point cloud:
MTI -> rdFFT -> incoherent accumulation -> 2-D SOCA CFAR -> TDM Doppler compensation (applyVmaxExtend is 0
because the 3T4R virtual array has no redundant element) -> azimuth FFT (180 points, last array column, as the
MATLAB loop leaves it) -> elevation MUSIC (2 elements, 1 snapshot) -> x, y, z.
A frame is dropped exactly where MATLAB's try/catch would drop it (no spectral peak found)."""
import numpy as np
from .adc import DR, DV, N, MW, decode, matlab_cube, mti

NFFT_A = 180
FREQ = np.linspace(-np.pi, np.pi, NFFT_A)          # MATLAB freqGrids (spacing 2*pi/179, kept as in source)
THETA = np.linspace(-90, 90, NFFT_A)                # cfgDOA.thetaGrids
A_ELE = np.stack([np.ones(NFFT_A), np.exp(1j * np.pi * np.sin(np.deg2rad(THETA)))])   # 2 x 180 steering

# training-cell halves; CFAR variants ------------------------------------------------------------
_dr = np.arange(N); _dr = np.where(_dr > N // 2, _dr - N, _dr)
_R, _D = np.meshgrid(_dr, _dr, indexing="ij")
_TR = ((np.abs(_R) <= 16) & (np.abs(_D) <= 8)) & ~((np.abs(_R) <= 8) & (np.abs(_D) <= 4))
_HALF = {
    # column-major order of the training window split in two (MATLAB stores training cells column by column)
    "SOCA_cm": (_TR & ((_D < 0) | ((_D == 0) & (_R < 0))), _TR & ((_D > 0) | ((_D == 0) & (_R > 0)))),
    "SOCA_doppler": (_TR & (_D < 0), _TR & (_D > 0)),
}
_K = {v: [(np.conj(np.fft.fft2(h.astype(float))), h.sum()) for h in hs] for v, hs in _HALF.items()}


def noise(A, variant):
    FA = np.fft.fft2(A)
    (k1, n1), (k2, n2) = _K[variant]
    return np.minimum(np.fft.ifft2(FA * k1).real / n1, np.fft.ifft2(FA * k2).real / n2)


_W_R = MW[None, None, :]
_W_D = MW[:, None, None]


def rd_cube(buf):
    """Same maths as MATLAB (MTI along loops, range FFT, Doppler FFT, 4/N scalings), computed in the contiguous
    layout [loop, channel, fast] and returned as [range, doppler idx, channel]."""
    w = np.frombuffer(buf, dtype="<i2").astype(np.float64).reshape(-1, 4)
    x = (w[:, :2] - 1j * w[:, 2:]).reshape(N, 12, N)            # [loop, ch = slot*4 + rx, fast], I - jQ
    y = x.copy(); y[:-1] = x[1:] - x[:-1]                         # MTI, last loop kept
    r = np.fft.fft(y * _W_R, axis=2) * 4 / N
    d = np.fft.fftshift(np.fft.fft(r * _W_D, axis=0), axes=0) * 4 / N
    return d.transpose(2, 0, 1)


def findpeaks(p):
    """MATLAB findpeaks indices: interior strict local maxima; a flat peak reports its first index."""
    p = np.asarray(p); n = len(p)
    if n < 3: return []
    starts = np.r_[0, np.nonzero(p[1:] != p[:-1])[0] + 1]
    ends = np.r_[starts[1:] - 1, n - 1]
    v = p[starts]
    k = np.arange(1, len(v) - 1)
    ok = (v[k] > v[k - 1]) & (v[k] > v[k + 1])
    return starts[k[ok]].tolist()


def _argmax_last(p, idx):
    v = p[idx]; m = v.max()
    return [i for i, x in zip(idx, v) if x == m][-1]          # stable ascending sort, take the end


def doa(sig12, dj):
    """sig12: 12 channel values (ch = slot*4 + rx) at Doppler idx dj (0-based). Returns (az, el) or None."""
    dphi = 2 * np.pi * ((dj + 1) - N / 2) / (3 * N)            # MATLAB dopplerIdx is 1-based
    s = sig12.reshape(3, 4) * np.exp(-1j * dphi * np.arange(3))[:, None]
    space = np.zeros((8, 2), complex)
    space[0:4, 0], space[4:8, 0], space[2:6, 1] = s[0], s[1], s[2]
    spec = np.fft.fftshift(np.fft.fft(space, NFFT_A, axis=0), axes=0) * 2 / NFFT_A   # [180, 2]
    p = np.abs(spec[:, 1])                                       # azidoaOut from the last loop iteration
    if p.sum() == 0: return None
    pk = findpeaks(p)
    if not pk: return None
    ia = _argmax_last(p, pk)
    az = np.rad2deg(np.arcsin(FREQ[ia] / np.pi))
    v = spec[ia, :][:, None]
    w, V = np.linalg.eigh(v @ v.conj().T)
    en = V[:, [0]]                                               # eigenvector of the smallest eigenvalue
    q = np.abs(1.0 / (np.abs(A_ELE.conj().T @ en)[:, 0] ** 2))
    pk = findpeaks(q)
    if not pk: return None
    el = THETA[_argmax_last(q, pk)]
    return az, el


def frame_points(buf, variant, alpha):
    """-> (points [n, 7]: x, y, z, v, snr_db, amp_db, range_bin) or None if MATLAB would write no PCD,
    plus the accumulated map A for representations."""
    D = rd_cube(buf)
    A = np.abs(D).sum(2) / np.sqrt(12)
    ne = noise(A, variant)
    det = A > alpha * ne
    if not det.any(): return None, D, A
    dj, ri = np.nonzero(det.T)                                   # MATLAB find(): column-major order
    pts = []
    for r_, d_ in zip(ri, dj):
        o = doa(D[r_, d_, :], d_)
        if o is None: return None, D, A                          # try/catch drops the whole frame
        az, el = np.deg2rad(o[0]), np.deg2rad(o[1])
        rng = r_ * DR
        pts.append([rng * np.cos(el) * np.sin(az), rng * np.cos(el) * np.cos(az), rng * np.sin(el), (d_ - N // 2) * DV,
                     20 * np.log10(A[r_, d_] / max(ne[r_, d_], 1e-30)), 20 * np.log10(A[r_, d_] + 1e-30), r_])
    return np.array(pts), D, A

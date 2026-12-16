"""Signal processing: RGB traces -> pulse signal -> heart rate.

Methods implemented:
  - GREEN : normalised green channel (simplest baseline, Verkruysse 2008)
  - CHROM : chrominance method (de Haan & Jeanne 2013)
  - POS   : plane-orthogonal-to-skin (Wang et al. 2017)  <- our main method

All functions take `rgb` as an (N, 3) float array in R, G, B order,
sampled uniformly at `fs` Hz.
"""
from __future__ import annotations

import numpy as np
from scipy import signal
from scipy.ndimage import uniform_filter1d

# Heart-rate search band: 42-210 bpm covers rest and post-exercise.
HR_LO_HZ = 0.7
HR_HI_HZ = 3.5


# --------------------------------------------------------------------------
# Pre-processing
# --------------------------------------------------------------------------
def fill_gaps(t: np.ndarray, rgb: np.ndarray) -> np.ndarray:
    """Linearly interpolate rows that are NaN (frames with no face)."""
    rgb = rgb.copy()
    valid = ~np.isnan(rgb).any(axis=1)
    if valid.sum() < 2:
        raise ValueError("fewer than 2 frames with a usable face region")
    for c in range(3):
        rgb[~valid, c] = np.interp(t[~valid], t[valid], rgb[valid, c])
    return rgb


def resample_uniform(t: np.ndarray, rgb: np.ndarray, fs: float):
    """Resample an irregularly-timed trace onto a uniform grid.

    Phones (especially budget Android) often record variable frame rate,
    so we never assume frame i is at i/fps: we use real timestamps.
    """
    t_u = np.arange(t[0], t[-1], 1.0 / fs)
    out = np.empty((len(t_u), 3))
    for c in range(3):
        out[:, c] = np.interp(t_u, t, rgb[:, c])
    return t_u, out


def bandpass(x: np.ndarray, fs: float, lo: float = HR_LO_HZ,
             hi: float = HR_HI_HZ, order: int = 3) -> np.ndarray:
    hi = min(hi, 0.45 * fs)  # stay under Nyquist for very low fps
    sos = signal.butter(order, [lo, hi], btype="bandpass", fs=fs, output="sos")
    return signal.sosfiltfilt(sos, x, axis=0)


def _overlap_add(n: int, fs: float, win_sec: float, fn) -> np.ndarray:
    """Run `fn(start, end) -> 1-D window signal` over sliding windows and
    overlap-add the results with a Hann taper."""
    w = max(int(round(win_sec * fs)), 2)
    out = np.zeros(n)
    if n < w:
        return fn(0, n) - np.mean(fn(0, n))
    hop = max(w // 2, 1)
    taper = np.hanning(w)
    for s in range(0, n - w + 1, hop):
        seg = fn(s, s + w)
        out[s:s + w] += (seg - seg.mean()) * taper
    return out


# --------------------------------------------------------------------------
# Pulse extraction methods
# --------------------------------------------------------------------------
def green(rgb: np.ndarray, fs: float) -> np.ndarray:
    g = rgb[:, 1]
    g_norm = g / uniform_filter1d(g, size=max(int(fs * 1.6), 3), mode="nearest") - 1.0
    return bandpass(g_norm, fs)


def chrom(rgb: np.ndarray, fs: float, win_sec: float = 1.6) -> np.ndarray:
    base = uniform_filter1d(rgb, size=max(int(fs * win_sec), 3), axis=0, mode="nearest")
    cn = rgb / base
    x = 3.0 * cn[:, 0] - 2.0 * cn[:, 1]
    y = 1.5 * cn[:, 0] + cn[:, 1] - 1.5 * cn[:, 2]
    xf = bandpass(x, fs)
    yf = bandpass(y, fs)

    def window(s, e):
        sx, sy = np.std(xf[s:e]), np.std(yf[s:e])
        alpha = sx / sy if sy > 1e-12 else 0.0
        return xf[s:e] - alpha * yf[s:e]

    return bandpass(_overlap_add(len(rgb), fs, win_sec, window), fs)


def pos(rgb: np.ndarray, fs: float, win_sec: float = 1.6) -> np.ndarray:
    proj = np.array([[0.0, 1.0, -1.0], [-2.0, 1.0, 1.0]])

    def window(s, e):
        c = rgb[s:e]
        cn = c / c.mean(axis=0)
        sx = cn @ proj.T  # (w, 2)
        s0, s1 = sx[:, 0], sx[:, 1]
        alpha = s0.std() / s1.std() if s1.std() > 1e-12 else 0.0
        return s0 + alpha * s1

    return bandpass(_overlap_add(len(rgb), fs, win_sec, window), fs)


METHODS = {"pos": pos, "chrom": chrom, "green": green}


# --------------------------------------------------------------------------
# Heart-rate estimation
# --------------------------------------------------------------------------
def spectrum(x: np.ndarray, fs: float, seg_sec: float = 10.0):
    """Welch power spectrum, zero-padded for ~0.1 bpm frequency grid."""
    nperseg = min(len(x), int(seg_sec * fs))
    nfft = max(2 ** int(np.ceil(np.log2(fs * 60 / 0.1))), nperseg)
    f, p = signal.welch(x, fs=fs, nperseg=nperseg, noverlap=nperseg // 2,
                        nfft=nfft, detrend="constant")
    return f, p


def estimate_hr(x: np.ndarray, fs: float, lo: float = HR_LO_HZ,
                hi: float = HR_HI_HZ):
    """Return (hr_bpm, snr_db, freqs, psd).

    SNR follows de Haan 2013: power within +-0.1 Hz of the peak and its
    first harmonic, versus everything else in the heart-rate band.
    A low SNR means the peak is not clearly above noise -> less trustworthy.
    """
    f, p = spectrum(x, fs)
    band = (f >= lo) & (f <= min(hi, 0.45 * fs))
    if not band.any() or p[band].max() <= 0:
        return float("nan"), float("nan"), f, p
    idx = np.flatnonzero(band)
    k = idx[np.argmax(p[idx])]
    # parabolic interpolation around the peak for sub-bin accuracy
    if 0 < k < len(p) - 1:
        a, b, c = p[k - 1], p[k], p[k + 1]
        denom = a - 2 * b + c
        shift = 0.5 * (a - c) / denom if denom != 0 else 0.0
    else:
        shift = 0.0
    f0 = f[k] + shift * (f[1] - f[0])

    sig_mask = (np.abs(f - f0) <= 0.1) | (np.abs(f - 2 * f0) <= 0.2)
    wide = (f >= lo) & (f <= min(2 * f0 + 0.3, 0.45 * fs))
    s_pow = p[sig_mask & wide].sum()
    n_pow = p[~sig_mask & wide].sum()
    snr = 10 * np.log10(s_pow / n_pow) if n_pow > 0 else float("inf")
    return float(f0 * 60.0), float(snr), f, p


def windowed_hr(x: np.ndarray, fs: float, win_sec: float = 10.0,
                step_sec: float = 1.0) -> np.ndarray:
    """HR in sliding windows. A large spread means the reading is unstable."""
    w, step = int(win_sec * fs), int(step_sec * fs)
    if len(x) < w:
        return np.array([estimate_hr(x, fs)[0]])
    return np.array([estimate_hr(x[s:s + w], fs)[0]
                     for s in range(0, len(x) - w + 1, step)])

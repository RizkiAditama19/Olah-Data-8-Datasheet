"""Stage 4a — Frequency & Time-Frequency Analysis (Bab 3 Modul SPS & Bab 03 Slide Akademik).

Implements:
- Direct O(N^2) DFT & IDFT (for mathematical verification)
- Windowed one-sided FFT (rectangular, hann, hamming, blackman) with exact DC/Nyquist scaling & coherent gain
- Honest separation of physical resolution (df = fs / N_data) vs zero-padded grid spacing (fs / NFFT)
- Parseval energy theorem verification
- Welch PSD (nperseg, overlap)
- STFT Spectrogram (blocked on async/voltage axes per capability matrix)
"""

from __future__ import annotations

from typing import Any, Dict, Optional
import numpy as np
from scipy import signal as sp_signal

from .capabilities import get_capability, require_capability


def dft_direct(x: np.ndarray) -> np.ndarray:
    """Direct O(N^2) DFT matching NumPy forward convention: X[k] = sum_n x[n] e^(-j 2 pi k n / N)."""
    arr = np.asarray(x, dtype=np.float64)
    if arr.ndim != 1 or len(arr) == 0:
        raise ValueError("Input to dft_direct must be a non-empty 1D array.")
    if not np.all(np.isfinite(arr)):
        raise ValueError("Input to dft_direct must be finite.")
    n = len(arr)
    idx = np.arange(n, dtype=np.float64)
    k = idx[:, None]
    w = np.exp(-2j * np.pi * k * idx[None, :] / n)
    return w @ arr


def idft_direct(X: np.ndarray) -> np.ndarray:
    """Direct O(N^2) IDFT: x[n] = (1/N) sum_k X[k] e^(+j 2 pi k n / N)."""
    arr = np.asarray(X, dtype=np.complex128)
    n = len(arr)
    idx = np.arange(n, dtype=np.float64)
    k = idx[:, None]
    w = np.exp(2j * np.pi * k * idx[None, :] / n)
    return (w @ arr) / float(n)


def get_window(name: str, n: int, periodic: bool = True) -> np.ndarray:
    """Generate spectral analysis window (hann, hamming, blackman, rectangular)."""
    wname = (name or "hann").lower().strip()
    if n <= 1:
        return np.ones(max(1, n), dtype=np.float64)
    sym = not periodic
    if wname in ("rect", "rectangular", "boxcar"):
        return np.ones(n, dtype=np.float64)
    if wname == "hann":
        return sp_signal.windows.hann(n, sym=sym)
    if wname == "hamming":
        return sp_signal.windows.hamming(n, sym=sym)
    if wname == "blackman":
        return sp_signal.windows.blackman(n, sym=sym)
    raise ValueError(f"Unsupported window '{name}'. Expected rectangular/hann/hamming/blackman.")


def parseval_check(x_windowed: np.ndarray, X_full: np.ndarray) -> Dict[str, float]:
    """Verify Parseval's energy theorem: sum |xw[n]|^2 == (1/NFFT) sum |X[k]|^2."""
    e_time = float(np.sum(np.abs(x_windowed) ** 2))
    nfft = len(X_full)
    e_freq = float(np.sum(np.abs(X_full) ** 2) / float(nfft)) if nfft > 0 else 0.0
    rel_err = abs(e_time - e_freq) / max(e_time, 1e-15)
    return {
        "time_energy": e_time,
        "freq_energy": e_freq,
        "relative_error": float(rel_err),
        "passed": bool(rel_err < 1e-10),
    }


def compute_fft_analysis(
    x: np.ndarray,
    dataset_id: str = "",
    fs: Optional[float] = 1.0,
    window_name: str = "hann",
    nfft: Optional[int] = None,
    detrend_linear: bool = True,
) -> Dict[str, Any]:
    """Compute windowed one-sided FFT, resolution metrics, and Parseval verification."""
    freq_unit = "Hz"
    if dataset_id:
        cap = require_capability(dataset_id, "fft")
        freq_unit = cap.freq_unit
        if fs is None:
            fs = cap.fs

    arr = np.asarray(x, dtype=np.float64)
    if arr.ndim != 1 or len(arr) < 2:
        raise ValueError("FFT requires a 1D signal with at least 2 samples.")
    if not np.all(np.isfinite(arr)):
        raise ValueError("Input contains NaN/Inf; run Stage 2 cleaning first.")

    fs_eff = float(fs) if (fs is not None and fs > 0) else 1.0
    n_data = len(arr)
    x_proc = sp_signal.detrend(arr, type="linear") if detrend_linear else arr.copy()

    w = get_window(window_name, n_data, periodic=True)
    xw = x_proc * w
    coherent_gain = float(np.sum(w) / n_data)

    nfft_eff = max(n_data, int(nfft)) if (nfft is not None and nfft > 0) else n_data

    # Full FFT for Parseval theorem
    X_full = np.fft.fft(xw, n=nfft_eff)
    parseval = parseval_check(xw, X_full)

    # One-sided rFFT with proper DC & Nyquist scaling (Slide 99 & 114)
    X_r = np.fft.rfft(xw, n=nfft_eff)
    freqs = np.fft.rfftfreq(nfft_eff, d=1.0 / fs_eff)
    w_sum = float(np.sum(w))
    amp = np.abs(X_r) / max(w_sum, 1e-12)
    if nfft_eff % 2 == 0:
        if len(amp) > 2:
            amp[1:-1] *= 2.0
    else:
        if len(amp) > 1:
            amp[1:] *= 2.0

    amp_db = 20.0 * np.log10(np.maximum(amp, 1e-12))

    # Dominant frequency (excluding DC bin 0 if len > 1)
    if len(amp) > 1:
        dom_idx = int(np.argmax(amp[1:]) + 1)
    else:
        dom_idx = 0
    dom_freq = float(freqs[dom_idx])

    physical_df = fs_eff / float(n_data)
    grid_df = fs_eff / float(nfft_eff)

    return {
        "freqs": freqs,
        "amplitude": amp,
        "amplitude_db": amp_db,
        "freq_unit": freq_unit,
        "fs": fs_eff,
        "n_data": n_data,
        "nfft": nfft_eff,
        "physical_resolution_df": float(physical_df),
        "grid_spacing_df": float(grid_df),
        "nyquist": float(0.5 * fs_eff),
        "window_name": window_name,
        "coherent_gain": coherent_gain,
        "dominant_freq": dom_freq,
        "dominant_amplitude": float(amp[dom_idx]),
        "parseval": parseval,
        "zero_padding_note": (
            f"Physical resolution df = {physical_df:.6g} {freq_unit} (fixed by N_data={n_data}); "
            f"zero-padding grid spacing = {grid_df:.6g} {freq_unit} (NFFT={nfft_eff}). "
            "Zero-padding interpolates the DTFT grid and does NOT increase physical resolution."
        ),
    }


def compute_welch_psd(
    x: np.ndarray,
    dataset_id: str = "",
    fs: Optional[float] = 1.0,
    window_name: str = "hann",
    nperseg: Optional[int] = None,
    overlap_ratio: float = 0.5,
) -> Dict[str, Any]:
    """Compute Welch Power Spectral Density (Modul Section 3.4)."""
    freq_unit = "Hz"
    if dataset_id:
        cap = require_capability(dataset_id, "fft")
        freq_unit = cap.freq_unit
        if fs is None:
            fs = cap.fs

    arr = np.asarray(x, dtype=np.float64)
    n = len(arr)
    fs_eff = float(fs) if (fs is not None and fs > 0) else 1.0
    seg = min(n, max(8, int(nperseg))) if nperseg is not None else min(n, max(8, min(256, n // 2 if n >= 16 else n)))
    noverlap = int(np.clip(round(seg * float(overlap_ratio)), 0, seg - 1))
    win = "boxcar" if window_name.lower() in ("rect", "rectangular") else window_name.lower()

    freqs, psd = sp_signal.welch(
        arr,
        fs=fs_eff,
        window=win,
        nperseg=seg,
        noverlap=noverlap,
        detrend="linear",
        scaling="density",
    )
    psd_db = 10.0 * np.log10(np.maximum(psd, 1e-18))
    return {
        "freqs": freqs,
        "psd": psd,
        "psd_db": psd_db,
        "freq_unit": freq_unit,
        "nperseg": int(seg),
        "noverlap": int(noverlap),
        "window_name": window_name,
    }


def compute_stft_spectrogram(
    x: np.ndarray,
    dataset_id: str = "",
    fs: Optional[float] = 1.0,
    window_name: str = "hann",
    nperseg: Optional[int] = None,
    overlap_ratio: float = 0.75,
) -> Dict[str, Any]:
    """Compute STFT spectrogram (Modul Section 3.5). Blocked on staircase & fruit datasets."""
    freq_unit = "Hz"
    axis_unit = "s"
    if dataset_id:
        cap = require_capability(dataset_id, "stft")
        freq_unit = cap.freq_unit
        axis_unit = cap.axis_unit
        if fs is None:
            fs = cap.fs

    arr = np.asarray(x, dtype=np.float64)
    n = len(arr)
    if n < 8:
        raise ValueError("STFT requires at least 8 samples.")
    fs_eff = float(fs) if (fs is not None and fs > 0) else 1.0
    seg = min(n, max(8, int(nperseg))) if nperseg is not None else min(n, max(16, min(128, n // 4 if n >= 32 else n // 2)))
    noverlap = int(np.clip(round(seg * float(overlap_ratio)), 0, seg - 1))
    win = "boxcar" if window_name.lower() in ("rect", "rectangular") else window_name.lower()

    freqs, times, zxx = sp_signal.stft(
        arr,
        fs=fs_eff,
        window=win,
        nperseg=seg,
        noverlap=noverlap,
        detrend="linear",
    )
    mag_db = 20.0 * np.log10(np.maximum(np.abs(zxx), 1e-12))
    return {
        "freqs": freqs,
        "times": times,
        "mag_db": mag_db,  # shape (n_freqs, n_times)
        "freq_unit": freq_unit,
        "axis_unit": axis_unit,
        "nperseg": int(seg),
        "noverlap": int(noverlap),
        "vmin": float(np.percentile(mag_db, 5)),
        "vmax": float(np.percentile(mag_db, 99)),
    }

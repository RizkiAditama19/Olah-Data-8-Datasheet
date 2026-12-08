"""Stage 3 — Digital Filtering (Executed strictly on Stage 2 Cleaned Signals).

Implements:
- Linear Smoothing / Convolution: moving_average, gaussian, savgol, detrend
- Non-Linear Order-Statistic: median, hampel (MAD * 1.4826), trimmed_mean
- Frequency-Selective (guarded by capability matrix): fir_lowpass, fir_highpass,
  fir_bandpass, butterworth (LP/HP/BP, causal sosfilt vs zero-phase sosfiltfilt)
- Mandatory diagnostics: residual r[n] = x_cleaned[n] - y_filtered[n],
  |H(f)| (dB), phase, group delay (LTI) or non-LTI local deviation |x - y|,
  9 quantitative metrics, and Adaptive Filter Comparison & Recommendation.
"""

from __future__ import annotations

import time
from typing import Any, Dict, List, Optional, Tuple
import numpy as np
from scipy import signal as sp_signal

from .capabilities import require_capability
from .convolution import (
    convolve_with_boundary,
    gaussian_kernel,
    moving_average_kernel,
    savgol_coeffs,
)

LINEAR_LTI_FILTERS = {
    "moving_average",
    "gaussian",
    "savgol",
    "fir_lowpass",
    "fir_highpass",
    "fir_bandpass",
    "butterworth_lowpass",
    "butterworth_highpass",
    "butterworth_bandpass",
    "butterworth",
}

NONLINEAR_FILTERS = {"median", "hampel", "trimmed_mean"}
HZ_FILTERS = {
    "fir_lowpass",
    "fir_highpass",
    "fir_bandpass",
    "butterworth_lowpass",
    "butterworth_highpass",
    "butterworth_bandpass",
    "butterworth",
}


def median_filter_1d(x: np.ndarray, kernel_size: int = 7) -> np.ndarray:
    k = max(3, int(kernel_size))
    if k % 2 == 0:
        k += 1
    k = min(k, len(x) if len(x) % 2 == 1 else max(1, len(x) - 1))
    if k < 3:
        return np.asarray(x, dtype=np.float64).copy()
    return sp_signal.medfilt(np.asarray(x, dtype=np.float64), kernel_size=k)


def hampel_filter_1d(x: np.ndarray, window: int = 9, n_sigma: float = 3.0) -> Tuple[np.ndarray, int]:
    """Hampel outlier filter: replaces |x[n] - med| > n_sigma * 1.4826 * MAD."""
    arr = np.asarray(x, dtype=np.float64)
    out = arr.copy()
    n = len(arr)
    w = max(3, int(window))
    if w % 2 == 0:
        w += 1
    half = w // 2
    n_replaced = 0
    for i in range(n):
        lo = max(0, i - half)
        hi = min(n, i + half + 1)
        seg = arr[lo:hi]
        med = float(np.median(seg))
        mad = float(np.median(np.abs(seg - med)))
        thresh = float(n_sigma) * 1.4826 * mad
        if thresh > 1e-12 and abs(arr[i] - med) > thresh:
            out[i] = med
            n_replaced += 1
    return out, n_replaced


def trimmed_mean_filter_1d(x: np.ndarray, window: int = 9, trim_fraction: float = 0.2) -> np.ndarray:
    """Order-statistic alpha-trimmed mean filter."""
    arr = np.asarray(x, dtype=np.float64)
    n = len(arr)
    w = max(3, int(window))
    if w % 2 == 0:
        w += 1
    half = w // 2
    frac = float(np.clip(trim_fraction, 0.0, 0.45))
    out = np.empty(n, dtype=np.float64)
    for i in range(n):
        lo = max(0, i - half)
        hi = min(n, i + half + 1)
        seg = np.sort(arr[lo:hi])
        trim_k = int(np.floor(frac * len(seg)))
        if 2 * trim_k < len(seg):
            out[i] = float(np.mean(seg[trim_k : len(seg) - trim_k]))
        else:
            out[i] = float(np.median(seg))
    return out


def design_fir_window(
    numtaps: int,
    cutoff: float | Tuple[float, float],
    fs: float,
    kind: str = "lowpass",
    window: str = "hamming",
) -> np.ndarray:
    """Design linear-phase windowed-sinc FIR filter (Modul Section 4.2)."""
    taps = max(5, int(numtaps))
    if taps % 2 == 0:
        taps += 1  # Odd taps (even order M) for Type I linear phase (required for HP/BP)
    nyq = 0.5 * float(fs)
    if kind == "lowpass":
        fc = float(np.clip(cutoff, 1e-6 * nyq, 0.98 * nyq))
        return sp_signal.firwin(taps, fc, fs=fs, window=window, pass_zero="lowpass")
    if kind == "highpass":
        fc = float(np.clip(cutoff, 1e-6 * nyq, 0.98 * nyq))
        return sp_signal.firwin(taps, fc, fs=fs, window=window, pass_zero="highpass")
    if kind == "bandpass":
        if isinstance(cutoff, (list, tuple)) and len(cutoff) == 2:
            f1, f2 = float(cutoff[0]), float(cutoff[1])
        else:
            f1, f2 = 0.1 * nyq, 0.4 * nyq
        f1 = float(np.clip(f1, 1e-6 * nyq, 0.95 * nyq))
        f2 = float(np.clip(max(f2, f1 + 1e-4 * nyq), f1 + 1e-4 * nyq, 0.98 * nyq))
        return sp_signal.firwin(taps, [f1, f2], fs=fs, window=window, pass_zero="bandpass")
    raise ValueError(f"Unsupported FIR kind '{kind}'.")


def design_butterworth_sos(
    order: int,
    cutoff: float | Tuple[float, float],
    fs: float,
    kind: str = "lowpass",
) -> np.ndarray:
    """Design Butterworth IIR filter in stable second-order sections (SOS)."""
    ord_i = max(1, min(int(order), 8))
    nyq = 0.5 * float(fs)
    if kind in ("lowpass", "highpass"):
        fc = float(np.clip(cutoff if not isinstance(cutoff, (list, tuple)) else cutoff[0], 1e-6 * nyq, 0.98 * nyq))
        return sp_signal.butter(ord_i, fc, btype=kind, fs=fs, output="sos")
    if kind == "bandpass":
        if isinstance(cutoff, (list, tuple)) and len(cutoff) == 2:
            f1, f2 = float(cutoff[0]), float(cutoff[1])
        else:
            f1, f2 = 0.1 * nyq, 0.4 * nyq
        f1 = float(np.clip(f1, 1e-6 * nyq, 0.95 * nyq))
        f2 = float(np.clip(max(f2, f1 + 1e-4 * nyq), f1 + 1e-4 * nyq, 0.98 * nyq))
        return sp_signal.butter(ord_i, [f1, f2], btype="bandpass", fs=fs, output="sos")
    raise ValueError(f"Unsupported Butterworth kind '{kind}'.")


def _compute_lti_response(
    b: Optional[np.ndarray],
    a: Optional[np.ndarray],
    sos: Optional[np.ndarray],
    fs: float,
    zero_phase: bool = False,
    n_points: int = 256,
) -> Dict[str, Any]:
    """Compute |H(f)| (dB), unwrapped phase (rad), and group delay (samples)."""
    if sos is not None:
        freqs, h = sp_signal.sosfreqz(sos, worN=n_points, fs=fs)
        b_all, a_all = sp_signal.sos2tf(sos)
    else:
        b_all = np.asarray(b, dtype=np.float64)
        a_all = np.asarray(a, dtype=np.float64)
        freqs, h = sp_signal.freqz(b_all, a_all, worN=n_points, fs=fs)

    mag = np.abs(h)
    if zero_phase:
        mag = mag ** 2
        phase = np.zeros_like(freqs)
        gd = np.zeros_like(freqs)
    else:
        phase = np.unwrap(np.angle(h))
        try:
            _, gd = sp_signal.group_delay((b_all, a_all), w=n_points, fs=fs)
            gd = np.nan_to_num(gd, nan=0.0, posinf=0.0, neginf=0.0)
            gd = np.clip(gd, -500.0, 500.0)
        except Exception:
            gd = np.zeros_like(freqs)

    mag_db = 20.0 * np.log10(np.maximum(mag, 1e-12))
    return {
        "is_lti": True,
        "freqs": freqs,
        "mag_db": mag_db,
        "phase_rad": phase,
        "group_delay_samples": gd,
        "notice": "Zero-phase (filtfilt): |H_eff(f)| = |H(f)|^2, phase = 0, group delay = 0."
        if zero_phase
        else "Causal LTI filter frequency response |H(f)|, phase, and group delay.",
    }


def compute_filter_metrics(
    raw: np.ndarray,
    cleaned: np.ndarray,
    filtered: np.ndarray,
    execution_time_ms: float,
    dt: float = 1.0,
) -> Dict[str, float]:
    """Compute all mandatory quantitative filter diagnostics in Python."""
    raw_f = np.nan_to_num(np.asarray(raw, dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0)
    x = np.asarray(cleaned, dtype=np.float64)
    y = np.asarray(filtered, dtype=np.float64)
    residual = x - y
    n = len(x)

    rms_raw = float(np.sqrt(np.mean(raw_f ** 2))) if n > 0 else 0.0
    rms_filtered = float(np.sqrt(np.mean(y ** 2))) if n > 0 else 0.0

    n_base = max(3, min(30, n // 10 if n >= 30 else n))
    baseline_std = float(np.std(y[:n_base])) if n_base > 1 else 0.0

    # Roughness = std of first differences (Slide 81 & 137)
    if n > 2:
        rough_in = float(np.std(np.diff(x)))
        rough_out = float(np.std(np.diff(y)))
        roughness_ratio = (rough_out / rough_in) if rough_in > 1e-12 else 1.0
    else:
        roughness_ratio = 1.0

    residual_rmse = float(np.sqrt(np.mean(residual ** 2))) if n > 0 else 0.0

    # Peak shift & amplitude change relative to baseline mean
    base_val = float(np.mean(x[:n_base])) if n_base > 0 else 0.0
    idx_in = int(np.argmax(np.abs(x - base_val))) if n > 0 else 0
    idx_out = int(np.argmax(np.abs(y - base_val))) if n > 0 else 0
    peak_shift_samples = float(idx_out - idx_in)

    peak_in = float(abs(x[idx_in] - base_val)) if n > 0 else 0.0
    peak_out = float(abs(y[idx_out] - base_val)) if n > 0 else 0.0
    peak_amplitude_change_pct = (100.0 * (peak_out - peak_in) / peak_in) if peak_in > 1e-12 else 0.0

    # AUC change %
    step = dt if (dt is not None and dt > 0) else 1.0
    auc_in = float(np.trapezoid(np.abs(x - base_val), dx=step)) if n > 1 else 0.0
    auc_out = float(np.trapezoid(np.abs(y - base_val), dx=step)) if n > 1 else 0.0
    auc_change_pct = (100.0 * (auc_out - auc_in) / auc_in) if auc_in > 1e-12 else 0.0

    return {
        "rms_raw": rms_raw,
        "rms_filtered": rms_filtered,
        "baseline_std": baseline_std,
        "roughness_ratio": float(roughness_ratio),
        "residual_rmse": residual_rmse,
        "peak_shift_samples": peak_shift_samples,
        "peak_amplitude_change_pct": float(peak_amplitude_change_pct),
        "auc_change_pct": float(auc_change_pct),
        "execution_time_ms": float(execution_time_ms),
    }


def apply_filter(
    cleaned: np.ndarray,
    raw: Optional[np.ndarray] = None,
    dataset_id: str = "",
    filter_type: str = "savgol",
    window: int = 11,
    sigma: float = 2.0,
    polyorder: int = 2,
    n_sigma: float = 3.0,
    trim_fraction: float = 0.2,
    cutoff: float = 0.05,
    cutoff_high: float = 0.2,
    order: int = 4,
    numtaps: int = 31,
    fir_window: str = "hamming",
    btype: str = "lowpass",
    zero_phase: bool = True,
    boundary: str = "reflect",
    fs: Optional[float] = 1.0,
    dt: float = 1.0,
) -> Dict[str, Any]:
    """Apply Stage 3 Digital Filter to a Stage 2 cleaned signal with full diagnostics."""
    x = np.asarray(cleaned, dtype=np.float64)
    if x.ndim != 1 or len(x) == 0:
        raise ValueError("Cleaned input signal must be a non-empty 1D array.")
    if not np.all(np.isfinite(x)):
        raise ValueError("Input signal contains NaN/Inf; Stage 2 cleaning MUST run before Stage 3 filtering.")

    raw_ref = x if raw is None else np.asarray(raw, dtype=np.float64)
    ft = filter_type.lower().strip()

    # Enforce capability matrix for Hz-selective filters
    if ft in HZ_FILTERS and dataset_id:
        require_capability(dataset_id, "hz_filter")

    fs_eff = float(fs) if (fs is not None and fs > 0) else 1.0
    t0 = time.perf_counter()

    b_coeffs: Optional[np.ndarray] = None
    a_coeffs: Optional[np.ndarray] = None
    sos_coeffs: Optional[np.ndarray] = None
    extra_note = ""
    is_lti = False

    if ft == "moving_average":
        w = max(3, min(int(window), len(x)))
        h = moving_average_kernel(w)
        y = convolve_with_boundary(x, h, mode="same", boundary=boundary)
        b_coeffs, a_coeffs = h, np.array([1.0])
        is_lti = True
        extra_note = f"Moving average M={w} (boundary={boundary})."

    elif ft == "gaussian":
        w = max(3, min(int(window), len(x)))
        rad = max(1, (w - 1) // 2)
        h = gaussian_kernel(sigma=sigma, radius=rad)
        y = convolve_with_boundary(x, h, mode="same", boundary=boundary)
        b_coeffs, a_coeffs = h, np.array([1.0])
        is_lti = True
        extra_note = f"Gaussian kernel sigma={sigma:.2f}, taps={len(h)}."

    elif ft == "savgol":
        w = max(3, int(window))
        if w % 2 == 0:
            w += 1
        w = min(w, len(x) if len(x) % 2 == 1 else max(3, len(x) - 1))
        p = min(max(1, int(polyorder)), w - 1)
        h = savgol_coeffs(window=w, polyorder=p, deriv=0, delta=dt)
        y = convolve_with_boundary(x, h, mode="same", boundary="odd")
        b_coeffs, a_coeffs = h, np.array([1.0])
        is_lti = True
        extra_note = f"Savitzky-Golay (window={w}, polyorder={p})."

    elif ft == "detrend":
        y = sp_signal.detrend(x, type="linear") if len(x) >= 2 else x.copy()
        is_lti = False
        extra_note = "Linear least-squares detrend (global non-LTI projection; saves trend in residual)."

    elif ft == "median":
        y = median_filter_1d(x, kernel_size=window)
        is_lti = False
        extra_note = f"Non-linear Median filter k={window}. Removes impulsive spikes without linear ringing."

    elif ft == "hampel":
        y, n_rep = hampel_filter_1d(x, window=window, n_sigma=n_sigma)
        is_lti = False
        extra_note = f"Non-linear Hampel filter (k={window}, {n_sigma:.1f}*1.4826*MAD); replaced {n_rep} points."

    elif ft == "trimmed_mean":
        y = trimmed_mean_filter_1d(x, window=window, trim_fraction=trim_fraction)
        is_lti = False
        extra_note = f"Non-linear Trimmed Mean (k={window}, trim={trim_fraction*100:.0f}%)."

    elif ft in ("fir_lowpass", "fir_highpass", "fir_bandpass"):
        kind = ft.replace("fir_", "")
        taps = min(max(5, int(numtaps)), max(5, (len(x) // 3) * 2 - 1))
        if taps % 2 == 0:
            taps = max(5, taps - 1)
        c_arg = (cutoff, cutoff_high) if kind == "bandpass" else cutoff
        b_coeffs = design_fir_window(taps, c_arg, fs=fs_eff, kind=kind, window=fir_window)
        a_coeffs = np.array([1.0])
        if zero_phase and len(x) > 3 * len(b_coeffs):
            y = sp_signal.filtfilt(b_coeffs, a_coeffs, x)
        else:
            y = sp_signal.lfilter(b_coeffs, a_coeffs, x)
        is_lti = True
        extra_note = f"FIR {kind} ({taps} taps, {fir_window}, {'zero-phase filtfilt' if zero_phase else 'causal lfilter'})."

    elif ft in ("butterworth", "butterworth_lowpass", "butterworth_highpass", "butterworth_bandpass"):
        kind = btype if ft == "butterworth" else ft.replace("butterworth_", "")
        c_arg = (cutoff, cutoff_high) if kind == "bandpass" else cutoff
        sos_coeffs = design_butterworth_sos(order=order, cutoff=c_arg, fs=fs_eff, kind=kind)
        padlen = 3 * (2 * len(sos_coeffs) + 1)
        if zero_phase and len(x) > padlen + 2:
            y = sp_signal.sosfiltfilt(sos_coeffs, x)
        else:
            y = sp_signal.sosfilt(sos_coeffs, x)
        is_lti = True
        extra_note = f"Butterworth IIR {kind} (order={order}, {'zero-phase sosfiltfilt' if zero_phase else 'causal sosfilt'})."

    else:
        raise ValueError(f"Unknown filter_type '{filter_type}'.")

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    residual = x - y
    abs_deviation = np.abs(residual)
    metrics = compute_filter_metrics(raw_ref, x, y, execution_time_ms=elapsed_ms, dt=dt)

    if is_lti:
        diag = _compute_lti_response(
            b=b_coeffs,
            a=a_coeffs,
            sos=sos_coeffs,
            fs=fs_eff,
            zero_phase=zero_phase and ft in HZ_FILTERS,
        )
    else:
        diag = {
            "is_lti": False,
            "freqs": np.array([], dtype=np.float64),
            "mag_db": np.array([], dtype=np.float64),
            "phase_rad": np.array([], dtype=np.float64),
            "group_delay_samples": np.array([], dtype=np.float64),
            "local_deviation": abs_deviation,
            "notice": (
                "SCIENTIFIC WARNING: Non-linear / non-LTI filter has NO frequency transfer function H(f). "
                "Showing local pointwise deviation |x_cleaned[n] - y_filtered[n]| instead."
            ),
        }

    return {
        "filter_type": ft,
        "filtered": y,
        "residual": residual,
        "metrics": metrics,
        "diagnostics": diag,
        "note": extra_note,
    }


def adaptive_filter_recommendation(
    cleaned: np.ndarray,
    raw: Optional[np.ndarray] = None,
    dataset_id: str = "",
    fs: Optional[float] = 1.0,
    dt: float = 1.0,
    allow_hz_filters: bool = True,
) -> List[Dict[str, Any]]:
    """Benchmark candidate filters and rank them by peak/AUC preservation vs roughness reduction."""
    n = len(cleaned)
    w_small = max(5, min(11, (n // 6) * 2 + 1))
    if w_small % 2 == 0:
        w_small += 1
    w_med = max(7, min(21, (n // 4) * 2 + 1))
    if w_med % 2 == 0:
        w_med += 1

    candidates: List[Tuple[str, Dict[str, Any]]] = [
        (f"Savitzky-Golay (w={w_small}, p=2)", {"filter_type": "savgol", "window": w_small, "polyorder": 2}),
        (f"Gaussian (w={w_small}, sigma=2.0)", {"filter_type": "gaussian", "window": w_small, "sigma": 2.0}),
        (f"Moving Average (M={w_small})", {"filter_type": "moving_average", "window": w_small}),
        (f"Median (k={min(7, w_small)})", {"filter_type": "median", "window": min(7, w_small)}),
        (f"Hampel (k={w_small}, 3 sigma)", {"filter_type": "hampel", "window": w_small, "n_sigma": 3.0}),
        (f"Trimmed Mean (k={w_small})", {"filter_type": "trimmed_mean", "window": w_small, "trim_fraction": 0.2}),
    ]

    if allow_hz_filters and fs is not None and fs > 0 and n >= 25:
        fc = 0.1 * fs
        candidates.append((
            f"Butterworth LP (ord=4, fc={fc:.4g}, zero-phase)",
            {"filter_type": "butterworth_lowpass", "order": 4, "cutoff": fc, "zero_phase": True},
        ))
        candidates.append((
            f"FIR LP Hamming (taps={min(31, w_med)}, zero-phase)",
            {"filter_type": "fir_lowpass", "numtaps": min(31, w_med), "cutoff": fc, "zero_phase": True},
        ))

    rows: List[Dict[str, Any]] = []
    for label, params in candidates:
        try:
            res = apply_filter(
                cleaned=cleaned,
                raw=raw,
                dataset_id=dataset_id,
                fs=fs,
                dt=dt,
                **params,
            )
            m = res["metrics"]
            # Higher score = better balance of roughness reduction + peak & AUC preservation + low shift
            smooth_gain = max(0.0, 1.0 - m["roughness_ratio"])
            peak_penalty = min(1.0, abs(m["peak_amplitude_change_pct"]) / 25.0)
            auc_penalty = min(1.0, abs(m["auc_change_pct"]) / 25.0)
            shift_penalty = min(1.0, abs(m["peak_shift_samples"]) / max(5.0, 0.05 * n))
            score = 100.0 * (0.45 * smooth_gain + 0.25 * (1.0 - peak_penalty) + 0.20 * (1.0 - auc_penalty) + 0.10 * (1.0 - shift_penalty))
            rows.append({
                "name": label,
                "filter_type": params["filter_type"],
                "score": round(float(score), 2),
                "roughness_ratio": round(m["roughness_ratio"], 4),
                "residual_rmse": round(m["residual_rmse"], 4),
                "peak_shift_samples": round(m["peak_shift_samples"], 2),
                "peak_amplitude_change_pct": round(m["peak_amplitude_change_pct"], 2),
                "auc_change_pct": round(m["auc_change_pct"], 2),
                "execution_time_ms": round(m["execution_time_ms"], 3),
                "recommended": False,
            })
        except Exception:
            continue

    rows.sort(key=lambda r: r["score"], reverse=True)
    if rows:
        rows[0]["recommended"] = True
    return rows

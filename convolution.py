"""Convolution Lab & Kernel Design (Bab 2 Modul SPS Lanjut & Bab 02 Slide Akademik).

Implements:
- Direct linear convolution (shift-and-add) from definition (full / same / valid)
- Boundary extension modes (zero / edge / reflect / odd_symmetric)
- FFT-based linear convolution (with L >= N + M - 1 zero padding)
- Smoothing & derivative kernels: moving_average, gaussian, savgol (Vandermonde least squares), central_diff
- Normalized cross-correlation (matched filter)
- First-order sensor impulse response model & inverse dynamic compensation c_hat = y + tau * dy/dt
- Analytical / discrete frequency response |H(f)| (dB), phase, and group delay
"""

from __future__ import annotations

import time
from typing import Any, Dict, Tuple
import numpy as np
from scipy import signal as sp_signal


def convolve_direct(x: np.ndarray, h: np.ndarray, mode: str = "full") -> np.ndarray:
    """Direct O(NM) shift-and-add linear convolution matching Modul SPS Algoritma 1."""
    x_arr = np.asarray(x, dtype=np.float64)
    h_arr = np.asarray(h, dtype=np.float64)
    if x_arr.ndim != 1 or h_arr.ndim != 1 or len(x_arr) == 0 or len(h_arr) == 0:
        raise ValueError("Both x and h must be non-empty 1D arrays.")
    if not (np.all(np.isfinite(x_arr)) and np.all(np.isfinite(h_arr))):
        raise ValueError("Inputs to convolve_direct must be finite.")

    n, m = len(x_arr), len(h_arr)
    y = np.zeros(n + m - 1, dtype=np.float64)
    for k in range(m):
        y[k : k + n] += h_arr[k] * x_arr

    mode_l = mode.lower()
    if mode_l == "full":
        return y
    if mode_l == "same":
        s = (m - 1) // 2
        return y[s : s + n]
    if mode_l == "valid":
        if n < m:
            raise ValueError(f"Valid mode requires len(x) >= len(h), got {n} < {m}.")
        return y[m - 1 : n]
    raise ValueError(f"Unknown convolution mode '{mode}'. Expected full/same/valid.")


def convolve_fft(x: np.ndarray, h: np.ndarray, mode: str = "full") -> np.ndarray:
    """Linear convolution via FFT with L >= N + M - 1 to prevent circular wrap-around."""
    x_arr = np.asarray(x, dtype=np.float64)
    h_arr = np.asarray(h, dtype=np.float64)
    n, m = len(x_arr), len(h_arr)
    if n == 0 or m == 0:
        raise ValueError("Both x and h must be non-empty 1D arrays.")
    full_len = n + m - 1
    nfft = 1 << (full_len - 1).bit_length()
    y_full = np.fft.irfft(np.fft.rfft(x_arr, nfft) * np.fft.rfft(h_arr, nfft), nfft)[:full_len]

    mode_l = mode.lower()
    if mode_l == "full":
        return y_full
    if mode_l == "same":
        s = (m - 1) // 2
        return y_full[s : s + n]
    if mode_l == "valid":
        if n < m:
            raise ValueError(f"Valid mode requires len(x) >= len(h), got {n} < {m}.")
        return y_full[m - 1 : n]
    raise ValueError(f"Unknown convolution mode '{mode}'.")


def convolve_with_boundary(
    x: np.ndarray,
    h: np.ndarray,
    mode: str = "same",
    boundary: str = "zero",
) -> np.ndarray:
    """Linear convolution supporting zero, edge, reflect, and odd_symmetric boundary extensions."""
    x_arr = np.asarray(x, dtype=np.float64)
    h_arr = np.asarray(h, dtype=np.float64)
    n, m = len(x_arr), len(h_arr)
    b_l = boundary.lower()
    mode_l = mode.lower()

    if mode_l != "same" or b_l == "zero" or m <= 1:
        return convolve_direct(x_arr, h_arr, mode=mode_l)

    pad_left = (m - 1) // 2
    pad_right = m - 1 - pad_left
    if b_l == "edge":
        x_pad = np.pad(x_arr, (pad_left, pad_right), mode="edge")
    elif b_l == "reflect":
        x_pad = np.pad(x_arr, (pad_left, pad_right), mode="reflect")
    elif b_l == "odd":
        # Odd symmetric extension x[-k] = 2*x[0] - x[k] as in Modul Bab 2.1.1
        left = 2.0 * x_arr[0] - x_arr[1 : pad_left + 1][::-1] if pad_left > 0 else np.array([], dtype=np.float64)
        right = 2.0 * x_arr[-1] - x_arr[-pad_right - 1 : -1][::-1] if pad_right > 0 else np.array([], dtype=np.float64)
        if len(left) < pad_left:
            left = np.pad(left, (pad_left - len(left), 0), mode="edge") if len(left) > 0 else np.full(pad_left, x_arr[0])
        if len(right) < pad_right:
            right = np.pad(right, (0, pad_right - len(right)), mode="edge") if len(right) > 0 else np.full(pad_right, x_arr[-1])
        x_pad = np.concatenate([left, x_arr, right])
    else:
        raise ValueError(f"Unknown boundary mode '{boundary}'. Expected zero/edge/reflect/odd.")

    return convolve_direct(x_pad, h_arr, mode="valid")[:n]


def moving_average_kernel(m: int) -> np.ndarray:
    m_int = max(1, int(m))
    return np.ones(m_int, dtype=np.float64) / float(m_int)


def gaussian_kernel(sigma: float, radius: int | None = None) -> np.ndarray:
    sig = max(0.1, float(sigma))
    rad = int(radius) if radius is not None else max(1, int(np.ceil(3.0 * sig)))
    k = np.arange(-rad, rad + 1, dtype=np.float64)
    h = np.exp(-0.5 * (k / sig) ** 2)
    return h / np.sum(h)


def savgol_coeffs(window: int, polyorder: int = 2, deriv: int = 0, delta: float = 1.0) -> np.ndarray:
    """Savitzky-Golay convolution kernel from Vandermonde pseudoinverse (Modul Eq. 2.3-2.4)."""
    w = int(window)
    if w < 3 or w % 2 == 0:
        w = max(3, w + 1 if w % 2 == 0 else w)
    p = min(int(polyorder), w - 1)
    d = max(0, min(int(deriv), p))
    m = w // 2
    k = np.arange(-m, m + 1, dtype=np.float64)
    a_mat = np.vander(k, N=p + 1, increasing=True)
    pinv = np.linalg.pinv(a_mat)
    # Row d scaled by d! / delta^d, reversed for convolution order
    fact = float(np.math.factorial(d)) if hasattr(np, "math") else float(_factorial(d))
    h = (fact / (float(delta) ** d)) * pinv[d, ::-1]
    return np.asarray(h, dtype=np.float64)


def _factorial(n: int) -> int:
    res = 1
    for i in range(2, n + 1):
        res *= i
    return res


def central_diff_kernel(dt: float = 1.0) -> np.ndarray:
    step = dt if (dt is not None and dt > 0) else 1.0
    return np.array([1.0, 0.0, -1.0], dtype=np.float64) / (2.0 * step)


def normalized_xcorr(x: np.ndarray, template: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Normalized cross-correlation r_xy[lag] as matched filter (Modul Section 2.5)."""
    x_arr = np.asarray(x, dtype=np.float64) - float(np.mean(x))
    t_arr = np.asarray(template, dtype=np.float64) - float(np.mean(template))
    denom = float(np.linalg.norm(x_arr) * np.linalg.norm(t_arr))
    r = convolve_fft(x_arr, t_arr[::-1], mode="full")
    if denom > 1e-12:
        r = r / denom
    lags = np.arange(-(len(t_arr) - 1), len(x_arr), dtype=np.int64)
    return lags, r


def first_order_inverse_compensate(
    y: np.ndarray,
    dt: float = 1.0,
    tau: float = 6.0,
    sg_window: int = 9,
    sg_poly: int = 2,
) -> Dict[str, Any]:
    """First-order dynamic compensation: c_hat[n] = y[n] + tau * dy/dt (Modul Eq. 2.5)."""
    y_arr = np.asarray(y, dtype=np.float64)
    step = dt if (dt is not None and dt > 0) else 1.0
    h_deriv = savgol_coeffs(window=min(sg_window, max(3, (len(y_arr) // 2) * 2 - 1)), polyorder=sg_poly, deriv=1, delta=step)
    dy_dt = convolve_with_boundary(y_arr, h_deriv, mode="same", boundary="odd")
    c_hat = y_arr + float(tau) * dy_dt
    # Model impulse response h[n]
    n_ir = max(10, min(100, int(round(6.0 * tau / step))))
    t_ir = np.arange(n_ir, dtype=np.float64) * step
    h_ir = np.exp(-t_ir / max(tau, 1e-6))
    h_ir = h_ir / np.sum(h_ir)
    return {
        "compensated": c_hat,
        "derivative": dy_dt,
        "impulse_axis": t_ir,
        "impulse_response": h_ir,
        "tau": float(tau),
    }


def run_convolution_lab(
    x: np.ndarray,
    kernel_type: str = "moving_average",
    kernel_size: int = 11,
    sigma: float = 2.5,
    polyorder: int = 2,
    mode: str = "same",
    boundary: str = "reflect",
    fs: float | None = 1.0,
    dt: float = 1.0,
) -> Dict[str, Any]:
    """Full Convolution Lab computation returning output, kernel, delay, |H(f)|, and SciPy verification."""
    t0 = time.perf_counter()
    x_arr = np.asarray(x, dtype=np.float64)
    kt = kernel_type.lower()

    if kt == "moving_average":
        h = moving_average_kernel(kernel_size)
    elif kt == "gaussian":
        rad = max(1, (int(kernel_size) - 1) // 2)
        h = gaussian_kernel(sigma=sigma, radius=rad)
    elif kt == "savgol":
        h = savgol_coeffs(window=kernel_size, polyorder=polyorder, deriv=0, delta=dt)
    elif kt == "savgol_deriv":
        h = savgol_coeffs(window=kernel_size, polyorder=polyorder, deriv=1, delta=dt)
    elif kt == "central_diff":
        h = central_diff_kernel(dt=dt)
    else:
        raise ValueError(f"Unknown kernel_type '{kernel_type}'.")

    y_direct = convolve_with_boundary(x_arr, h, mode=mode, boundary=boundary)
    # Reference verification against SciPy (zero-padded direct)
    y_direct_zero = convolve_direct(x_arr, h, mode=mode)
    y_scipy = sp_signal.convolve(x_arr, h, mode=mode, method="direct")
    max_abs_err = float(np.max(np.abs(y_direct_zero - y_scipy))) if len(y_scipy) > 0 else 0.0

    # Frequency response |H(f)|
    fs_eff = float(fs) if (fs is not None and fs > 0) else 1.0
    w_rad, h_resp = sp_signal.freqz(h, [1.0], worN=512, fs=fs_eff)
    mag_db = 20.0 * np.log10(np.maximum(np.abs(h_resp), 1e-12))
    phase_rad = np.unwrap(np.angle(h_resp))

    group_delay_samples = 0.5 * (len(h) - 1)
    dc_gain = float(np.sum(h))
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    return {
        "kernel_type": kt,
        "kernel": h,
        "kernel_len": int(len(h)),
        "mode": mode,
        "boundary": boundary,
        "output": y_direct,
        "dc_gain": dc_gain,
        "group_delay_samples": float(group_delay_samples),
        "freq_axis": w_rad,
        "mag_db": mag_db,
        "phase_rad": phase_rad,
        "scipy_max_abs_err": max_abs_err,
        "execution_time_ms": float(elapsed_ms),
    }

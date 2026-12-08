"""Validation Center — Mathematical Benchmarks vs NumPy/SciPy & 8-Dataset Capability Guard Checks.

Implements the exact verification suite from SPS_160_Slide_Akademik.pdf (Slide 120)
and Modul_SPS_Lanjut_Pengolahan_Sinyal_ENose.pdf (Section 6.4), plus live capability matrix tests.
"""

from __future__ import annotations

import time
from typing import Any, Dict, List
import numpy as np
from scipy import signal as sp_signal

from .capabilities import CAPABILITY_MATRIX, CapabilityViolationError, DATASET_ORDER, require_capability
from .convolution import convolve_direct, convolve_fft, savgol_coeffs
from .filters import apply_filter
from .spectral import compute_fft_analysis, dft_direct, idft_direct


def run_validation_suite() -> Dict[str, Any]:
    """Run all mathematical accuracy benchmarks and 8-dataset capability guard tests."""
    t0 = time.perf_counter()
    rng = np.random.default_rng(2026)
    x = rng.normal(size=64)
    h = rng.normal(size=9)

    checks: List[Dict[str, Any]] = []

    def _add(name: str, category: str, error: float, tol: float, detail: str) -> None:
        passed = bool(np.isfinite(error) and error <= tol)
        checks.append(
            {
                "name": name,
                "category": category,
                "error": float(error),
                "tolerance": float(tol),
                "passed": passed,
                "detail": detail,
            }
        )

    # 1. Direct convolution vs NumPy (exact textbook [1,2,3] * [1,-1,2] = [1,1,3,1,6] + random)
    y_txt = convolve_direct(np.array([1.0, 2.0, 3.0]), np.array([1.0, -1.0, 2.0]), mode="full")
    err_txt = float(np.max(np.abs(y_txt - np.array([1.0, 1.0, 3.0, 1.0, 6.0]))))
    _add("Textbook Convolution [1,2,3]*[1,-1,2]", "Convolution", err_txt, 1e-14, "Exact [1, 1, 3, 1, 6]")

    y_dir = convolve_direct(x, h, mode="full")
    y_np = np.convolve(x, h, mode="full")
    _add("Direct Convolution vs NumPy (N=64, M=9)", "Convolution", float(np.max(np.abs(y_dir - y_np))), 1e-12, "Full mode O(NM)")

    # 2. FFT Convolution vs Direct
    y_fft = convolve_fft(x, h, mode="full")
    _add("FFT Convolution vs Direct (L >= N+M-1)", "Convolution", float(np.max(np.abs(y_fft - y_dir))), 1e-12, "Zero-padded linear conv")

    # 3. Savitzky-Golay Vandermonde kernel vs SciPy savgol_coeffs
    sg_ours = savgol_coeffs(11, 2, deriv=0, delta=1.0)
    sg_sp = sp_signal.savgol_coeffs(11, 2, deriv=0, delta=1.0, use="conv")
    _add("Savitzky-Golay Kernel vs SciPy", "Filters", float(np.max(np.abs(sg_ours - sg_sp))), 1e-12, "w=11, poly=2")

    # 4. Direct DFT vs NumPy FFT
    X_dft = dft_direct(x)
    X_np = np.fft.fft(x)
    _add("Direct O(N^2) DFT vs NumPy FFT", "Spectral", float(np.max(np.abs(X_dft - X_np))), 1e-10, "Complex max abs err")

    # 5. DFT -> IDFT Roundtrip
    x_rec = np.real(idft_direct(X_dft))
    _add("DFT -> IDFT Roundtrip Reconstruction", "Spectral", float(np.max(np.abs(x_rec - x))), 1e-11, "Inverse normalization 1/N")

    # 6. Parseval Energy Theorem
    e_time = float(np.sum(np.abs(x) ** 2))
    e_freq = float(np.sum(np.abs(X_dft) ** 2) / len(x))
    rel_parseval = abs(e_time - e_freq) / max(e_time, 1e-15)
    _add("Parseval Energy Theorem", "Spectral", rel_parseval, 1e-12, "sum|x|^2 == (1/N)sum|X|^2")

    # 7. One-sided coherent sinusoid amplitude scaling (DC + 16 Hz + 48 Hz, Slide 98)
    n_s, fs_s = 256, 256.0
    t_s = np.arange(n_s) / fs_s
    sig_s = 1.2 + 2.0 * np.cos(2.0 * np.pi * 16.0 * t_s + 0.4) + 0.7 * np.sin(2.0 * np.pi * 48.0 * t_s)
    fft_res = compute_fft_analysis(sig_s, fs=fs_s, window_name="rectangular", detrend_linear=False)
    amp = fft_res["amplitude"]
    err_scale = max(abs(amp[0] - 1.2), abs(amp[16] - 2.0), abs(amp[48] - 0.7))
    _add("One-Sided FFT Amplitude Scaling (DC/16Hz/48Hz)", "Spectral", float(err_scale), 1e-12, "DC not doubled; tones exact")

    # 8. Zero-phase Butterworth preserves peak index (0 shift) vs causal shift
    t_p = np.arange(300, dtype=np.float64)
    pulse = np.exp(-0.5 * ((t_p - 120.0) / 15.0) ** 2)
    f_zp = apply_filter(pulse, filter_type="butterworth_lowpass", order=4, cutoff=0.05, zero_phase=True, fs=1.0)
    _add("Zero-Phase Butterworth Peak Preservation", "Filters", abs(f_zp["metrics"]["peak_shift_samples"]), 1.0, "sosfiltfilt 0-sample shift")

    # 9. Capability Matrix Guard Enforcement Tests across the 8 datasets
    guard_tests = [
        ("explosives", "classification", True, "Explosives classification MUST be blocked"),
        ("explosives", "regression", True, "Explosives detection/regression MUST be blocked"),
        ("nh3_h2", "hz_filter", True, "NH3-H2 Hz filter MUST be blocked (sample_index only)"),
        ("staircase", "hz_filter", True, "Staircase Hz filter MUST be blocked (heater_voltage_v)"),
        ("staircase", "stft", True, "Staircase temporal STFT MUST be blocked"),
        ("fruit", "fft", True, "Fruit global FFT MUST be blocked (async timestamps)"),
        ("fruit", "stft", True, "Fruit global STFT MUST be blocked (async timestamps)"),
        ("polymer", "classification", True, "Polymer classification MUST be blocked (no labels)"),
        ("calibration", "drift_comp", False, "Calibration drift compensation MUST be allowed"),
        ("beef", "hz_filter", False, "Beef Hz filter MUST be allowed (Ts=60s)"),
    ]

    capability_checks: List[Dict[str, Any]] = []
    for ds_id, action, should_block, desc in guard_tests:
        blocked = False
        try:
            require_capability(ds_id, action)
        except CapabilityViolationError:
            blocked = True
        passed = blocked == should_block
        capability_checks.append(
            {
                "dataset_id": ds_id,
                "action": action,
                "expected": "BLOCKED" if should_block else "ALLOWED",
                "actual": "BLOCKED" if blocked else "ALLOWED",
                "passed": passed,
                "description": desc,
            }
        )

    all_passed = all(c["passed"] for c in checks) and all(g["passed"] for g in capability_checks)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    return {
        "all_passed": all_passed,
        "n_math_passed": sum(1 for c in checks if c["passed"]),
        "n_math_total": len(checks),
        "n_guard_passed": sum(1 for g in capability_checks if g["passed"]),
        "n_guard_total": len(capability_checks),
        "math_checks": checks,
        "capability_checks": capability_checks,
        "capability_matrix": [CAPABILITY_MATRIX[d].to_dict() for d in DATASET_ORDER],
        "execution_time_ms": round(elapsed_ms, 2),
    }

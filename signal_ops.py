"""Pointwise Signal Operations (+, -, *, weighted combination, finite difference).

Follows SPS_160_Slide_Akademik.pdf (Bab 01: Kombinasi Sinyal Dasar):
- Validates equal lengths and finite values before combining.
- Computes correlation, standardized average/difference variance, and cross-energy terms.
"""

from __future__ import annotations

from typing import Any, Dict, Optional
import numpy as np


def combine_signals(
    x: np.ndarray,
    z: Optional[np.ndarray] = None,
    operation: str = "add",
    weight_a: float = 1.0,
    weight_b: float = 1.0,
    dt: float = 1.0,
    standardize_first: bool = False,
) -> Dict[str, Any]:
    """Execute pointwise signal operations safely with full energy & correlation diagnostics."""
    x_arr = np.asarray(x, dtype=np.float64)
    if x_arr.ndim != 1 or len(x_arr) == 0:
        raise ValueError("Input signal x must be a non-empty 1D array.")
    if not np.all(np.isfinite(x_arr)):
        raise ValueError("Input signal x contains NaN/Inf; run Stage 2 cleaning first.")

    op = operation.lower().strip()
    if op == "diff":
        # Temporal/axis finite difference: y[n] = (x[n] - x[n-1]) / dt
        step = dt if (dt is not None and dt > 0) else 1.0
        y = np.zeros_like(x_arr)
        if len(x_arr) > 1:
            y[1:] = np.diff(x_arr) / step
        return {
            "operation": "diff",
            "result": y,
            "energy_x": float(np.sum(x_arr ** 2)),
            "energy_y": float(np.sum(y ** 2)),
            "rms_x": float(np.sqrt(np.mean(x_arr ** 2))),
            "rms_y": float(np.sqrt(np.mean(y ** 2))),
            "note": "First-order difference acts as a high-pass filter H(e^jw) = 1 - e^-jw (DC cancelled, high-freq noise amplified).",
        }

    if z is None:
        raise ValueError(f"Operation '{operation}' requires a second signal z.")
    z_arr = np.asarray(z, dtype=np.float64)
    if z_arr.shape != x_arr.shape:
        raise ValueError(f"Shape mismatch: x.shape={x_arr.shape} vs z.shape={z_arr.shape}.")
    if not np.all(np.isfinite(z_arr)):
        raise ValueError("Input signal z contains NaN/Inf; run Stage 2 cleaning first.")

    x_work = x_arr
    z_work = z_arr
    if standardize_first:
        sx = float(np.std(x_arr))
        sz = float(np.std(z_arr))
        x_work = (x_arr - float(np.mean(x_arr))) / sx if sx > 1e-12 else np.zeros_like(x_arr)
        z_work = (z_arr - float(np.mean(z_arr))) / sz if sz > 1e-12 else np.zeros_like(z_arr)

    if op == "add":
        y = x_work + z_work
    elif op == "subtract":
        y = x_work - z_work
    elif op == "multiply":
        y = x_work * z_work
    elif op == "weighted":
        y = float(weight_a) * x_work + float(weight_b) * z_work
    else:
        raise ValueError(f"Unknown signal operation '{operation}'. Expected add/subtract/multiply/weighted/diff.")

    ex = float(np.sum(x_work ** 2))
    ez = float(np.sum(z_work ** 2))
    ey = float(np.sum(y ** 2))
    cross_term = float(2.0 * np.sum(x_work * z_work))

    # Pearson correlation (safe against quasi-constant)
    sx = float(np.std(x_work))
    sz = float(np.std(z_work))
    corr = float(np.corrcoef(x_work, z_work)[0, 1]) if (sx > 1e-12 and sz > 1e-12) else 0.0

    diff_corr = 0.0
    if len(x_work) > 2:
        dx = np.diff(x_work)
        dz = np.diff(z_work)
        if float(np.std(dx)) > 1e-12 and float(np.std(dz)) > 1e-12:
            diff_corr = float(np.corrcoef(dx, dz)[0, 1])

    return {
        "operation": op,
        "result": y,
        "energy_x": ex,
        "energy_z": ez,
        "energy_y": ey,
        "cross_energy_term": cross_term,
        "rms_x": float(np.sqrt(np.mean(x_work ** 2))),
        "rms_z": float(np.sqrt(np.mean(z_work ** 2))),
        "rms_y": float(np.sqrt(np.mean(y ** 2))),
        "correlation": corr,
        "diff_correlation": diff_corr,
        "standardized": standardize_first,
        "note": (
            "Pointwise multiplication creates sum/difference frequencies (not time shifting)."
            if op == "multiply"
            else "Verify same physical units and synchronized sampling before interpreting linear combinations."
        ),
    }

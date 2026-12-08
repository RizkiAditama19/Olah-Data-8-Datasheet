"""Stage 2 — Signal Cleaning & Preprocessing (STRICTLY BEFORE DIGITAL FILTERING).

Follows the physical E-Nose signal model:
    y[n] = (c * h)[n] + d[n] + v[n] + s[n]

Raw arrays are NEVER mutated. Cleaning always returns a new cleaned array
alongside a full CleaningReport audit trail.
"""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple
import numpy as np
from scipy import signal as sp_signal

from .models import CleaningReport


def detect_device_errors(
    x: np.ndarray,
    dataset_id: str = "",
    error_threshold: float = -1000.0,
) -> np.ndarray:
    """Detect device error/saturation codes (e.g., -5000 in Calibration dataset)."""
    x_arr = np.asarray(x, dtype=np.float64)
    mask = np.zeros(len(x_arr), dtype=bool)
    finite = np.isfinite(x_arr)
    if dataset_id == "calibration":
        mask[finite] = x_arr[finite] <= error_threshold
    else:
        # Also catch explicit -5000 sentinel if present in any dataset
        mask[finite] = np.isclose(x_arr[finite], -5000.0, atol=1e-6)
    return mask


def _longest_true_run(mask: np.ndarray) -> int:
    if len(mask) == 0 or not np.any(mask):
        return 0
    padded = np.concatenate(([False], mask, [False]))
    diffs = np.diff(padded.astype(np.int8))
    starts = np.where(diffs == 1)[0]
    ends = np.where(diffs == -1)[0]
    return int(np.max(ends - starts)) if len(starts) > 0 else 0


def detect_spikes_mad(
    x: np.ndarray,
    window: int = 9,
    n_sigma: float = 5.0,
    valid_mask: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Detect extreme impulsive spikes using local median + 1.4826 * MAD (first-diff aware)."""
    n = len(x)
    spikes = np.zeros(n, dtype=bool)
    if n < 5:
        return spikes

    w = max(3, int(window))
    if w % 2 == 0:
        w += 1
    half = w // 2

    if valid_mask is None:
        valid_mask = np.isfinite(x)

    for i in range(n):
        if not valid_mask[i]:
            continue
        lo = max(0, i - half)
        hi = min(n, i + half + 1)
        seg = x[lo:hi]
        seg_valid = seg[valid_mask[lo:hi]]
        if len(seg_valid) < 3:
            continue
        med = float(np.median(seg_valid))
        mad = float(np.median(np.abs(seg_valid - med)))
        scale = 1.4826 * mad
        if scale > 1e-12:
            if abs(x[i] - med) > n_sigma * scale:
                spikes[i] = True
    return spikes


def reconstruct_local(x: np.ndarray, bad_mask: np.ndarray) -> np.ndarray:
    """Locally reconstruct short invalid/spike points via linear interpolation."""
    out = np.asarray(x, dtype=np.float64).copy()
    n = len(out)
    if n == 0 or not np.any(bad_mask):
        return out
    good = ~bad_mask & np.isfinite(out)
    if not np.any(good):
        return np.zeros(n, dtype=np.float64)
    idx = np.arange(n, dtype=np.float64)
    out[bad_mask] = np.interp(idx[bad_mask], idx[good], out[good])
    return out


def audit_axis_regularity(axis_values: np.ndarray) -> Tuple[bool, Optional[float], Optional[float], Optional[float]]:
    """Verify whether the independent axis has uniform step size dt."""
    a = np.asarray(axis_values, dtype=np.float64)
    if len(a) < 2:
        return True, None, None, None
    diffs = np.diff(a)
    finite_diffs = diffs[np.isfinite(diffs)]
    if len(finite_diffs) == 0:
        return False, None, None, None
    dt_med = float(np.median(finite_diffs))
    dt_min = float(np.min(finite_diffs))
    dt_max = float(np.max(finite_diffs))
    if dt_med <= 0.0:
        return False, dt_med, dt_min, dt_max
    # Regular if all positive steps are within 5% of median
    regular = bool(np.all(finite_diffs > 0) and (dt_max - dt_min) <= 0.05 * abs(dt_med) + 1e-9)
    return regular, dt_med, dt_min, dt_max


def compute_sample_hold_repeat_pct(x: np.ndarray) -> float:
    """Compute percentage of consecutive finite samples that are exactly equal."""
    arr = np.asarray(x, dtype=np.float64)
    if len(arr) < 2:
        return 0.0
    valid = np.isfinite(arr[:-1]) & np.isfinite(arr[1:])
    n_pairs = int(np.sum(valid))
    if n_pairs == 0:
        return 0.0
    repeats = int(np.sum(arr[:-1][valid] == arr[1:][valid]))
    return 100.0 * repeats / n_pairs


def segment_phases(x: np.ndarray) -> Dict[str, List[int]]:
    """Heuristic phase segmentation into preparation / baseline / exposure / recovery."""
    n = len(x)
    if n < 10:
        return {
            "preparation": [0, 0],
            "baseline": [0, max(0, n - 1)],
            "exposure": [0, max(0, n - 1)],
            "recovery": [max(0, n - 1), max(0, n - 1)],
        }
    prep_end = max(1, int(0.05 * n))
    base_end = max(prep_end + 1, int(0.15 * n))
    finite = np.nan_to_num(x, nan=float(np.nanmedian(x)) if np.any(np.isfinite(x)) else 0.0)
    peak_idx = int(np.argmax(np.abs(finite - np.median(finite[:base_end]))))
    peak_idx = max(base_end + 1, min(n - 2, peak_idx))
    return {
        "preparation": [0, prep_end],
        "baseline": [prep_end, base_end],
        "exposure": [base_end, peak_idx],
        "recovery": [peak_idx, n - 1],
    }


def apply_baseline_correction(
    x: np.ndarray,
    mode: str = "none",
    n_baseline: int = 10,
    detrend: bool = False,
) -> np.ndarray:
    """Apply baseline correction (none, difference, relative, zscore) and optional linear detrend."""
    arr = np.asarray(x, dtype=np.float64).copy()
    if len(arr) == 0:
        return arr

    nb = max(1, min(int(n_baseline), len(arr)))
    y0 = float(np.mean(arr[:nb]))

    mode_l = (mode or "none").lower()
    if mode_l == "none":
        out = arr
    elif mode_l == "difference":
        out = arr - y0
    elif mode_l in ("relative", "fractional"):
        denom = y0 if abs(y0) > 1e-12 else 1.0
        out = (arr - y0) / denom
    elif mode_l == "zscore":
        mu = float(np.mean(arr))
        sd = float(np.std(arr))
        if sd < 1e-12:
            out = np.zeros_like(arr)
        else:
            out = (arr - mu) / sd
    else:
        raise ValueError(f"Unsupported baseline mode: '{mode}'. Expected none/difference/relative/zscore.")

    if detrend and len(out) >= 2:
        out = sp_signal.detrend(out, type="linear")

    return out


def clean_signal(
    raw: np.ndarray,
    axis_values: np.ndarray,
    channel: str = "ch0",
    dataset_id: str = "",
    detect_spikes: bool = True,
    spike_window: int = 9,
    spike_nsigma: float = 5.0,
    baseline_mode: str = "none",
    n_baseline: int = 10,
    detrend: bool = False,
    long_saturation_pct: float = 1.0,
    long_saturation_run: int = 10,
) -> Tuple[np.ndarray, CleaningReport, np.ndarray]:
    """Execute Stage 2 Signal Cleaning & Preprocessing without modifying raw.

    Returns:
        cleaned: np.ndarray (float64, guaranteed finite)
        report: CleaningReport audit trail
        outlier_indices: np.ndarray of int indices flagged as invalid or spikes
    """
    raw_arr = np.asarray(raw, dtype=np.float64)
    n = len(raw_arr)
    warnings: List[str] = []

    nan_inf_mask = ~np.isfinite(raw_arr)
    dev_err_mask = detect_device_errors(raw_arr, dataset_id=dataset_id)
    invalid_mask = nan_inf_mask | dev_err_mask

    n_nan_inf = int(np.sum(nan_inf_mask))
    n_dev_err = int(np.sum(dev_err_mask))
    n_invalid = int(np.sum(invalid_mask))

    sat_fraction = (n_dev_err / n) if n > 0 else 0.0
    max_sat_run = _longest_true_run(dev_err_mask)
    long_sat = bool((sat_fraction * 100.0 > long_saturation_pct) or (max_sat_run >= long_saturation_run))

    if long_sat:
        sat_status = "excluded" if sat_fraction > 0.05 else "retained_with_warning"
        warnings.append(
            f"Long device saturation detected ({n_dev_err} pts, {sat_fraction*100:.2f}%, max run {max_sat_run}). "
            f"Status: {sat_status}."
        )
    elif n_dev_err > 0:
        sat_status = "ok"
        warnings.append(f"Short impulsive device dropout ({n_dev_err} pts) reconstructed locally.")
    else:
        sat_status = "ok"

    # Reconstruct invalid samples first so spike detector operates on finite data
    stage_a = reconstruct_local(raw_arr, invalid_mask)

    if detect_spikes and n >= 5:
        spike_mask = detect_spikes_mad(
            stage_a,
            window=spike_window,
            n_sigma=spike_nsigma,
            valid_mask=~invalid_mask,
        )
    else:
        spike_mask = np.zeros(n, dtype=bool)

    n_spikes = int(np.sum(spike_mask))
    cleaned_base = reconstruct_local(stage_a, spike_mask) if n_spikes > 0 else stage_a
    n_corrected = int(np.sum(invalid_mask | spike_mask))

    # Channel & axis audits
    finite_raw = raw_arr[~invalid_mask] if np.any(~invalid_mask) else np.array([0.0])
    raw_std = float(np.std(finite_raw))
    quasi_constant = bool(raw_std < 1e-12)
    if quasi_constant:
        warnings.append(f"Channel '{channel}' is quasi-constant (std={raw_std:.3e}); z-score guarded against div-by-zero.")

    dt_regular, dt_med, dt_min, dt_max = audit_axis_regularity(axis_values)
    if not dt_regular:
        warnings.append(
            f"Irregular independent axis detected (dt_min={dt_min}, dt_median={dt_med}, dt_max={dt_max})."
        )

    sh_pct = compute_sample_hold_repeat_pct(raw_arr)
    if sh_pct > 15.0:
        warnings.append(
            f"High sample-and-hold repeat rate ({sh_pct:.1f}%): sensor update rate may be slower than logging rate."
        )

    # Apply optional baseline correction & detrend on cleaned signal
    cleaned_final = apply_baseline_correction(
        cleaned_base,
        mode=baseline_mode,
        n_baseline=n_baseline,
        detrend=detrend,
    )

    outlier_indices = np.where(invalid_mask | spike_mask)[0]

    report = CleaningReport(
        channel=channel,
        n_samples=n,
        n_nan_inf=n_nan_inf,
        n_device_error=n_dev_err,
        n_invalid_total=n_invalid,
        n_spikes=n_spikes,
        n_corrected=n_corrected,
        long_saturation_flag=long_sat,
        saturation_status=sat_status,
        saturation_fraction=sat_fraction,
        quasi_constant=quasi_constant,
        raw_std=raw_std,
        dt_regular=dt_regular,
        dt_median=dt_med,
        dt_min=dt_min,
        dt_max=dt_max,
        sample_hold_repeat_pct=sh_pct,
        baseline_mode=baseline_mode,
        detrend_applied=detrend,
        warnings=warnings,
    )
    return cleaned_final, report, outlier_indices

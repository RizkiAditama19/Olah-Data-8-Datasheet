"""Stage 4b — Feature Extraction (Time-Domain + Spectral Features).

Computes per-channel and multi-channel features on Stage 2 cleaned (or Stage 3 filtered) signals:
- Time/Axis domain: mean, std, min, max, delta (max - baseline), AUC, max |dR/dt| or |dR/dV|, steady_state, rise_time
- Spectral domain (guarded by capability matrix): dominant_freq, band_power_low, band_power_high,
  spectral_centroid, and first K DFT magnitudes (Fourier descriptors).
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple
import numpy as np

from .capabilities import get_capability
from .cleaning import clean_signal
from .models import RecordingV2


def extract_channel_features(
    x: np.ndarray,
    axis_values: np.ndarray,
    dataset_id: str = "",
    fs: Optional[float] = 1.0,
    n_dft_bins: int = 8,
) -> Dict[str, float]:
    """Extract time/voltage-domain and (when permitted) spectral features for one 1D signal."""
    arr = np.asarray(x, dtype=np.float64)
    ax = np.asarray(axis_values, dtype=np.float64)
    n = len(arr)
    if n == 0:
        return {}

    n_base = max(1, min(15, n // 10 if n >= 20 else 1))
    base_val = float(np.mean(arr[:n_base]))
    shifted = arr - base_val

    mean_v = float(np.mean(arr))
    std_v = float(np.std(arr))
    min_v = float(np.min(arr))
    max_v = float(np.max(arr))
    delta_v = float(np.max(np.abs(shifted)))
    steady_v = float(np.mean(arr[-max(1, n // 10) :]))

    # Step size for AUC & derivative
    if len(ax) >= 2:
        diffs = np.diff(ax)
        pos_diffs = diffs[np.isfinite(diffs) & (diffs > 0)]
        step = float(np.median(pos_diffs)) if len(pos_diffs) > 0 else 1.0
    else:
        step = 1.0

    auc_v = float(np.trapezoid(shifted, dx=step)) if n > 1 else 0.0
    if n > 2:
        grad = np.gradient(arr, step)
        max_abs_deriv = float(np.max(np.abs(grad)))
    else:
        max_abs_deriv = 0.0

    cap = get_capability(dataset_id) if dataset_id else None
    deriv_key = "max_abs_dR_dV" if (cap and cap.axis_type == "heater_voltage_v") else "max_abs_dR_dt"

    feats: Dict[str, float] = {
        "mean": mean_v,
        "std": std_v,
        "min": min_v,
        "max": max_v,
        "delta": delta_v,
        "steady_state": steady_v,
        "auc": auc_v,
        deriv_key: max_abs_deriv,
        "energy": float(np.sum(shifted ** 2)),
    }

    # Spectral features ONLY if FFT is allowed by capability matrix
    allow_fft = cap.allow_fft if cap else True
    if allow_fft and n >= 4:
        fs_eff = float(fs) if (fs is not None and fs > 0) else (cap.fs if (cap and cap.fs) else 1.0)
        x_zm = arr - mean_v
        X = np.fft.rfft(x_zm)
        freqs = np.fft.rfftfreq(n, d=1.0 / fs_eff)
        mag = np.abs(X) / float(n)
        power = mag ** 2
        total_p = float(np.sum(power))

        if len(mag) > 1:
            dom_idx = int(np.argmax(mag[1:]) + 1)
            dom_freq = float(freqs[dom_idx])
        else:
            dom_freq = 0.0

        nyq = 0.5 * fs_eff
        low_mask = freqs <= 0.25 * nyq
        high_mask = freqs > 0.25 * nyq
        bp_low = float(np.sum(power[low_mask]))
        bp_high = float(np.sum(power[high_mask]))
        centroid = float(np.sum(freqs * mag) / np.sum(mag)) if float(np.sum(mag)) > 1e-12 else 0.0

        feats["dominant_freq"] = dom_freq
        feats["band_power_low"] = bp_low
        feats["band_power_high"] = bp_high
        feats["spectral_centroid"] = centroid
        feats["total_spectral_power"] = total_p

        k_bins = min(int(n_dft_bins), len(mag))
        for k in range(k_bins):
            feats[f"dft_mag_{k}"] = float(mag[k])
    else:
        feats["dominant_freq"] = 0.0
        feats["band_power_low"] = 0.0
        feats["band_power_high"] = 0.0
        feats["spectral_centroid"] = 0.0

    return feats


def extract_recording_feature_table(
    rec: RecordingV2,
    detect_spikes: bool = True,
    baseline_mode: str = "none",
) -> List[Dict[str, Any]]:
    """Extract per-channel feature rows for all gas channels of a recording."""
    rows: List[Dict[str, Any]] = []
    for ci, cname in enumerate(rec.gas_channels):
        raw = rec.gas_matrix[:, ci]
        cleaned, rep, _ = clean_signal(
            raw=raw,
            axis_values=rec.axis_values,
            channel=cname,
            dataset_id=rec.dataset_id,
            detect_spikes=detect_spikes,
            baseline_mode=baseline_mode,
        )
        feats = extract_channel_features(
            cleaned,
            rec.axis_values,
            dataset_id=rec.dataset_id,
            fs=rec.fs,
        )
        row: Dict[str, Any] = {"channel": cname, "quasi_constant": rep.quasi_constant}
        row.update(feats)
        rows.append(row)
    return rows


def build_dataset_feature_matrix(
    recordings: List[RecordingV2],
    max_channels: int = 39,
) -> Tuple[np.ndarray, List[str], List[str], List[str], List[str]]:
    """Build compact (N_rec, D) feature matrix across recordings for PCA, Drift, and ML.

    Returns:
        X: (N_rec, D) float64 finite feature matrix
        feature_names: List[str]
        labels: List[str]
        groups: List[str]
        recording_ids: List[str]
    """
    if not recordings:
        return np.zeros((0, 0), dtype=np.float64), [], [], [], []

    ch_names = recordings[0].gas_channels[:max_channels]
    feat_keys = ["mean", "delta", "std", "auc", "max_deriv"]
    feature_names = [f"{c}_{k}" for c in ch_names for k in feat_keys]

    X_rows: List[List[float]] = []
    labels: List[str] = []
    groups: List[str] = []
    rec_ids: List[str] = []

    for rec in recordings:
        row: List[float] = []
        n = rec.n_samples
        n_base = max(1, min(15, n // 10 if n >= 20 else 1))
        ax = rec.axis_values
        step = float(np.median(np.diff(ax))) if len(ax) >= 2 and np.median(np.diff(ax)) > 0 else 1.0

        for ci in range(min(len(ch_names), rec.n_gas_channels)):
            raw = rec.gas_matrix[:, ci]
            cleaned, _, _ = clean_signal(
                raw=raw,
                axis_values=ax,
                channel=rec.gas_channels[ci],
                dataset_id=rec.dataset_id,
                detect_spikes=False,
                baseline_mode="none",
            )
            base_val = float(np.mean(cleaned[:n_base]))
            shifted = cleaned - base_val
            mean_v = float(np.mean(cleaned))
            delta_v = float(np.max(np.abs(shifted)))
            std_v = float(np.std(cleaned))
            auc_v = float(np.trapezoid(shifted, dx=step)) if n > 1 else 0.0
            max_d = float(np.max(np.abs(np.gradient(cleaned, step)))) if n > 2 else 0.0
            row.extend([mean_v, delta_v, std_v, auc_v, max_d])

        X_rows.append(row)
        labels.append(rec.label)
        groups.append(rec.group_id)
        rec_ids.append(rec.recording_id)

    X = np.nan_to_num(np.asarray(X_rows, dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0)
    return X, feature_names, labels, groups, rec_ids

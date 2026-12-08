"""Dataset-Specific Physical & Chemical Diagnostics (View 10) for all 8 E-Nose Datasets."""

from __future__ import annotations

from typing import Any, Dict, List
import numpy as np

from .cleaning import clean_signal, compute_sample_hold_repeat_pct, detect_device_errors
from .convolution import first_order_inverse_compensate, normalized_xcorr, savgol_coeffs, convolve_with_boundary
from .filters import apply_filter
from .models import RecordingV2
from .spectral import compute_fft_analysis


def run_dataset_specific_diagnostic(
    rec: RecordingV2,
    all_recordings: List[RecordingV2],
    channel: str,
) -> Dict[str, Any]:
    """Compute unique physical/chemical diagnostic payload tailored to rec.dataset_id."""
    ds = rec.dataset_id
    raw = rec.get_channel(channel)
    cleaned, rep, _ = clean_signal(raw, rec.axis_values, channel=channel, dataset_id=ds, detect_spikes=True)

    if ds == "beef":
        tvc = rec.targets.get("tvc_series", np.zeros_like(cleaned))
        qual = rec.targets.get("quality_series", np.ones_like(cleaned))
        # Find quality transition times (minutes)
        transitions: List[Dict[str, Any]] = []
        for i in range(1, len(qual)):
            if qual[i] != qual[i - 1]:
                transitions.append(
                    {
                        "minute": float(rec.axis_values[i] / 60.0),
                        "from_class": int(qual[i - 1]),
                        "to_class": int(qual[i]),
                        "tvc": round(float(tvc[i]), 3),
                    }
                )
        return {
            "dataset_id": ds,
            "title": "Beef Cuts Spoilage — TVC & Quality Class Transitions",
            "summary": (
                f"Cut '{rec.display_name}': Ts=60 s ({rec.n_samples} min). "
                f"TVC range {float(np.nanmin(tvc)):.2f} .. {float(np.nanmax(tvc)):.2f}. "
                f"Detected {len(transitions)} spoilage class transition(s)."
            ),
            "x_label": "Time (min)",
            "y_label": "TVC / Normalized Sensor",
            "series_a_name": f"{channel} (cleaned)",
            "series_b_name": "TVC (log CFU/g)",
            "x_values": (rec.axis_values / 60.0).tolist(),
            "series_a": cleaned.tolist(),
            "series_b": np.nan_to_num(tvc, nan=0.0).tolist(),
            "highlights": transitions[:12],
            "metrics": {
                "tvc_min": round(float(np.nanmin(tvc)), 3),
                "tvc_max": round(float(np.nanmax(tvc)), 3),
                "n_transitions": len(transitions),
                "duration_hours": round(float(rec.axis_values[-1] / 3600.0), 2),
            },
        }

    if ds == "pork":
        diffs = np.abs(np.diff(raw))
        unique_steps, counts = np.unique(np.round(diffs, 3), return_counts=True)
        step_hist = [{"step": float(u), "count": int(c)} for u, c in zip(unique_steps[:10], counts[:10])]
        n_unique_vals = int(len(np.unique(np.round(raw, 4))))
        return {
            "dataset_id": ds,
            "title": "Pork Adulteration — Coarse ADC Quantization & Metadata Conflict Audit",
            "summary": (
                f"Code '{rec.label}' (preserved verbatim): {n_unique_vals} unique ADC levels in {rec.n_samples} samples "
                f"(sample-and-hold repeat = {rep.sample_hold_repeat_pct:.1f}%). "
                "NOTE: Article [7] maps S000..S100 to % pork; IEEE DataPort reverses beef/pork order."
            ),
            "x_label": "Time (s)",
            "y_label": "ADC Counts",
            "series_a_name": f"{channel} Raw ADC",
            "series_b_name": f"{channel} Savitzky-Golay (11,2)",
            "x_values": rec.axis_values.tolist(),
            "series_a": raw.tolist(),
            "series_b": apply_filter(cleaned, dataset_id=ds, filter_type="savgol", window=11, polyorder=2, fs=rec.fs)["filtered"].tolist(),
            "highlights": step_hist,
            "metrics": {
                "unique_adc_levels": n_unique_vals,
                "adc_span": round(float(np.max(raw) - np.min(raw)), 3),
                "sample_hold_pct": round(rep.sample_hold_repeat_pct, 2),
                "mixture_code": rec.label,
            },
        }

    if ds == "nh3_h2":
        cond_map = [
            {
                "recording_id": r.recording_id,
                "gas_a": float(r.targets.get("gas_a", 0.0)),
                "gas_b": float(r.targets.get("gas_b", 0.0)),
                "retained_anomaly": bool(r.metadata.get("retained_as_recorded", False)),
            }
            for r in all_recordings
        ]
        # Compare feature 8 and feature 9 if available (Slide 31-34)
        ch_a = "feature 8" if "feature 8" in rec.gas_channels else rec.gas_channels[0]
        ch_b = "feature 9" if "feature 9" in rec.gas_channels else rec.gas_channels[min(1, len(rec.gas_channels) - 1)]
        xa = rec.get_channel(ch_a)
        xb = rec.get_channel(ch_b)
        corr_89 = float(np.corrcoef(xa, xb)[0, 1]) if (np.std(xa) > 1e-12 and np.std(xb) > 1e-12) else 0.0
        return {
            "dataset_id": ds,
            "title": "NH3-H2 Mixture — Condition Map & Multichannel Correlation (No Hz Axis)",
            "summary": (
                f"35 contiguous 1501-row blocks; no verified Hz timestamp (axis = sample_index). "
                f"Condition (180, 2) retained verbatim. Corr({ch_a}, {ch_b}) = {corr_89:.6f}."
            ),
            "x_label": "Sample Index (n)",
            "y_label": "Normalized Response",
            "series_a_name": ch_a,
            "series_b_name": ch_b,
            "x_values": rec.axis_values.tolist(),
            "series_a": xa.tolist(),
            "series_b": xb.tolist(),
            "highlights": cond_map[:15],
            "metrics": {
                "n_blocks": len(all_recordings),
                "gas_a": float(rec.targets.get("gas_a", 0.0)),
                "gas_b": float(rec.targets.get("gas_b", 0.0)),
                "corr_f8_f9": round(corr_89, 6),
            },
        }

    if ds == "explosives":
        # RESTRICTED ACADEMIC MODE: Generic waveform DSP only (1st-order inverse + causal vs zero-phase shift)
        comp = first_order_inverse_compensate(cleaned, dt=1.0, tau=6.0, sg_window=9, sg_poly=2)
        f_causal = apply_filter(cleaned, dataset_id=ds, filter_type="butterworth_lowpass", order=4, cutoff=0.03, zero_phase=False, fs=1.0)
        f_zp = apply_filter(cleaned, dataset_id=ds, filter_type="butterworth_lowpass", order=4, cutoff=0.03, zero_phase=True, fs=1.0)
        return {
            "dataset_id": ds,
            "title": "Mixed Explosives [DSP-ONLY MODE] — 1st-Order Dynamic Compensation & Phase Shift",
            "summary": (
                "RESTRICTED ACADEMIC MODE: Generic waveform DSP only (classification/detection BLOCKED). "
                f"Causal Butterworth (fc=0.03 Hz) shifts peak by {f_causal['metrics']['peak_shift_samples']:+.1f} s; "
                f"zero-phase filtfilt shifts by {f_zp['metrics']['peak_shift_samples']:+.1f} s."
            ),
            "x_label": "Time (s)",
            "y_label": "MOX Response (counts)",
            "series_a_name": f"{channel} Measured y = c * h",
            "series_b_name": "Inverse 1st-Order c_hat = y + 6*dy/dt",
            "x_values": rec.axis_values.tolist(),
            "series_a": cleaned.tolist(),
            "series_b": comp["compensated"].tolist(),
            "highlights": [
                {"metric": "Causal Peak Shift (s)", "value": f_causal["metrics"]["peak_shift_samples"]},
                {"metric": "Zero-Phase Peak Shift (s)", "value": f_zp["metrics"]["peak_shift_samples"]},
                {"metric": "Assumed Sensor Tau (s)", "value": 6.0},
            ],
            "metrics": {
                "causal_peak_shift_s": f_causal["metrics"]["peak_shift_samples"],
                "zero_phase_peak_shift_s": f_zp["metrics"]["peak_shift_samples"],
                "tau_seconds": 6.0,
                "restricted_mode": True,
            },
        }

    if ds == "polymer":
        # Savitzky-Golay derivative onset detection (4*MAD threshold, Modul Fig 2.2) + matched-filter xcorr
        h_d = savgol_coeffs(window=9, polyorder=2, deriv=1, delta=30.0)
        dr_dt = convolve_with_boundary(cleaned, h_d, mode="same", boundary="odd")
        mad = float(np.median(np.abs(dr_dt - np.median(dr_dt))))
        thresh = 4.0 * 1.4826 * mad
        above = np.where(dr_dt > thresh)[0]
        onsets: List[int] = []
        for idx in above:
            if not onsets or (idx - onsets[-1]) >= 40:
                onsets.append(int(idx))
        # Normalized xcorr with a 40-min (80-sample) template
        tpl = cleaned[: min(80, len(cleaned))]
        lags, r_xy = normalized_xcorr(cleaned, tpl)
        pos_mask = lags >= 0
        return {
            "dataset_id": ds,
            "title": "Polymer Vapor IDA — SG Derivative Onset Detection & Matched-Filter XCorr",
            "summary": (
                f"{rec.display_name} ({rec.n_samples} samples, Ts=30 s). "
                f"SG(9,2) derivative with 4*MAD threshold ({thresh:.3g}) detected {len(onsets)} exposure onset(s). "
                "ML disabled (no label columns in .xlsx)."
            ),
            "x_label": "Time (h)",
            "y_label": "dR/dt (Ohm/s)",
            "series_a_name": "SG Derivative dR/dt",
            "series_b_name": "Matched-Filter XCorr (scaled)",
            "x_values": (rec.axis_values / 3600.0).tolist(),
            "series_a": dr_dt.tolist(),
            "series_b": (r_xy[pos_mask][: len(cleaned)] * max(float(np.max(np.abs(dr_dt))), 1.0)).tolist(),
            "highlights": [{"onset_index": i, "time_h": round(float(rec.axis_values[i] / 3600.0), 2)} for i in onsets[:15]],
            "metrics": {
                "detected_onsets": len(onsets),
                "mad_threshold": round(thresh, 4),
                "duration_hours": round(float(rec.axis_values[-1] / 3600.0), 2),
            },
        }

    if ds == "staircase":
        # dR/dV thermal modulation derivative + voltage-domain FFT (cycles/V)
        dr_dv = np.gradient(cleaned, 0.2)
        fft_v = compute_fft_analysis(cleaned, dataset_id="staircase", fs=5.0, window_name="hann", detrend_linear=True)
        return {
            "dataset_id": ds,
            "title": "Staircase Thermal Modulation — dR/dV & Voltage-Domain Spectrum (cycles/V)",
            "summary": (
                f"{rec.display_name}: Independent axis is HEATER VOLTAGE 2.6..5.4 V (dV=0.2 V), NOT time. "
                f"Max |dR/dV| = {float(np.max(np.abs(dr_dv))):.4f}, dominant freq = {fft_v['dominant_freq']:.3f} cycles/V. "
                "Hz filters and temporal STFT are strictly DISABLED."
            ),
            "x_label": "Heater Voltage (V)",
            "y_label": "Response / dR/dV",
            "series_a_name": f"{channel} Response R(V)",
            "series_b_name": "Thermal Derivative dR/dV",
            "x_values": rec.axis_values.tolist(),
            "series_a": cleaned.tolist(),
            "series_b": dr_dv.tolist(),
            "highlights": [
                {"voltage_v": float(v), "r_val": round(float(rv), 5), "dr_dv": round(float(dv), 5)}
                for v, rv, dv in zip(rec.axis_values, cleaned, dr_dv)
            ],
            "metrics": {
                "max_abs_dR_dV": round(float(np.max(np.abs(dr_dv))), 5),
                "dominant_cycles_per_v": round(float(fft_v["dominant_freq"]), 4),
                "nyquist_cycles_per_v": 2.5,
                "voltage_steps": rec.n_samples,
            },
        }

    if ds == "calibration":
        dev_mask = detect_device_errors(raw, dataset_id="calibration")
        n_err = int(np.sum(dev_mask))
        sh_pct = compute_sample_hold_repeat_pct(raw)
        return {
            "dataset_id": ds,
            "title": "Calibration Chemicals — Device Error (-5000) & Sample-and-Hold Audit",
            "summary": (
                f"{rec.display_name} ({rec.batch_id}): {n_err} device-error/dropout points (<= -1000) "
                f"and {sh_pct:.1f}% consecutive sample-and-hold repeats on {channel}."
            ),
            "x_label": "Time (s)",
            "y_label": "Sensor Output",
            "series_a_name": f"{channel} Raw (with dropouts)",
            "series_b_name": f"{channel} Cleaned (Stage 2)",
            "x_values": rec.axis_values.tolist(),
            "series_a": np.nan_to_num(raw, nan=0.0).tolist(),
            "series_b": cleaned.tolist(),
            "highlights": [
                {"batch": rec.batch_id, "chemical": rec.label, "n_device_errors": n_err, "sample_hold_pct": round(sh_pct, 2)}
            ],
            "metrics": {
                "n_device_errors": n_err,
                "sample_hold_pct": round(sh_pct, 2),
                "saturation_status": rep.saturation_status,
                "batch": rec.batch_id,
            },
        }

    # 8. FRUIT: Async dt audit + AS7263 6-channel optical profile
    ts_s = rec.targets.get("timestamps_s")
    if ts_s is not None and len(ts_s) >= 2:
        dt_s = np.diff(ts_s)
        dt_med = float(np.median(dt_s))
        dt_min = float(np.min(dt_s))
        dt_max = float(np.max(dt_s))
    else:
        dt_s = np.array([0.0])
        dt_med = dt_min = dt_max = 0.0

    return {
        "dataset_id": ds,
        "title": "Fruits & Vegetables — Async Timestamp Gap Audit (Global FFT/STFT BLOCKED)",
        "summary": (
            f"{rec.display_name}: Asynchronous stream with dt_min={dt_min:.1f} s, dt_median={dt_med:.1f} s, "
            f"dt_max={dt_max:.1f} s ({dt_max/3600.0:.2f} h). Global FFT/STFT BLOCKED; MOS+NIR fuse strictly by (sample_id, label)."
        ),
        "x_label": "Sequential Row-Pair Index",
        "y_label": "log10(1 + dt_seconds)",
        "series_a_name": "log10(1 + dt_s) Inter-Sample Gap",
        "series_b_name": f"{channel} Raw Value",
        "x_values": list(range(len(dt_s))),
        "series_a": np.log10(1.0 + np.maximum(dt_s, 0.0)).tolist(),
        "series_b": raw[: len(dt_s)].tolist(),
        "highlights": [
            {"metric": "dt_min (s)", "value": round(dt_min, 2)},
            {"metric": "dt_median (s)", "value": round(dt_med, 2)},
            {"metric": "dt_max (h)", "value": round(dt_max / 3600.0, 2)},
            {"metric": "Unique Samples", "value": len(rec.metadata.get("unique_samples", []))},
        ],
        "metrics": {
            "dt_min_s": round(dt_min, 2),
            "dt_median_s": round(dt_med, 2),
            "dt_max_h": round(dt_max / 3600.0, 2),
            "n_unique_samples": len(rec.metadata.get("unique_samples", [])),
        },
    }

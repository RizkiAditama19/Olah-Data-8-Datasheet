"""Persistent stdin/stdout JSON-RPC Worker for Native Rust GUI (eframe/egui).

Architecture:
- Reads one JSON request per line from stdin, writes one JSON response per line to stdout.
- Preserves `request_id` and `dataset_generation` on every response so the Rust GUI
  can safely discard stale responses after rapid dataset switches.
- Caches loaded datasets in memory so switching recordings/channels/filters is instant.
- Never crashes on bad inputs or CapabilityViolationError; returns structured JSON errors.
"""

from __future__ import annotations

import json
import os
import sys
import traceback
from pathlib import Path
from typing import Any, Dict, List, Optional
import numpy as np

from .capabilities import CAPABILITY_MATRIX, CapabilityViolationError, DATASET_ORDER, get_capability
from .cleaning import clean_signal, segment_phases
from .convolution import run_convolution_lab
from .dataset_specific import run_dataset_specific_diagnostic
from .exporter import export_analysis_bundle
from .features import extract_recording_feature_table
from .filters import adaptive_filter_recommendation, apply_filter
from .loaders import audit_dataset_inventory, audit_recording_quality, load_dataset
from .modeling import run_classification, run_regression
from .models import RecordingV2
from .multivariate import run_calibration_drift_analysis, run_pca_analysis
from .signal_ops import combine_signals
from .spectral import compute_fft_analysis, compute_stft_spectrogram, compute_welch_psd
from .validation import run_validation_suite


def _downsample_1d(arr: np.ndarray, max_points: int = 2000) -> Tuple[List[float], int]:
    """Return finite float list downsampled by stride if longer than max_points."""
    n = len(arr)
    stride = max(1, (n + max_points - 1) // max_points) if n > max_points else 1
    sub = np.nan_to_num(arr[::stride], nan=0.0, posinf=0.0, neginf=0.0)
    return [float(v) for v in sub], stride


def _sanitize_json(obj: Any) -> Any:
    """Recursively convert numpy types and replace NaN/Inf with JSON-safe values."""
    if isinstance(obj, dict):
        return {str(k): _sanitize_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize_json(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return _sanitize_json(obj.tolist())
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating, float)):
        v = float(obj)
        if not np.isfinite(v):
            return 0.0
        return v
    if isinstance(obj, (np.bool_, bool)):
        return bool(obj)
    return obj


class EnoseWorker:
    """Stateful Python DSP engine backing the Rust desktop GUI."""

    def __init__(self, datasets_root: str | Path, exports_root: str | Path = "exports") -> None:
        self.datasets_root = Path(datasets_root)
        self.exports_root = Path(exports_root)
        self._cache: Dict[str, List[RecordingV2]] = {}
        self._last_filter_state: Dict[str, Any] = {}

    def _get_recordings(self, dataset_id: str, max_records: Optional[int] = None) -> List[RecordingV2]:
        if dataset_id not in self._cache:
            # Cap very large file-per-record sets only if requested, otherwise load full set
            # Calibration (419 txt) and Pork (420 csv) load in ~1-2s total.
            self._cache[dataset_id] = load_dataset(self.datasets_root, dataset_id, max_records=max_records)
        return self._cache[dataset_id]

    def _get_recording(self, dataset_id: str, recording_id: Optional[str] = None) -> RecordingV2:
        recs = self._get_recordings(dataset_id)
        if not recs:
            raise ValueError(f"No recordings found for dataset '{dataset_id}'.")
        if recording_id:
            for r in recs:
                if r.recording_id == recording_id:
                    return r
        return recs[0]

    def handle(self, req: Dict[str, Any]) -> Dict[str, Any]:
        cmd = str(req.get("cmd", "")).strip()
        params = req.get("params") or {}
        req_id = req.get("request_id", 0)
        ds_gen = req.get("dataset_generation", 0)

        try:
            data = self._dispatch(cmd, params)
            return _sanitize_json(
                {
                    "ok": True,
                    "cmd": cmd,
                    "request_id": req_id,
                    "dataset_generation": ds_gen,
                    "data": data,
                    "error": None,
                    "capability_blocked": False,
                }
            )
        except CapabilityViolationError as exc:
            return _sanitize_json(
                {
                    "ok": False,
                    "cmd": cmd,
                    "request_id": req_id,
                    "dataset_generation": ds_gen,
                    "data": None,
                    "error": str(exc),
                    "capability_blocked": True,
                }
            )
        except Exception as exc:
            return _sanitize_json(
                {
                    "ok": False,
                    "cmd": cmd,
                    "request_id": req_id,
                    "dataset_generation": ds_gen,
                    "data": None,
                    "error": f"{type(exc).__name__}: {exc}",
                    "traceback": traceback.format_exc(limit=4),
                    "capability_blocked": False,
                }
            )

    def _dispatch(self, cmd: str, p: Dict[str, Any]) -> Dict[str, Any]:
        if cmd == "ping":
            return {
                "status": "connected",
                "python_version": sys.version.split()[0],
                "datasets_root": str(self.datasets_root.resolve()),
                "datasets": DATASET_ORDER,
            }

        if cmd == "inventory":
            return {"datasets": audit_dataset_inventory(self.datasets_root)}

        if cmd == "load_dataset":
            ds_id = str(p["dataset_id"])
            cap = get_capability(ds_id)
            recs = self._get_recordings(ds_id)
            summaries = [
                {
                    "recording_id": r.recording_id,
                    "display_name": r.display_name,
                    "n_samples": r.n_samples,
                    "n_gas_channels": r.n_gas_channels,
                    "label": r.label,
                    "batch_id": r.batch_id,
                }
                for r in recs
            ]
            first = recs[0]
            return {
                "dataset_id": ds_id,
                "capability": cap.to_dict(),
                "n_recordings": len(recs),
                "recordings": summaries,
                "default_recording_id": first.recording_id,
                "gas_channels": first.gas_channels,
                "env_channels": first.env_channels,
            }

        if cmd == "explore_recording":
            ds_id = str(p["dataset_id"])
            rec = self._get_recording(ds_id, p.get("recording_id"))
            selected_channels = p.get("channels") or rec.gas_channels[: min(6, len(rec.gas_channels))]
            max_pts = int(p.get("max_points", 2000))
            ax_list, stride = _downsample_1d(rec.axis_values, max_pts)

            traces: Dict[str, List[float]] = {}
            for ch in selected_channels:
                if ch in rec.gas_channels or ch in rec.env_channels:
                    col = rec.get_channel(ch)
                    traces[ch] = [float(v) for v in np.nan_to_num(col[::stride], nan=0.0, posinf=0.0, neginf=0.0)]

            ch0 = selected_channels[0] if selected_channels else rec.gas_channels[0]
            phases = segment_phases(rec.get_channel(ch0))
            # Preview first 40 rows of raw table
            preview_n = min(40, rec.n_samples)
            preview_cols = rec.gas_channels[: min(8, len(rec.gas_channels))]
            preview_rows = []
            for i in range(preview_n):
                row_vals = [float(rec.axis_values[i])] + [
                    float(rec.gas_matrix[i, rec.gas_channels.index(c)]) for c in preview_cols
                ]
                preview_rows.append(row_vals)

            return {
                "recording": rec.summary_dict(),
                "axis_values": ax_list,
                "traces": traces,
                "phases": phases,
                "preview_headers": [rec.axis_label] + preview_cols,
                "preview_rows": preview_rows,
            }

        if cmd == "quality_audit":
            ds_id = str(p["dataset_id"])
            rec = self._get_recording(ds_id, p.get("recording_id"))
            channel = str(p.get("channel") or rec.gas_channels[0])
            qa = audit_recording_quality(rec)
            raw = rec.get_channel(channel)
            cleaned, rep, outliers = clean_signal(
                raw=raw,
                axis_values=rec.axis_values,
                channel=channel,
                dataset_id=ds_id,
                detect_spikes=bool(p.get("detect_spikes", True)),
                spike_window=int(p.get("spike_window", 9)),
                spike_nsigma=float(p.get("spike_nsigma", 5.0)),
                baseline_mode=str(p.get("baseline_mode", "none")),
                n_baseline=int(p.get("n_baseline", 10)),
                detrend=bool(p.get("detrend", False)),
            )
            ax_l, stride = _downsample_1d(rec.axis_values, 2000)
            raw_l = [float(v) for v in np.nan_to_num(raw[::stride], nan=0.0)]
            cln_l = [float(v) for v in cleaned[::stride]]
            outlier_pts = [
                [float(rec.axis_values[int(i)]), float(np.nan_to_num(raw[int(i)], nan=0.0))]
                for i in outliers[:200]
            ]
            return {
                "recording_audit": qa,
                "cleaning_report": rep.to_dict(),
                "axis_values": ax_l,
                "raw": raw_l,
                "cleaned": cln_l,
                "outlier_points": outlier_pts,
            }

        if cmd == "signal_ops":
            ds_id = str(p["dataset_id"])
            rec = self._get_recording(ds_id, p.get("recording_id"))
            ch_a = str(p.get("channel_a") or rec.gas_channels[0])
            ch_b = str(p.get("channel_b") or rec.gas_channels[min(1, len(rec.gas_channels) - 1)])
            xa, _, _ = clean_signal(rec.get_channel(ch_a), rec.axis_values, ch_a, ds_id)
            xb, _, _ = clean_signal(rec.get_channel(ch_b), rec.axis_values, ch_b, ds_id)
            cap = get_capability(ds_id)
            res = combine_signals(
                x=xa,
                z=xb,
                operation=str(p.get("operation", "add")),
                weight_a=float(p.get("weight_a", 1.0)),
                weight_b=float(p.get("weight_b", 1.0)),
                dt=cap.dt or 1.0,
                standardize_first=bool(p.get("standardize_first", False)),
            )
            ax_l, stride = _downsample_1d(rec.axis_values, 2000)
            res["axis_values"] = ax_l
            res["signal_a"] = [float(v) for v in xa[::stride]]
            res["signal_b"] = [float(v) for v in xb[::stride]]
            res["result"] = [float(v) for v in res["result"][::stride]]
            res["channel_a"] = ch_a
            res["channel_b"] = ch_b
            return res

        if cmd == "convolution":
            ds_id = str(p["dataset_id"])
            rec = self._get_recording(ds_id, p.get("recording_id"))
            channel = str(p.get("channel") or rec.gas_channels[0])
            cap = get_capability(ds_id)
            cleaned, _, _ = clean_signal(rec.get_channel(channel), rec.axis_values, channel, ds_id)
            res = run_convolution_lab(
                x=cleaned,
                kernel_type=str(p.get("kernel_type", "moving_average")),
                kernel_size=int(p.get("kernel_size", 11)),
                sigma=float(p.get("sigma", 2.5)),
                polyorder=int(p.get("polyorder", 2)),
                mode=str(p.get("mode", "same")),
                boundary=str(p.get("boundary", "reflect")),
                fs=cap.fs or 1.0,
                dt=cap.dt or 1.0,
            )
            ax_l, stride = _downsample_1d(rec.axis_values, 2000)
            out_arr = res["output"]
            out_l, _ = _downsample_1d(out_arr, 2000)
            out_ax = np.linspace(float(rec.axis_values[0]), float(rec.axis_values[-1]), len(out_l)).tolist()
            res["axis_values"] = ax_l
            res["cleaned"] = [float(v) for v in cleaned[::stride]]
            res["output_axis"] = out_ax
            res["output"] = out_l
            res["freq_unit"] = cap.freq_unit if cap.freq_unit != "blocked" else "cycles/sample"
            return res

        if cmd == "filter_lab":
            ds_id = str(p["dataset_id"])
            rec = self._get_recording(ds_id, p.get("recording_id"))
            channel = str(p.get("channel") or rec.gas_channels[0])
            cap = get_capability(ds_id)
            raw = rec.get_channel(channel)
            cleaned, rep, outliers = clean_signal(
                raw=raw,
                axis_values=rec.axis_values,
                channel=channel,
                dataset_id=ds_id,
                detect_spikes=bool(p.get("detect_spikes", True)),
                baseline_mode=str(p.get("baseline_mode", "none")),
                n_baseline=int(p.get("n_baseline", 10)),
                detrend=bool(p.get("detrend", False)),
            )
            fres = apply_filter(
                cleaned=cleaned,
                raw=raw,
                dataset_id=ds_id,
                filter_type=str(p.get("filter_type", "savgol")),
                window=int(p.get("window", 11)),
                sigma=float(p.get("sigma", 2.0)),
                polyorder=int(p.get("polyorder", 2)),
                n_sigma=float(p.get("n_sigma", 3.0)),
                trim_fraction=float(p.get("trim_fraction", 0.2)),
                cutoff=float(p.get("cutoff", 0.05)),
                cutoff_high=float(p.get("cutoff_high", 0.2)),
                order=int(p.get("order", 4)),
                numtaps=int(p.get("numtaps", 31)),
                fir_window=str(p.get("fir_window", "hamming")),
                btype=str(p.get("btype", "lowpass")),
                zero_phase=bool(p.get("zero_phase", True)),
                boundary=str(p.get("boundary", "reflect")),
                fs=cap.fs,
                dt=cap.dt or 1.0,
            )
            recs_table = adaptive_filter_recommendation(
                cleaned=cleaned,
                raw=raw,
                dataset_id=ds_id,
                fs=cap.fs,
                dt=cap.dt or 1.0,
                allow_hz_filters=cap.allow_hz_filters,
            )

            # Save full-res state for verified disk export
            self._last_filter_state = {
                "dataset_id": ds_id,
                "recording_id": rec.recording_id,
                "channel": channel,
                "axis_label": rec.axis_label,
                "axis_values": rec.axis_values,
                "raw": np.nan_to_num(raw, nan=0.0),
                "cleaned": cleaned,
                "filtered": fres["filtered"],
                "residual": fres["residual"],
                "filter_name": fres["filter_type"],
                "metrics": fres["metrics"],
                "cleaning_report": rep.to_dict(),
                "freq_axis": fres["diagnostics"].get("freqs"),
                "mag_db": fres["diagnostics"].get("mag_db"),
                "freq_unit": cap.freq_unit,
            }

            ax_l, stride = _downsample_1d(rec.axis_values, 2000)
            diag = dict(fres["diagnostics"])
            if "local_deviation" in diag:
                diag["local_deviation"] = [float(v) for v in diag["local_deviation"][::stride]]

            return {
                "dataset_id": ds_id,
                "recording_id": rec.recording_id,
                "channel": channel,
                "axis_label": rec.axis_label,
                "freq_unit": cap.freq_unit,
                "filter_type": fres["filter_type"],
                "note": fres["note"],
                "cleaning_report": rep.to_dict(),
                "metrics": fres["metrics"],
                "diagnostics": diag,
                "recommendations": recs_table,
                "axis_values": ax_l,
                "raw": [float(v) for v in np.nan_to_num(raw[::stride], nan=0.0)],
                "cleaned": [float(v) for v in cleaned[::stride]],
                "filtered": [float(v) for v in fres["filtered"][::stride]],
                "residual": [float(v) for v in fres["residual"][::stride]],
            }

        if cmd == "frequency":
            ds_id = str(p["dataset_id"])
            rec = self._get_recording(ds_id, p.get("recording_id"))
            channel = str(p.get("channel") or rec.gas_channels[0])
            cap = get_capability(ds_id)
            cleaned, _, _ = clean_signal(rec.get_channel(channel), rec.axis_values, channel, ds_id)

            win = str(p.get("window", "hann"))
            nfft = p.get("nfft")
            nfft_int = int(nfft) if nfft else None
            fft_res = compute_fft_analysis(
                cleaned,
                dataset_id=ds_id,
                fs=cap.fs,
                window_name=win,
                nfft=nfft_int,
                detrend_linear=bool(p.get("detrend_linear", True)),
            )
            welch_res = compute_welch_psd(
                cleaned,
                dataset_id=ds_id,
                fs=cap.fs,
                window_name=win,
                nperseg=int(p["nperseg"]) if p.get("nperseg") else None,
                overlap_ratio=float(p.get("overlap_ratio", 0.5)),
            )
            stft_res = None
            stft_blocked_msg = None
            if cap.allow_stft and len(cleaned) >= 16:
                try:
                    stft_res = compute_stft_spectrogram(
                        cleaned,
                        dataset_id=ds_id,
                        fs=cap.fs,
                        window_name=win,
                        overlap_ratio=float(p.get("stft_overlap", 0.75)),
                    )
                except Exception as exc:
                    stft_blocked_msg = str(exc)
            else:
                stft_blocked_msg = f"STFT disabled for '{cap.display_name}' (axis_type={cap.axis_type})."

            return {
                "dataset_id": ds_id,
                "channel": channel,
                "fft": fft_res,
                "welch": welch_res,
                "stft": stft_res,
                "stft_blocked_msg": stft_blocked_msg,
            }

        if cmd == "features":
            ds_id = str(p["dataset_id"])
            rec = self._get_recording(ds_id, p.get("recording_id"))
            rows = extract_recording_feature_table(
                rec,
                detect_spikes=bool(p.get("detect_spikes", True)),
                baseline_mode=str(p.get("baseline_mode", "none")),
            )
            return {
                "dataset_id": ds_id,
                "recording_id": rec.recording_id,
                "rows": rows,
            }

        if cmd == "pca":
            ds_id = str(p["dataset_id"])
            recs = self._get_recordings(ds_id)
            return run_pca_analysis(recs, n_components=int(p.get("n_components", 5)))

        if cmd == "dataset_specific":
            ds_id = str(p["dataset_id"])
            recs = self._get_recordings(ds_id)
            rec = self._get_recording(ds_id, p.get("recording_id"))
            channel = str(p.get("channel") or rec.gas_channels[0])
            res = run_dataset_specific_diagnostic(rec, recs, channel)
            # Downsample long x_values/series if > 2000 pts
            if len(res.get("x_values", [])) > 2000:
                stride = max(1, (len(res["x_values"]) + 1999) // 2000)
                res["x_values"] = res["x_values"][::stride]
                res["series_a"] = res["series_a"][::stride]
                res["series_b"] = res["series_b"][::stride]
            return res

        if cmd == "drift":
            ds_id = str(p["dataset_id"])
            recs = self._get_recordings(ds_id)
            return run_calibration_drift_analysis(
                recs,
                method=str(p.get("method", "ratio")),
                reference_chemicals=p.get("reference_chemicals"),
            )

        if cmd == "modeling":
            ds_id = str(p["dataset_id"])
            recs = self._get_recordings(ds_id)
            task = str(p.get("task", "classification")).lower()
            if task == "regression":
                return run_regression(
                    recs,
                    alpha=float(p.get("alpha", 1.0)),
                    n_splits=int(p.get("n_splits", 5)),
                )
            return run_classification(
                recs,
                model_name=str(p.get("model", "lda")),
                n_splits=int(p.get("n_splits", 5)),
                knn_k=int(p.get("knn_k", 5)),
            )

        if cmd == "validation":
            return run_validation_suite()

        if cmd == "export":
            ds_id = str(p.get("dataset_id") or self._last_filter_state.get("dataset_id", "beef"))
            out_dir = Path(p.get("output_dir") or self.exports_root)
            formats = p.get("formats") or ["png", "svg", "signal_csv", "features_csv", "json"]

            if not self._last_filter_state or self._last_filter_state.get("dataset_id") != ds_id:
                # Run default filter_lab first so export always has fresh data
                self._dispatch("filter_lab", {"dataset_id": ds_id, "recording_id": p.get("recording_id"), "channel": p.get("channel")})

            st = self._last_filter_state
            rec = self._get_recording(ds_id, st["recording_id"])
            feat_rows = extract_recording_feature_table(rec)
            return export_analysis_bundle(
                output_dir=out_dir,
                dataset_id=st["dataset_id"],
                recording_id=st["recording_id"],
                channel=st["channel"],
                axis_label=st["axis_label"],
                axis_values=st["axis_values"],
                raw=st["raw"],
                cleaned=st["cleaned"],
                filtered=st["filtered"],
                residual=st["residual"],
                filter_name=st["filter_name"],
                metrics=st["metrics"],
                cleaning_report=st["cleaning_report"],
                feature_rows=feat_rows,
                freq_axis=st.get("freq_axis"),
                mag_db=st.get("mag_db"),
                freq_unit=st.get("freq_unit", "Hz"),
                formats=formats,
            )

        raise ValueError(f"Unknown worker command: '{cmd}'")


def main() -> None:
    datasets_root = os.environ.get("ENOSE_DATASETS_DIR", "Datasets")
    exports_root = os.environ.get("ENOSE_EXPORTS_DIR", "exports")
    if len(sys.argv) >= 2:
        datasets_root = sys.argv[1]
    if len(sys.argv) >= 3:
        exports_root = sys.argv[2]

    worker = EnoseWorker(datasets_root=datasets_root, exports_root=exports_root)
    # Signal readiness immediately
    sys.stdout.write(json.dumps({"ok": True, "cmd": "ready", "version": "2.0.0"}) + "\n")
    sys.stdout.flush()

    for line in sys.stdin:
        text = line.strip()
        if not text:
            continue
        try:
            req = json.loads(text)
        except json.JSONDecodeError as exc:
            resp = {"ok": False, "error": f"Invalid JSON: {exc}", "request_id": 0, "dataset_generation": 0}
            sys.stdout.write(json.dumps(resp) + "\n")
            sys.stdout.flush()
            continue

        if req.get("cmd") == "shutdown":
            sys.stdout.write(json.dumps({"ok": True, "cmd": "shutdown"}) + "\n")
            sys.stdout.flush()
            break

        resp = worker.handle(req)
        sys.stdout.write(json.dumps(resp) + "\n")
        sys.stdout.flush()


if __name__ == "__main__":
    main()

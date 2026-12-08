"""Unified data structures for E-NOSE SIGNAL LAB V2.0."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional
import numpy as np


@dataclass
class DatasetCapability:
    """Scientific capability matrix entry for one of the 8 E-Nose datasets."""

    dataset_id: str
    order: int
    display_name: str
    short_name: str
    folder_keyword: str
    file_format: str
    axis_type: str  # "time_s", "sample_index", "heater_voltage_v", "async_timestamp"
    axis_label: str
    axis_unit: str
    freq_unit: str  # "Hz", "cycles/sample", "cycles/V", "blocked"
    fs: Optional[float]  # Sampling rate in native axis units (None if async/unknown)
    dt: Optional[float]  # Nominal step in native axis units
    regular_axis: bool
    allow_hz_filters: bool
    allow_fft: bool
    allow_stft: bool
    allow_classification: bool
    allow_regression: bool
    allow_drift_comp: bool
    restricted_mode: bool = False
    restricted_notice: str = ""
    scientific_notes: List[str] = field(default_factory=list)
    sensor_type: str = ""
    task_summary: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return {
            "dataset_id": self.dataset_id,
            "order": self.order,
            "display_name": self.display_name,
            "short_name": self.short_name,
            "folder_keyword": self.folder_keyword,
            "file_format": self.file_format,
            "axis_type": self.axis_type,
            "axis_label": self.axis_label,
            "axis_unit": self.axis_unit,
            "freq_unit": self.freq_unit,
            "fs": self.fs,
            "dt": self.dt,
            "regular_axis": self.regular_axis,
            "allow_hz_filters": self.allow_hz_filters,
            "allow_fft": self.allow_fft,
            "allow_stft": self.allow_stft,
            "allow_classification": self.allow_classification,
            "allow_regression": self.allow_regression,
            "allow_drift_comp": self.allow_drift_comp,
            "restricted_mode": self.restricted_mode,
            "restricted_notice": self.restricted_notice,
            "scientific_notes": list(self.scientific_notes),
            "sensor_type": self.sensor_type,
            "task_summary": self.task_summary,
        }


@dataclass
class RecordingV2:
    """Unified immutable-raw recording container across all 8 E-Nose datasets.

    Raw data is NEVER overwritten. Cleaning produces separate arrays & audit metadata.
    """

    dataset_id: str
    recording_id: str
    display_name: str
    source_path: str
    axis_values: np.ndarray  # shape (N,)
    axis_type: str
    axis_label: str
    axis_unit: str
    fs: Optional[float]
    gas_channels: List[str]
    gas_matrix: np.ndarray  # shape (N, C_gas), float64 (may contain NaN/-5000 raw)
    env_channels: List[str] = field(default_factory=list)
    env_matrix: Optional[np.ndarray] = None  # shape (N, C_env)
    label: str = ""
    group_id: str = ""  # Experiment / cut / replicate / sample_id for GroupKFold
    batch_id: str = ""  # e.g., "Batch 1 (Dec 2021)" / "Batch 2 (Apr 2022)"
    targets: Dict[str, Any] = field(default_factory=dict)  # e.g. TVC, Gas A, Gas B, per-sample labels
    phase_markers: Dict[str, List[int]] = field(default_factory=dict)
    metadata: Dict[str, Any] = field(default_factory=dict)

    @property
    def n_samples(self) -> int:
        return int(self.gas_matrix.shape[0])

    @property
    def n_gas_channels(self) -> int:
        return int(self.gas_matrix.shape[1]) if self.gas_matrix.ndim == 2 else 0

    def get_channel(self, channel_name: str) -> np.ndarray:
        if channel_name in self.gas_channels:
            idx = self.gas_channels.index(channel_name)
            return self.gas_matrix[:, idx].astype(np.float64, copy=True)
        if self.env_matrix is not None and channel_name in self.env_channels:
            idx = self.env_channels.index(channel_name)
            return self.env_matrix[:, idx].astype(np.float64, copy=True)
        raise KeyError(f"Channel '{channel_name}' not found in recording '{self.recording_id}'")

    def summary_dict(self) -> Dict[str, Any]:
        return {
            "dataset_id": self.dataset_id,
            "recording_id": self.recording_id,
            "display_name": self.display_name,
            "source_path": self.source_path,
            "n_samples": self.n_samples,
            "n_gas_channels": self.n_gas_channels,
            "gas_channels": list(self.gas_channels),
            "env_channels": list(self.env_channels),
            "axis_type": self.axis_type,
            "axis_label": self.axis_label,
            "axis_unit": self.axis_unit,
            "fs": self.fs,
            "label": self.label,
            "group_id": self.group_id,
            "batch_id": self.batch_id,
            "metadata": self.metadata,
        }


@dataclass
class CleaningReport:
    """Audit trail produced by Stage 2 (Signal Cleaning & Preprocessing)."""

    channel: str
    n_samples: int
    n_nan_inf: int
    n_device_error: int
    n_invalid_total: int
    n_spikes: int
    n_corrected: int
    long_saturation_flag: bool
    saturation_status: str  # "ok", "retained_with_warning", "excluded"
    saturation_fraction: float
    quasi_constant: bool
    raw_std: float
    dt_regular: bool
    dt_median: Optional[float]
    dt_min: Optional[float]
    dt_max: Optional[float]
    sample_hold_repeat_pct: float
    baseline_mode: str
    detrend_applied: bool
    warnings: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "channel": self.channel,
            "n_samples": self.n_samples,
            "n_nan_inf": self.n_nan_inf,
            "n_device_error": self.n_device_error,
            "n_invalid_total": self.n_invalid_total,
            "n_spikes": self.n_spikes,
            "n_corrected": self.n_corrected,
            "long_saturation_flag": self.long_saturation_flag,
            "saturation_status": self.saturation_status,
            "saturation_fraction": self.saturation_fraction,
            "quasi_constant": self.quasi_constant,
            "raw_std": self.raw_std,
            "dt_regular": self.dt_regular,
            "dt_median": self.dt_median,
            "dt_min": self.dt_min,
            "dt_max": self.dt_max,
            "sample_hold_repeat_pct": self.sample_hold_repeat_pct,
            "baseline_mode": self.baseline_mode,
            "detrend_applied": self.detrend_applied,
            "warnings": list(self.warnings),
        }

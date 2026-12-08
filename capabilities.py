"""Scientific Capability Matrix & Guards for all 8 E-Nose Datasets.

Enforces all physical, mathematical, and academic rules from:
- Modul_SPS_Lanjut_Pengolahan_Sinyal_ENose.pdf
- SPS_160_Slide_Akademik.pdf
"""

from __future__ import annotations

from typing import Dict, List
from .models import DatasetCapability


CAPABILITY_MATRIX: Dict[str, DatasetCapability] = {
    "beef": DatasetCapability(
        dataset_id="beef",
        order=1,
        display_name="01 Beef Cuts Spoilage",
        short_name="Beef Cuts",
        folder_keyword="beef cuts",
        file_format=".xlsx (12 sheets)",
        axis_type="time_s",
        axis_label="Time (s)",
        axis_unit="s",
        freq_unit="Hz",
        fs=1.0 / 60.0,
        dt=60.0,
        regular_axis=True,
        allow_hz_filters=True,
        allow_fft=True,
        allow_stft=True,
        allow_classification=True,
        allow_regression=True,
        allow_drift_comp=False,
        sensor_type="11 MOS (MQ135..MQ9)",
        task_summary="Spoilage 4-class & TVC regression (GroupKFold by cut)",
        scientific_notes=[
            "Ts = 60 s (1 min), fs = 1/60 Hz, Nyquist = 1/120 Hz (0.5 cycles/min).",
            "12 sheets represent 12 beef cuts; NEVER concatenate sheets for FFT or random-split rows.",
            "Validation MUST use GroupKFold / leave-one-cut-out by cut sheet to prevent temporal leakage.",
        ],
    ),
    "pork": DatasetCapability(
        dataset_id="pork",
        order=2,
        display_name="02 Pork Adulteration",
        short_name="Pork Adulteration",
        folder_keyword="pork adulteration",
        file_format=".csv (420 files, S000..S100)",
        axis_type="time_s",
        axis_label="Time (s)",
        axis_unit="s",
        freq_unit="Hz",
        fs=0.5,
        dt=2.0,
        regular_axis=True,
        allow_hz_filters=True,
        allow_fft=True,
        allow_stft=True,
        allow_classification=True,
        allow_regression=False,
        allow_drift_comp=False,
        sensor_type="8 MOS (MQ) + T, RH",
        task_summary="7-class mixture S000..S100 (GroupKFold by replicate)",
        scientific_notes=[
            "Cycle duration 120 s with 60 samples -> Ts = 2.0 s, fs = 0.5 Hz, df = 1/120 Hz.",
            "Original codes S000..S100 are preserved verbatim.",
            "LABEL METADATA CONFLICT NOTICE: Data in Brief article [7] interprets S000..S100 as % pork in mixture, "
            "whereas IEEE DataPort / accompanying PDF lists composition in reverse order (grams of beef). Always cross-check metadata.",
            "Coarse ADC quantization (1-3 counts) limits high-frequency derivative methods.",
        ],
    ),
    "nh3_h2": DatasetCapability(
        dataset_id="nh3_h2",
        order=3,
        display_name="03 NH3-H2 Mixture",
        short_name="NH3-H2 Mixture",
        folder_keyword="NH3H2",
        file_format=".csv (35 blocks x 1501 rows)",
        axis_type="sample_index",
        axis_label="Sample Index (n)",
        axis_unit="samples",
        freq_unit="cycles/sample",
        fs=1.0,
        dt=1.0,
        regular_axis=True,
        allow_hz_filters=False,
        allow_fft=True,
        allow_stft=True,
        allow_classification=False,
        allow_regression=True,
        allow_drift_comp=False,
        sensor_type="10 normalized sensor channels",
        task_summary="Dual-output regression (Gas A & Gas B) with GroupKFold",
        scientific_notes=[
            "No verified timestamp or physical Hz sampling rate in source documentation.",
            "Axis is stored row index (sample_index); spectrum is strictly in cycles/sample.",
            "Hz-based IIR/FIR filters are DISABLED because fs (Hz) is unknown.",
            "Recorded condition (180, 2) is retained verbatim without silent auto-correction.",
            "NEVER filter across condition boundaries (35 contiguous 1501-row blocks).",
        ],
    ),
    "explosives": DatasetCapability(
        dataset_id="explosives",
        order=4,
        display_name="04 Mixed Explosives (DSP Only)",
        short_name="Mixed Explosives",
        folder_keyword="explosives",
        file_format=".h5 (420 x 7 x 300)",
        axis_type="time_s",
        axis_label="Time (s)",
        axis_unit="s",
        freq_unit="Hz",
        fs=1.0,
        dt=1.0,
        regular_axis=True,
        allow_hz_filters=True,
        allow_fft=True,
        allow_stft=True,
        allow_classification=False,
        allow_regression=False,
        allow_drift_comp=False,
        restricted_mode=True,
        restricted_notice=(
            "RESTRICTED ACADEMIC MODE = GENERIC WAVEFORM DSP ONLY. "
            "Classification, target detection, and threat alerting are strictly BLOCKED in backend and UI."
        ),
        sensor_type="6 MOX + 1 temperature (1 Hz)",
        task_summary="Generic waveform DSP only (classification/detection BLOCKED)",
        scientific_notes=[
            "RESTRICTED ACADEMIC MODE: Exploratory waveform DSP (cleaning, smoothing, convolution, causal vs zero-phase filtering, FFT) ONLY.",
            "Classification, target detection, and threat alerting are strictly DISABLED.",
            "Fast transient MOX response (1 Hz, 300 s): ideal for demonstrating causal lfilter peak shift vs zero-phase filtfilt.",
        ],
    ),
    "polymer": DatasetCapability(
        dataset_id="polymer",
        order=5,
        display_name="05 Polymer Vapor IDA Arrays",
        short_name="Polymer IDA",
        folder_keyword="Spiking Neural Network",
        file_format=".xlsx (Raw Data, 8 IDA x 3800 x 7)",
        axis_type="time_s",
        axis_label="Time (s)",
        axis_unit="s",
        freq_unit="Hz",
        fs=1.0 / 30.0,
        dt=30.0,
        regular_axis=True,
        allow_hz_filters=True,
        allow_fft=True,
        allow_stft=True,
        allow_classification=False,
        allow_regression=False,
        allow_drift_comp=False,
        sensor_type="56 polymer-carbon sensors (8 IDA arrays x 7)",
        task_summary="Waveform DSP, onset detection, xcorr & STFT (ML disabled: no labels in xlsx)",
        scientific_notes=[
            "8 IDA arrays x 3800 samples x 7 resistances (Ts = 30 s, 31.7 h, ~47 exposure cycles).",
            "Classification and regression are DISABLED because the .xlsx workbook contains no label/concentration columns.",
            "Ideal for Savitzky-Golay derivative onset detection, matched-filter cross-correlation, and STFT (~1.5 cycles/h).",
        ],
    ),
    "staircase": DatasetCapability(
        dataset_id="staircase",
        order=6,
        display_name="06 Staircase Thermal Modulation",
        short_name="Staircase Thermal",
        folder_keyword="Staircase thermal",
        file_format=".xlsx (99 x 15 voltage steps x 30 MOS)",
        axis_type="heater_voltage_v",
        axis_label="Heater Voltage (V)",
        axis_unit="V",
        freq_unit="cycles/V",
        fs=5.0,  # 1 / 0.2 V = 5 samples per Volt
        dt=0.2,
        regular_axis=True,
        allow_hz_filters=False,
        allow_fft=True,
        allow_stft=False,
        allow_classification=True,
        allow_regression=False,
        allow_drift_comp=False,
        sensor_type="30 MOS x 15 heater voltages (2.6..5.4 V)",
        task_summary="dR/dV thermal modulation DSP, cycles/V FFT & 11-odor GroupKFold",
        scientific_notes=[
            "Independent axis is HEATER VOLTAGE (2.6 to 5.4 V, dV = 0.2 V), NOT time!",
            "Use dR/dV derivative and voltage-domain FFT in cycles/V (Nyquist = 2.5 cycles/V).",
            "Time-domain Hz filters and temporal STFT are strictly DISABLED.",
        ],
    ),
    "calibration": DatasetCapability(
        dataset_id="calibration",
        order=7,
        display_name="07 Calibration Chemicals",
        short_name="Calibration Chem.",
        folder_keyword="Calibration chemicals",
        file_format=".txt (419 records, 2 batches, 39 gas + 7 env)",
        axis_type="time_s",
        axis_label="Time (s)",
        axis_unit="s",
        freq_unit="Hz",
        fs=1.0,
        dt=1.0,
        regular_axis=True,
        allow_hz_filters=True,
        allow_fft=True,
        allow_stft=True,
        allow_classification=True,
        allow_regression=False,
        allow_drift_comp=True,
        sensor_type="39 gas + 7 env channels (1 Hz)",
        task_summary="Dropout/-5000 audit, PCA, Silhouette drift ranking & cross-batch compensation",
        scientific_notes=[
            "419 recordings across Batch 1 (Dec 2021) and Batch 2 (Apr 2022), 14 chemicals x 3 concentrations.",
            "Device error code -5000 occurs in short impulsive dropouts (~53 files) and long saturations (~6 files).",
            "~25% sample-and-hold consecutive repeats affect high-frequency PSD (>0.05 Hz).",
            "Supports Silhouette Coefficient drift ranking and held-out Cross-Batch Drift Compensation (ratio/additive/affine).",
        ],
    ),
    "fruit": DatasetCapability(
        dataset_id="fruit",
        order=8,
        display_name="08 Fruits & Vegetables (MOS+NIR)",
        short_name="Fruits & Veg",
        folder_keyword="Fruits and Vegetables",
        file_format=".csv (40 files: MOS + AS7263 NIR)",
        axis_type="async_timestamp",
        axis_label="Async Timestamp (h)",
        axis_unit="h",
        freq_unit="blocked",
        fs=None,
        dt=None,
        regular_axis=False,
        allow_hz_filters=False,
        allow_fft=False,
        allow_stft=False,
        allow_classification=True,
        allow_regression=False,
        allow_drift_comp=False,
        sensor_type="MQ-4, MQ-135, TGS2602 + AS7263 (6 NIR ch.)",
        task_summary="Async timestamp audit & sample_id+label feature fusion (FFT/STFT BLOCKED)",
        scientific_notes=[
            "Asynchronous multi-rate streams with multi-hour/day gaps (median ~68 s, max >70 h).",
            "Global FFT, STFT, and Hz filters are strictly BLOCKED.",
            "Raw timelines are NEVER interpolated to merge MOS and NIR; features fuse strictly by sample_id + label.",
            "AS7263 NIR 6 values are labeled channel_1..channel_6 (source docs do not map exact wavelength order).",
        ],
    ),
}

DATASET_ORDER: List[str] = [
    "beef",
    "pork",
    "nh3_h2",
    "explosives",
    "polymer",
    "staircase",
    "calibration",
    "fruit",
]


class CapabilityViolationError(ValueError):
    """Raised when an operation violates a dataset's scientific capability matrix."""


def get_capability(dataset_id: str) -> DatasetCapability:
    if dataset_id not in CAPABILITY_MATRIX:
        raise KeyError(f"Unknown dataset_id: '{dataset_id}'. Expected one of {DATASET_ORDER}.")
    return CAPABILITY_MATRIX[dataset_id]


def require_capability(dataset_id: str, action: str) -> DatasetCapability:
    """Enforce scientific guardrails before executing DSP or ML operations."""
    cap = get_capability(dataset_id)
    if action == "hz_filter" and not cap.allow_hz_filters:
        raise CapabilityViolationError(
            f"Hz-based frequency-selective filtering is BLOCKED for '{cap.display_name}': "
            f"axis_type='{cap.axis_type}', regular_axis={cap.regular_axis}, freq_unit='{cap.freq_unit}'."
        )
    if action == "fft" and not cap.allow_fft:
        raise CapabilityViolationError(
            f"Global FFT/PSD is BLOCKED for '{cap.display_name}': "
            f"axis_type='{cap.axis_type}' is asynchronous/irregular."
        )
    if action == "stft" and not cap.allow_stft:
        raise CapabilityViolationError(
            f"Temporal STFT is BLOCKED for '{cap.display_name}': "
            f"axis_type='{cap.axis_type}' does not support time-frequency STFT."
        )
    if action == "classification" and not cap.allow_classification:
        if cap.restricted_mode:
            raise CapabilityViolationError(
                f"Classification is STRICTLY BLOCKED for '{cap.display_name}': {cap.restricted_notice}"
            )
        raise CapabilityViolationError(
            f"Classification is DISABLED for '{cap.display_name}' ({cap.task_summary})."
        )
    if action == "regression" and not cap.allow_regression:
        if cap.restricted_mode:
            raise CapabilityViolationError(
                f"Regression/Detection is STRICTLY BLOCKED for '{cap.display_name}': {cap.restricted_notice}"
            )
        raise CapabilityViolationError(
            f"Regression is DISABLED for '{cap.display_name}' ({cap.task_summary})."
        )
    if action == "drift_comp" and not cap.allow_drift_comp:
        raise CapabilityViolationError(
            f"Cross-batch drift compensation is only enabled for 'calibration', not '{dataset_id}'."
        )
    return cap

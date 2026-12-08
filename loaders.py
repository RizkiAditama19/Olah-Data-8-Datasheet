"""Stage 1 — Dynamic Raw Ingestion, Provenance Audit & 8-Dataset Loaders.

Rules:
- Dynamically discovers files under Datasets/ (ignoring __MACOSX, ._*, .DS_Store).
- Separates gas channels, environmental channels, and labels/targets.
- Preserves raw values verbatim (including NaN and -5000 error codes) for Stage 2 cleaning.
- Enforces the 8-dataset scientific capability matrix.
"""

from __future__ import annotations

import csv
import os
import re
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
import h5py
import numpy as np
import openpyxl

from .capabilities import CAPABILITY_MATRIX, DATASET_ORDER, get_capability
from .cleaning import audit_axis_regularity, compute_sample_hold_repeat_pct, detect_device_errors
from .models import RecordingV2


CALIBRATION_CHEM_MAP: Dict[str, str] = {
    "anqi": "ammonia",
    "ben": "benzene",
    "bingtong": "acetone",
    "jiaben": "toluene",
    "jiaquan": "formaldehyde",
    "silvyixi": "tetrachloroethylene",
    "siqingfunan": "tetrahydrofuran",
    "yibingchun": "isopropanol",
    "yichun": "ethanol",
    "yiquan": "acetaldehyde",
    "yisuan": "acetic_acid",
    "yisuanyizhi": "ethyl_acetate",
    "zhengdingan": "n-butylamine",
    "zhengjiwan": "n-hexane",
}


def _is_junk_path(path: Path) -> bool:
    parts = path.parts
    if any(p == "__MACOSX" for p in parts):
        return True
    name = path.name
    if name.startswith("._") or name == ".DS_Store" or name.lower() == "thumbs.db":
        return True
    return False


def find_dataset_folder(datasets_root: Path, dataset_id: str) -> Path:
    """Dynamically locate the folder for a given dataset_id under datasets_root."""
    cap = get_capability(dataset_id)
    kw = cap.folder_keyword.lower()
    if not datasets_root.exists():
        raise FileNotFoundError(f"Datasets root directory not found: {datasets_root}")
    for entry in sorted(datasets_root.iterdir()):
        if entry.is_dir() and kw in entry.name.lower():
            return entry
    raise FileNotFoundError(
        f"Could not find folder matching keyword '{cap.folder_keyword}' for dataset '{dataset_id}' in {datasets_root}"
    )


def _tvc_to_beef_label(tvc: float) -> int:
    if not np.isfinite(tvc):
        return 0
    if tvc < 3.0:
        return 1  # Excellent
    if tvc < 4.0:
        return 2  # Good
    if tvc < 5.0:
        return 3  # Acceptable
    return 4  # Spoiled


# ---------------------------------------------------------------------------
# 1. BEEF CUTS SPOILAGE (.xlsx, 12 sheets)
# ---------------------------------------------------------------------------
def load_beef(datasets_root: Path, max_records: Optional[int] = None) -> List[RecordingV2]:
    folder = find_dataset_folder(datasets_root, "beef")
    xlsx_files = [p for p in folder.rglob("*.xlsx") if not _is_junk_path(p)]
    if not xlsx_files:
        raise FileNotFoundError(f"No .xlsx file found in {folder}")
    xlsx_path = xlsx_files[0]

    wb = openpyxl.load_workbook(xlsx_path, read_only=True, data_only=True)
    recordings: List[RecordingV2] = []
    gas_cols = ["MQ135", "MQ136", "MQ137", "MQ138", "MQ2", "MQ3", "MQ4", "MQ5", "MQ6", "MQ8", "MQ9"]

    for idx, sheet_name in enumerate(wb.sheetnames):
        if max_records is not None and len(recordings) >= max_records:
            break
        ws = wb[sheet_name]
        rows_iter = ws.iter_rows(values_only=True)
        header = next(rows_iter, None)
        if not header:
            continue
        col_map = {str(h).strip(): i for i, h in enumerate(header) if h is not None}
        present_gas = [c for c in gas_cols if c in col_map]
        min_idx = col_map.get("Minute", 0)
        tvc_idx = col_map.get("TVC", 1)
        lbl_idx = col_map.get("Label", 2)

        minutes: List[float] = []
        tvcs: List[float] = []
        labels: List[int] = []
        gas_rows: List[List[float]] = []

        for r in rows_iter:
            if r is None or len(r) < 4 or r[min_idx] is None:
                continue
            try:
                m_val = float(r[min_idx])
            except (TypeError, ValueError):
                continue
            minutes.append(m_val)
            try:
                tvc_val = float(r[tvc_idx]) if r[tvc_idx] is not None else np.nan
            except (TypeError, ValueError):
                tvc_val = np.nan
            tvcs.append(tvc_val)

            raw_lbl = r[lbl_idx] if lbl_idx < len(r) else None
            if isinstance(raw_lbl, (int, float)) and np.isfinite(raw_lbl):
                labels.append(int(raw_lbl))
            else:
                labels.append(_tvc_to_beef_label(tvc_val))

            g_vals: List[float] = []
            for c in present_gas:
                ci = col_map[c]
                v = r[ci] if ci < len(r) else None
                try:
                    g_vals.append(float(v) if v is not None else np.nan)
                except (TypeError, ValueError):
                    g_vals.append(np.nan)
            gas_rows.append(g_vals)

        if not gas_rows:
            continue

        axis_s = np.asarray(minutes, dtype=np.float64) * 60.0
        gas_mat = np.asarray(gas_rows, dtype=np.float64)
        tvc_arr = np.asarray(tvcs, dtype=np.float64)
        lbl_arr = np.asarray(labels, dtype=np.int64)

        recordings.append(
            RecordingV2(
                dataset_id="beef",
                recording_id=f"beef_{idx+1:02d}_{sheet_name}",
                display_name=sheet_name,
                source_path=str(xlsx_path),
                axis_values=axis_s,
                axis_type="time_s",
                axis_label="Time (s)",
                axis_unit="s",
                fs=1.0 / 60.0,
                gas_channels=present_gas,
                gas_matrix=gas_mat,
                label=sheet_name,
                group_id=sheet_name,
                targets={
                    "tvc_series": tvc_arr,
                    "quality_series": lbl_arr,
                    "tvc_mean": float(np.nanmean(tvc_arr)),
                    "tvc_max": float(np.nanmax(tvc_arr)),
                },
                metadata={"sheet_name": sheet_name, "cut_index": idx + 1, "ts_seconds": 60.0},
            )
        )
    wb.close()
    return recordings


# ---------------------------------------------------------------------------
# 2. PORK ADULTERATION (CSV S000..S100, 420 files)
# ---------------------------------------------------------------------------
def load_pork(datasets_root: Path, max_records: Optional[int] = None) -> List[RecordingV2]:
    folder = find_dataset_folder(datasets_root, "pork")
    csv_files = sorted(p for p in folder.rglob("*.csv") if not _is_junk_path(p))
    if max_records is not None:
        csv_files = csv_files[:max_records]

    gas_names = ["MQ2", "MQ4", "MQ6", "MQ9", "MQ135", "MQ136", "MQ137", "MQ138"]
    env_names = ["Temp_C", "RH_pct"]
    recordings: List[RecordingV2] = []

    for path in csv_files:
        stem = path.stem  # e.g. S000_10
        m = re.match(r"^(S\d{3})_(\d+)$", stem, re.IGNORECASE)
        code = m.group(1).upper() if m else stem.split("_")[0].upper()
        rep = m.group(2) if m else "0"

        rows: List[List[float]] = []
        with open(path, "r", encoding="utf-8", errors="ignore") as f:
            reader = csv.reader(f)
            for r in reader:
                if not r:
                    continue
                try:
                    vals = [float(x) for x in r if x.strip() != ""]
                    if len(vals) >= 8:
                        rows.append(vals)
                except ValueError:
                    continue

        if not rows:
            continue
        arr = np.asarray(rows, dtype=np.float64)
        n = arr.shape[0]
        gas_mat = arr[:, :8]
        env_mat = arr[:, 8:10] if arr.shape[1] >= 10 else None
        axis_s = np.arange(n, dtype=np.float64) * 2.0  # 120 s / 60 samples = 2.0 s

        recordings.append(
            RecordingV2(
                dataset_id="pork",
                recording_id=stem,
                display_name=f"{code} (rep {rep})",
                source_path=str(path),
                axis_values=axis_s,
                axis_type="time_s",
                axis_label="Time (s)",
                axis_unit="s",
                fs=0.5,
                gas_channels=list(gas_names),
                gas_matrix=gas_mat,
                env_channels=list(env_names) if env_mat is not None else [],
                env_matrix=env_mat,
                label=code,
                group_id=f"rep_{rep}",
                metadata={
                    "mixture_code": code,
                    "replicate": int(rep) if rep.isdigit() else 0,
                    "label_conflict_note": (
                        "S000..S100 preserved verbatim. Article [7] maps S000..S100 to % pork, "
                        "whereas IEEE DataPort metadata reverses beef/pork order."
                    ),
                },
            )
        )
    return recordings


# ---------------------------------------------------------------------------
# 3. NH3-H2 MIXTURE (CSV, 35 contiguous blocks x 1501 rows)
# ---------------------------------------------------------------------------
def load_nh3_h2(datasets_root: Path, max_records: Optional[int] = None) -> List[RecordingV2]:
    folder = find_dataset_folder(datasets_root, "nh3_h2")
    csv_files = [p for p in folder.rglob("*.csv") if not _is_junk_path(p)]
    if not csv_files:
        raise FileNotFoundError(f"No .csv file found in {folder}")
    csv_path = csv_files[0]

    blocks: List[Tuple[Tuple[float, float, str], List[List[float]]]] = []
    cur_key: Optional[Tuple[float, float, str]] = None
    cur_rows: List[List[float]] = []

    with open(csv_path, "r", encoding="utf-8", errors="ignore") as f:
        reader = csv.reader(f)
        header = next(reader, None)
        gas_names = [h.strip() for h in header[:10]] if header and len(header) >= 10 else [f"feature {i+1}" for i in range(10)]
        for r in reader:
            if len(r) < 13:
                continue
            try:
                feats = [float(x) for x in r[:10]]
                gas_a = float(r[10])
                gas_b = float(r[11])
                lbl = r[12].strip()
            except ValueError:
                continue
            key = (gas_a, gas_b, lbl)
            if cur_key is None:
                cur_key = key
            if key != cur_key:
                blocks.append((cur_key, cur_rows))
                cur_key = key
                cur_rows = []
            cur_rows.append(feats)
    if cur_key is not None and cur_rows:
        blocks.append((cur_key, cur_rows))

    recordings: List[RecordingV2] = []
    for idx, ((gas_a, gas_b, lbl), rows) in enumerate(blocks):
        if max_records is not None and len(recordings) >= max_records:
            break
        mat = np.asarray(rows, dtype=np.float64)
        n = mat.shape[0]
        rec_id = f"nh3h2_{idx+1:02d}_A{int(gas_a)}_B{int(gas_b)}"
        recordings.append(
            RecordingV2(
                dataset_id="nh3_h2",
                recording_id=rec_id,
                display_name=f"Block {idx+1:02d} (GasA={gas_a:g}, GasB={gas_b:g})",
                source_path=str(csv_path),
                axis_values=np.arange(n, dtype=np.float64),
                axis_type="sample_index",
                axis_label="Sample Index (n)",
                axis_unit="samples",
                fs=1.0,
                gas_channels=list(gas_names),
                gas_matrix=mat,
                label=f"A{gas_a:g}_B{gas_b:g}",
                group_id=f"cond_{idx+1:02d}",
                targets={"gas_a": gas_a, "gas_b": gas_b, "raw_label": lbl},
                metadata={
                    "gas_a": gas_a,
                    "gas_b": gas_b,
                    "block_index": idx + 1,
                    "retained_as_recorded": (gas_a == 180.0 and gas_b == 2.0),
                },
            )
        )
    return recordings


# ---------------------------------------------------------------------------
# 4. MIXED EXPLOSIVES (HDF5 420 x 7 x 300, 1 Hz) — RESTRICTED DSP-ONLY MODE
# ---------------------------------------------------------------------------
def load_explosives(datasets_root: Path, max_records: Optional[int] = None) -> List[RecordingV2]:
    folder = find_dataset_folder(datasets_root, "explosives")
    h5_files = [p for p in folder.rglob("*.h5") if not _is_junk_path(p)]
    if not h5_files:
        raise FileNotFoundError(f"No .h5 file found in {folder}")
    h5_path = h5_files[0]

    with h5py.File(h5_path, "r") as f:
        key = list(f.keys())[0]
        data = np.asarray(f[key][:], dtype=np.float64)  # (420, 7, 300)

    n_rec = data.shape[0]
    if max_records is not None:
        n_rec = min(n_rec, max_records)

    gas_names = [f"MOX{i+1}" for i in range(6)]
    env_names = ["Temp"]
    recordings: List[RecordingV2] = []
    for i in range(n_rec):
        sample = data[i]  # (7, 300)
        gas_mat = sample[:6, :].T  # (300, 6)
        env_mat = sample[6:7, :].T  # (300, 1)
        n = gas_mat.shape[0]
        recordings.append(
            RecordingV2(
                dataset_id="explosives",
                recording_id=f"waveform_{i+1:03d}",
                display_name=f"Waveform {i+1:03d} (DSP Only)",
                source_path=str(h5_path),
                axis_values=np.arange(n, dtype=np.float64),
                axis_type="time_s",
                axis_label="Time (s)",
                axis_unit="s",
                fs=1.0,
                gas_channels=list(gas_names),
                gas_matrix=gas_mat,
                env_channels=list(env_names),
                env_matrix=env_mat,
                label="DSP_ONLY_RESTRICTED",
                group_id=f"wf_{i+1:03d}",
                metadata={"restricted_mode": True, "record_index": i},
            )
        )
    return recordings


# ---------------------------------------------------------------------------
# 5. POLYMER VAPOR IDA ARRAYS (.xlsx Raw Data, 8 IDA x 3800 x 7)
# ---------------------------------------------------------------------------
def load_polymer(datasets_root: Path, max_records: Optional[int] = None) -> List[RecordingV2]:
    folder = find_dataset_folder(datasets_root, "polymer")
    xlsx_files = [p for p in folder.rglob("*.xlsx") if not _is_junk_path(p)]
    if not xlsx_files:
        raise FileNotFoundError(f"No .xlsx file found in {folder}")
    xlsx_path = xlsx_files[0]

    wb = openpyxl.load_workbook(xlsx_path, read_only=True, data_only=True)
    ws = wb["Raw Data"] if "Raw Data" in wb.sheetnames else wb[wb.sheetnames[0]]
    rows_iter = ws.iter_rows(values_only=True)
    _row_ida = next(rows_iter, None)
    _row_sensor = next(rows_iter, None)

    data_rows: List[List[float]] = []
    for r in rows_iter:
        if r is None or len(r) < 56 or r[0] is None:
            continue
        try:
            vals = [float(x) if x is not None else np.nan for x in r[:56]]
            data_rows.append(vals)
        except (TypeError, ValueError):
            continue
    wb.close()

    full_mat = np.asarray(data_rows, dtype=np.float64)  # (3800, 56)
    n = full_mat.shape[0]
    axis_s = np.arange(n, dtype=np.float64) * 30.0  # Ts = 30 s

    recordings: List[RecordingV2] = []
    for ida_idx in range(8):
        if max_records is not None and len(recordings) >= max_records:
            break
        sub = full_mat[:, ida_idx * 7 : (ida_idx + 1) * 7]
        ch_names = [f"IDA{ida_idx+1}_S{s+1}" for s in range(7)]
        recordings.append(
            RecordingV2(
                dataset_id="polymer",
                recording_id=f"polymer_IDA{ida_idx+1}",
                display_name=f"IDA Array #{ida_idx+1} (7 sensors, 31.7 h)",
                source_path=str(xlsx_path),
                axis_values=axis_s,
                axis_type="time_s",
                axis_label="Time (s)",
                axis_unit="s",
                fs=1.0 / 30.0,
                gas_channels=ch_names,
                gas_matrix=sub,
                label="UNLABELED_WAVEFORM",
                group_id=f"IDA{ida_idx+1}",
                metadata={"ida_index": ida_idx + 1, "ts_seconds": 30.0, "has_labels": False},
            )
        )
    return recordings


# ---------------------------------------------------------------------------
# 6. STAIRCASE THERMAL MODULATION (.xlsx, 99 x 15 voltages x 30 MOS)
# ---------------------------------------------------------------------------
def load_staircase(datasets_root: Path, max_records: Optional[int] = None) -> List[RecordingV2]:
    folder = find_dataset_folder(datasets_root, "staircase")
    data_path = folder / "data.xlsx"
    label_path = folder / "label.xlsx"
    if not data_path.exists():
        raise FileNotFoundError(f"Missing data.xlsx in {folder}")

    wb_d = openpyxl.load_workbook(data_path, read_only=True, data_only=True)
    ws_d = wb_d[wb_d.sheetnames[0]]
    d_rows = [[float(x) if x is not None else np.nan for x in r[:450]] for r in ws_d.iter_rows(values_only=True) if r and r[0] is not None]
    wb_d.close()

    labels: List[int] = []
    if label_path.exists():
        wb_l = openpyxl.load_workbook(label_path, read_only=True, data_only=True)
        ws_l = wb_l[wb_l.sheetnames[0]]
        for r in ws_l.iter_rows(values_only=True):
            if r and r[0] is not None:
                labels.append(int(r[0]))
        wb_l.close()

    mat_all = np.asarray(d_rows, dtype=np.float64)  # (99, 450)
    voltages = np.round(np.linspace(2.6, 5.4, 15), 2)
    ch_names = [f"MOS_{i+1:02d}" for i in range(30)]

    n_rec = mat_all.shape[0]
    if max_records is not None:
        n_rec = min(n_rec, max_records)

    # Track per-odor replicate counter for GroupKFold
    odor_rep_counts: Dict[int, int] = {}
    recordings: List[RecordingV2] = []
    for i in range(n_rec):
        # 450 = 30 sensors x 15 heater voltage steps -> reshape (30, 15).T = (15, 30)
        gas_mat = mat_all[i].reshape(30, 15).T
        lbl_int = labels[i] if i < len(labels) else (i // 9) + 1
        odor_rep_counts[lbl_int] = odor_rep_counts.get(lbl_int, 0) + 1
        rep_idx = odor_rep_counts[lbl_int]
        recordings.append(
            RecordingV2(
                dataset_id="staircase",
                recording_id=f"staircase_{i+1:02d}_odor{lbl_int:02d}",
                display_name=f"Sample {i+1:02d} — Odor {lbl_int:02d} (rep {rep_idx})",
                source_path=str(data_path),
                axis_values=voltages.copy(),
                axis_type="heater_voltage_v",
                axis_label="Heater Voltage (V)",
                axis_unit="V",
                fs=5.0,  # 1 / 0.2 V
                gas_channels=list(ch_names),
                gas_matrix=gas_mat,
                label=f"Odor_{lbl_int:02d}",
                group_id=f"rep_{rep_idx}",
                metadata={"odor_id": lbl_int, "replicate": rep_idx, "dv_volts": 0.2},
            )
        )
    return recordings


# ---------------------------------------------------------------------------
# 7. CALIBRATION CHEMICALS (TXT Batch 1 & 2, 419 records, 39 gas + 7 env)
# ---------------------------------------------------------------------------
def _parse_calibration_meta(path: Path) -> Tuple[str, str, str, str]:
    """Extract (batch_id, chemical_en, conc_str, rep_str) from filename."""
    stem = path.stem  # e.g. 20220414-bingtong-30ppm-1 or 20211210-anqi-100ppm-1
    parts = stem.split("-")
    date_str = parts[0] if parts else ""
    if date_str.startswith("2021"):
        batch_id = "Batch 1 (Dec 2021)"
    elif date_str.startswith("2022"):
        batch_id = "Batch 2 (Apr 2022)"
    else:
        batch_id = "Batch Unknown"

    chem_raw = parts[1].lower() if len(parts) > 1 else "unknown"
    chem_en = CALIBRATION_CHEM_MAP.get(chem_raw, chem_raw)
    conc_str = parts[2] if len(parts) > 2 else ""
    rep_str = parts[3] if len(parts) > 3 else "1"
    return batch_id, chem_en, conc_str, rep_str


def load_calibration(datasets_root: Path, max_records: Optional[int] = None) -> List[RecordingV2]:
    folder = find_dataset_folder(datasets_root, "calibration")
    txt_files = sorted(
        p
        for p in folder.rglob("*.txt")
        if not _is_junk_path(p) and "readme" not in p.name.lower()
    )
    if max_records is not None:
        txt_files = txt_files[:max_records]

    env_names = [f"Env_{i+1}" for i in range(7)]
    gas_names = [f"G{i+1:02d}" for i in range(39)]
    recordings: List[RecordingV2] = []

    for path in txt_files:
        batch_id, chem_en, conc_str, rep_str = _parse_calibration_meta(path)
        env_rows: List[List[float]] = []
        gas_rows: List[List[float]] = []

        with open(path, "r", encoding="utf-8", errors="ignore") as f:
            for line in f:
                toks = line.strip().split()
                if len(toks) < 50:
                    continue
                # Tokens: [0]=idx [1]=seq [2]=date [3]=time [4]=phase [5:12]=7 env [12:51]=39 gas
                try:
                    nums = [float(t) for t in toks[5:51]]
                except ValueError:
                    continue
                if len(nums) == 46:
                    env_rows.append(nums[:7])
                    gas_rows.append(nums[7:46])

        if not gas_rows:
            continue
        gas_mat = np.asarray(gas_rows, dtype=np.float64)
        env_mat = np.asarray(env_rows, dtype=np.float64)
        n = gas_mat.shape[0]
        recordings.append(
            RecordingV2(
                dataset_id="calibration",
                recording_id=path.stem,
                display_name=f"{chem_en} {conc_str} ({batch_id[:7]}, #{rep_str})",
                source_path=str(path),
                axis_values=np.arange(n, dtype=np.float64),
                axis_type="time_s",
                axis_label="Time (s)",
                axis_unit="s",
                fs=1.0,
                gas_channels=list(gas_names),
                gas_matrix=gas_mat,
                env_channels=list(env_names),
                env_matrix=env_mat,
                label=chem_en,
                group_id=f"{chem_en}_{conc_str}_{batch_id[:7]}",
                batch_id=batch_id,
                metadata={
                    "chemical": chem_en,
                    "concentration": conc_str,
                    "replicate": rep_str,
                    "batch_id": batch_id,
                },
            )
        )
    return recordings


# ---------------------------------------------------------------------------
# 8. FRUITS & VEGETABLES (MOS + AS7263 NIR, 40 CSVs, async timestamps)
# ---------------------------------------------------------------------------
def _parse_utc_ts(ts_str: str) -> Optional[float]:
    s = ts_str.strip().replace(" UTC", "")
    for fmt in ("%Y-%m-%d %H:%M:%S", "%Y-%m-%dT%H:%M:%S"):
        try:
            return datetime.strptime(s, fmt).timestamp()
        except ValueError:
            continue
    return None


def load_fruit(datasets_root: Path, max_records: Optional[int] = None) -> List[RecordingV2]:
    """Load Fruits & Vegetables MOS and NIR streams WITHOUT interpolating across timelines.

    Also stores sample-level (sample_id + label) fusion records in metadata for Stage 4 ML.
    """
    folder = find_dataset_folder(datasets_root, "fruit")
    csv_files = sorted(p for p in folder.rglob("*.csv") if not _is_junk_path(p))

    recordings: List[RecordingV2] = []
    for path in csv_files:
        if max_records is not None and len(recordings) >= max_records:
            break
        commodity = path.parent.name
        fname = path.stem.lower()
        is_nir = "nir" in fname or "as7263" in fname
        sensor_tag = "AS7263_NIR" if is_nir else fname.split("-")[0].upper()

        timestamps: List[float] = []
        values_list: List[List[float]] = []
        sample_ids: List[str] = []
        labels: List[str] = []

        with open(path, "r", encoding="utf-8", errors="ignore") as f:
            reader = csv.DictReader(f)
            for row in reader:
                val_str = (row.get("value") or "").strip()
                ts_str = (row.get("created_at") or "").strip()
                lbl = (row.get("label") or "").strip()
                if ":" not in val_str:
                    continue
                sid, payload = val_str.split(":", 1)
                sid = sid.strip()
                ts = _parse_utc_ts(ts_str)
                if ts is None:
                    continue
                try:
                    if is_nir:
                        nums = [float(x) for x in payload.split(",") if x.strip() != ""]
                        if len(nums) != 6:
                            continue
                        values_list.append(nums)
                    else:
                        values_list.append([float(payload.strip())])
                except ValueError:
                    continue
                timestamps.append(ts)
                sample_ids.append(sid)
                labels.append(lbl)

        if not values_list:
            continue

        ts_arr = np.asarray(timestamps, dtype=np.float64)
        order = np.argsort(ts_arr)
        ts_arr = ts_arr[order]
        hours = (ts_arr - ts_arr[0]) / 3600.0
        mat = np.asarray(values_list, dtype=np.float64)[order]
        sids_sorted = [sample_ids[i] for i in order]
        lbls_sorted = [labels[i] for i in order]

        ch_names = [f"channel_{i+1}" for i in range(6)] if is_nir else [sensor_tag]
        recordings.append(
            RecordingV2(
                dataset_id="fruit",
                recording_id=f"fruit_{commodity}_{sensor_tag}",
                display_name=f"{commodity} — {sensor_tag} ({len(hours)} rows)",
                source_path=str(path),
                axis_values=hours,
                axis_type="async_timestamp",
                axis_label="Async Timestamp (h)",
                axis_unit="h",
                fs=None,
                gas_channels=ch_names,
                gas_matrix=mat,
                label=commodity,
                group_id=commodity,
                targets={
                    "sample_ids": sids_sorted,
                    "row_labels": lbls_sorted,
                    "timestamps_s": ts_arr,
                },
                metadata={
                    "commodity": commodity,
                    "sensor": sensor_tag,
                    "is_nir": is_nir,
                    "unique_samples": sorted(set(sids_sorted)),
                    "unique_labels": sorted(set(lbls_sorted)),
                },
            )
        )
    return recordings


def build_fruit_fused_table(recordings: List[RecordingV2]) -> Tuple[np.ndarray, List[str], List[str], List[str]]:
    """Fuse MOS + NIR features STRICTLY by (sample_id, label) without raw timeline interpolation."""
    # Bucket: (sample_id, label) -> {feature_name: list of values}
    buckets: Dict[Tuple[str, str], Dict[str, List[float]]] = {}
    commodities: Dict[Tuple[str, str], str] = {}

    for rec in recordings:
        if rec.dataset_id != "fruit":
            continue
        sids = rec.targets.get("sample_ids", [])
        lbls = rec.targets.get("row_labels", [])
        sensor = rec.metadata.get("sensor", "SENS")
        comm = rec.metadata.get("commodity", rec.label)
        for i in range(rec.n_samples):
            key = (sids[i], lbls[i])
            if key not in buckets:
                buckets[key] = {}
                commodities[key] = comm
            for ci, cname in enumerate(rec.gas_channels):
                fkey = f"{sensor}_{cname}"
                buckets[key].setdefault(fkey, []).append(float(rec.gas_matrix[i, ci]))

    all_keys = sorted({k for d in buckets.values() for k in d.keys()})
    X_rows: List[List[float]] = []
    y_labels: List[str] = []
    groups: List[str] = []
    feature_names: List[str] = []
    for k in all_keys:
        feature_names.extend([f"{k}_mean", f"{k}_std"])

    for (sid, lbl), fdict in sorted(buckets.items()):
        if not lbl:
            continue
        # Only keep pairs that have at least 2 sensor streams
        if len(fdict) < 2:
            continue
        row: List[float] = []
        for k in all_keys:
            vals = fdict.get(k, [])
            if vals:
                row.append(float(np.mean(vals)))
                row.append(float(np.std(vals)))
            else:
                row.append(np.nan)
                row.append(np.nan)
        X_rows.append(row)
        y_labels.append(lbl)
        groups.append(sid)

    if not X_rows:
        return np.zeros((0, 0), dtype=np.float64), [], [], []

    X = np.asarray(X_rows, dtype=np.float64)
    # Column-median impute missing modality slots safely (never timeline interpolation)
    for j in range(X.shape[1]):
        col = X[:, j]
        if np.any(~np.isfinite(col)):
            med = float(np.nanmedian(col)) if np.any(np.isfinite(col)) else 0.0
            col[~np.isfinite(col)] = med
            X[:, j] = col
    return X, y_labels, groups, feature_names


# ---------------------------------------------------------------------------
# UNIFIED DISPATCHER + INVENTORY AUDIT
# ---------------------------------------------------------------------------
_LOADERS = {
    "beef": load_beef,
    "pork": load_pork,
    "nh3_h2": load_nh3_h2,
    "explosives": load_explosives,
    "polymer": load_polymer,
    "staircase": load_staircase,
    "calibration": load_calibration,
    "fruit": load_fruit,
}


def load_dataset(
    datasets_root: str | Path,
    dataset_id: str,
    max_records: Optional[int] = None,
) -> List[RecordingV2]:
    """Load recordings for one of the 8 datasets."""
    if dataset_id not in _LOADERS:
        raise KeyError(f"Unknown dataset_id '{dataset_id}'. Expected one of {DATASET_ORDER}.")
    return _LOADERS[dataset_id](Path(datasets_root), max_records=max_records)


def audit_dataset_inventory(datasets_root: str | Path) -> List[Dict[str, Any]]:
    """Fast provenance inventory across all 8 datasets without loading every full file."""
    root = Path(datasets_root)
    inventory: List[Dict[str, Any]] = []
    for ds_id in DATASET_ORDER:
        cap = get_capability(ds_id)
        try:
            folder = find_dataset_folder(root, ds_id)
            valid_files = [p for p in folder.rglob("*") if p.is_file() and not _is_junk_path(p)]
            data_files = [
                p
                for p in valid_files
                if p.suffix.lower() in (".csv", ".xlsx", ".h5", ".txt") and "readme" not in p.name.lower()
            ]
            status = "ready"
            folder_name = folder.name
        except Exception as exc:
            valid_files = []
            data_files = []
            status = f"missing: {exc}"
            folder_name = ""

        entry = cap.to_dict()
        entry.update(
            {
                "status": status,
                "folder_name": folder_name,
                "n_valid_files": len(valid_files),
                "n_data_files": len(data_files),
            }
        )
        inventory.append(entry)
    return inventory


def audit_recording_quality(rec: RecordingV2) -> Dict[str, Any]:
    """Compute Stage 1+2 quality overview across ALL channels of a recording."""
    dt_regular, dt_med, dt_min, dt_max = audit_axis_regularity(rec.axis_values)
    channel_audits: List[Dict[str, Any]] = []
    total_nan = 0
    total_dev_err = 0
    quasi_const_channels: List[str] = []

    for ci, cname in enumerate(rec.gas_channels):
        col = rec.gas_matrix[:, ci]
        n_nan = int(np.sum(~np.isfinite(col)))
        dev_mask = detect_device_errors(col, dataset_id=rec.dataset_id)
        n_dev = int(np.sum(dev_mask))
        valid = col[np.isfinite(col) & (~dev_mask)]
        std_val = float(np.std(valid)) if len(valid) > 0 else 0.0
        qc = bool(std_val < 1e-12)
        if qc:
            quasi_const_channels.append(cname)
        sh_pct = compute_sample_hold_repeat_pct(col)
        total_nan += n_nan
        total_dev_err += n_dev
        channel_audits.append(
            {
                "channel": cname,
                "n_nan_inf": n_nan,
                "n_device_error": n_dev,
                "mean": float(np.mean(valid)) if len(valid) > 0 else 0.0,
                "std": std_val,
                "min": float(np.min(valid)) if len(valid) > 0 else 0.0,
                "max": float(np.max(valid)) if len(valid) > 0 else 0.0,
                "quasi_constant": qc,
                "sample_hold_repeat_pct": round(sh_pct, 2),
            }
        )

    # Exact duplicate row count (reported honestly, NOT silently deleted per Slide 147)
    n_dup_rows = 0
    if rec.n_samples > 1 and rec.n_gas_channels > 0:
        finite_mat = np.nan_to_num(rec.gas_matrix, nan=-999999.0)
        _, counts = np.unique(finite_mat, axis=0, return_counts=True)
        n_dup_rows = int(np.sum(counts[counts > 1] - 1))

    return {
        "dataset_id": rec.dataset_id,
        "recording_id": rec.recording_id,
        "n_samples": rec.n_samples,
        "n_gas_channels": rec.n_gas_channels,
        "n_env_channels": len(rec.env_channels),
        "axis_type": rec.axis_type,
        "axis_unit": rec.axis_unit,
        "fs": rec.fs,
        "dt_regular": dt_regular,
        "dt_median": dt_med,
        "dt_min": dt_min,
        "dt_max": dt_max,
        "total_nan_inf": total_nan,
        "total_device_error": total_dev_err,
        "duplicate_rows": n_dup_rows,
        "quasi_constant_channels": quasi_const_channels,
        "channels": channel_audits,
    }

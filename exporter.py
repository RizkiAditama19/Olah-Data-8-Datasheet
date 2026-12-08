"""Verified Disk Exporter — 300 DPI PNG (white bg), Vector SVG, Signal CSV, Features CSV, and Summary JSON."""

from __future__ import annotations

import csv
import json
import os
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional
import numpy as np

# Configure headless Agg backend & writable cache dir before importing pyplot
os.environ.setdefault("MPLCONFIGDIR", str(Path(os.environ.get("TEMP", ".")) / "enose_mpl_cache"))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def export_analysis_bundle(
    output_dir: str | Path,
    dataset_id: str,
    recording_id: str,
    channel: str,
    axis_label: str,
    axis_values: np.ndarray,
    raw: np.ndarray,
    cleaned: np.ndarray,
    filtered: np.ndarray,
    residual: np.ndarray,
    filter_name: str,
    metrics: Dict[str, Any],
    cleaning_report: Dict[str, Any],
    feature_rows: Optional[List[Dict[str, Any]]] = None,
    freq_axis: Optional[np.ndarray] = None,
    mag_db: Optional[np.ndarray] = None,
    freq_unit: str = "Hz",
    formats: Optional[List[str]] = None,
) -> Dict[str, Any]:
    """Export verified publication-ready figures and data artifacts to disk."""
    out_root = Path(output_dir)
    out_root.mkdir(parents=True, exist_ok=True)

    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    safe_rec = "".join(c if c.isalnum() or c in ("-", "_") else "_" for c in recording_id)[:40]
    safe_ch = "".join(c if c.isalnum() or c in ("-", "_") else "_" for c in channel)[:20]
    prefix = f"{dataset_id}_{safe_rec}_{safe_ch}_{ts}"

    req_formats = {f.lower() for f in (formats or ["png", "svg", "signal_csv", "features_csv", "json"])}
    written_files: List[Dict[str, Any]] = []

    def _record_file(kind: str, path: Path) -> None:
        if not path.exists() or path.stat().st_size == 0:
            raise IOError(f"Export verification failed: file '{path}' was not written or is empty.")
        written_files.append(
            {
                "kind": kind,
                "path": str(path.resolve()),
                "filename": path.name,
                "size_bytes": int(path.stat().st_size),
            }
        )

    # 1. Publication 300 DPI PNG + Vector SVG (Light Scientific white background)
    if "png" in req_formats or "svg" in req_formats:
        has_freq = freq_axis is not None and mag_db is not None and len(freq_axis) > 1
        n_rows = 3 if has_freq else 2
        fig, axes = plt.subplots(n_rows, 1, figsize=(10, 3.3 * n_rows), facecolor="#FFFFFF")
        if n_rows == 1:
            axes = [axes]

        # Panel 1: Raw / Cleaned vs Filtered
        ax0 = axes[0]
        ax0.set_facecolor("#FFFFFF")
        ax0.plot(axis_values, raw, color="#94A3B8", lw=1.0, alpha=0.8, label="Raw")
        ax0.plot(axis_values, cleaned, color="#38BDF8", lw=1.2, alpha=0.85, label="Cleaned (Stage 2)")
        ax0.plot(axis_values, filtered, color="#00B8A9", lw=1.8, label=f"Filtered ({filter_name})")
        ax0.set_title(
            f"E-NOSE SIGNAL LAB V2.0 — {dataset_id.upper()} | {recording_id} | {channel}",
            fontsize=11,
            fontweight="bold",
            color="#101F3C",
        )
        ax0.set_xlabel(axis_label, color="#101F3C")
        ax0.set_ylabel("Sensor Response", color="#101F3C")
        ax0.grid(True, linestyle="--", alpha=0.3, color="#CBD5E1")
        ax0.legend(loc="best", frameon=True, facecolor="#FFFFFF", edgecolor="#E2E8F0", fontsize=8.5)

        # Panel 2: Residual
        ax1 = axes[1]
        ax1.set_facecolor("#FFFFFF")
        ax1.plot(axis_values, residual, color="#F97316", lw=1.1, label="Residual r[n] = Cleaned - Filtered")
        ax1.axhline(0.0, color="#64748B", lw=0.8, linestyle=":")
        ax1.set_xlabel(axis_label, color="#101F3C")
        ax1.set_ylabel("Residual", color="#101F3C")
        ax1.grid(True, linestyle="--", alpha=0.3, color="#CBD5E1")
        ax1.legend(loc="best", frameon=True, facecolor="#FFFFFF", edgecolor="#E2E8F0", fontsize=8.5)

        # Panel 3: Frequency Response / Spectrum (if provided)
        if has_freq:
            ax2 = axes[2]
            ax2.set_facecolor("#FFFFFF")
            ax2.plot(freq_axis, mag_db, color="#7C3AED", lw=1.5, label="|H(f)| / Spectrum (dB)")
            ax2.set_xlabel(f"Frequency ({freq_unit})", color="#101F3C")
            ax2.set_ylabel("Magnitude (dB)", color="#101F3C")
            ax2.grid(True, linestyle="--", alpha=0.3, color="#CBD5E1")
            ax2.legend(loc="best", frameon=True, facecolor="#FFFFFF", edgecolor="#E2E8F0", fontsize=8.5)

        fig.tight_layout()
        if "png" in req_formats:
            png_path = out_root / f"{prefix}_plot.png"
            fig.savefig(png_path, dpi=300, facecolor="#FFFFFF", bbox_inches="tight")
            _record_file("png_300dpi", png_path)
        if "svg" in req_formats:
            svg_path = out_root / f"{prefix}_plot.svg"
            fig.savefig(svg_path, format="svg", facecolor="#FFFFFF", bbox_inches="tight")
            _record_file("svg_vector", svg_path)
        plt.close(fig)

    # 2. Raw / Cleaned / Processed / Residual CSV
    if "signal_csv" in req_formats:
        csv_path = out_root / f"{prefix}_signals.csv"
        with open(csv_path, "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow([axis_label, "raw", "cleaned", "filtered", "residual"])
            for ax_v, r_v, c_v, fl_v, rs_v in zip(axis_values, raw, cleaned, filtered, residual):
                w.writerow([f"{ax_v:.6g}", f"{r_v:.6g}", f"{c_v:.6g}", f"{fl_v:.6g}", f"{rs_v:.6g}"])
        _record_file("signal_csv", csv_path)

    # 3. Features CSV
    if "features_csv" in req_formats and feature_rows:
        f_path = out_root / f"{prefix}_features.csv"
        keys = list(feature_rows[0].keys())
        with open(f_path, "w", newline="", encoding="utf-8") as f:
            dw = csv.DictWriter(f, fieldnames=keys)
            dw.writeheader()
            dw.writerows(feature_rows)
        _record_file("features_csv", f_path)

    # 4. Summary JSON
    if "json" in req_formats:
        j_path = out_root / f"{prefix}_summary.json"
        payload = {
            "app": "E-NOSE SIGNAL LAB V2.0",
            "timestamp": ts,
            "dataset_id": dataset_id,
            "recording_id": recording_id,
            "channel": channel,
            "axis_label": axis_label,
            "filter_name": filter_name,
            "cleaning_report": cleaning_report,
            "filter_metrics": metrics,
            "n_samples": int(len(axis_values)),
            "exported_files": [w["filename"] for w in written_files],
        }
        with open(j_path, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2)
        _record_file("summary_json", j_path)

    return {
        "output_dir": str(out_root.resolve()),
        "files": written_files,
        "verified": True,
    }

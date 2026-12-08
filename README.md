# E-NOSE SIGNAL LAB V2.0 — Multi-Dataset DSP Workstation

Desktop laboratory workstation for **Sistem Pengolahan Sinyal (SPS)**, Departemen Teknik Instrumentasi, Fakultas Vokasi, Institut Teknologi Sepuluh Nopember (ITS), Lecturer: **Ahmad Radhy, S.Si., M.Si.**

## Architecture (Non-Negotiable Separation)
- **100% Python Computational DSP Engine (`python/enose_lab/`)**: Raw ingestion & provenance audit, Stage 2 signal cleaning (`NaN`, `-5000`, MAD spikes, baseline/detrend), Stage 3 digital filtering (LTI & Non-LTI + `|H(f)|`/phase/group delay + adaptive recommendation), Stage 4 spectral analysis (DFT/FFT/Welch PSD/STFT + Parseval), feature extraction, PCA (`StandardScaler` + SVD), Calibration Silhouette & held-out Cross-Batch Drift Compensation, anti-leakage `GroupKFold` ML/regression + permutation baseline, mathematical validation, and verified 300 DPI PNG/SVG/CSV/JSON export.
- **100% Native Rust Desktop GUI (`rust_gui/`)**: `eframe`/`egui`/`egui_plot` Light Scientific Workstation (5-region layout, 14 numbered views, non-blocking startup, persistent `stdin`/`stdout` JSON worker with `dataset_generation` guard). Zero DSP logic in Rust.

## 8-Dataset Scientific Capability Matrix
1. `beef` — Beef Cuts Spoilage (`.xlsx`, 12 sheets, `Ts=60 s`, `fs=1/60 Hz`): DSP + TVC GroupKFold regression.
2. `pork` — Pork Adulteration (`.csv`, `S000..S100`, `Ts=2 s`, `fs=0.5 Hz`): Preserves codes verbatim + metadata conflict notice.
3. `nh3_h2` — NH3-H2 Mixture (`.csv`, 35 blocks x 1501 rows): `sample_index` axis, `cycles/sample`, Hz filters disabled, dual-output regression.
4. `explosives` — Mixed Explosives (`.h5`, `420x7x300`, `1 Hz`): **RESTRICTED ACADEMIC MODE = GENERIC WAVEFORM DSP ONLY** (classification/detection strictly blocked).
5. `polymer` — Polymer Vapor IDA Arrays (`.xlsx`, 8 arrays x 3800 x 7): Waveform DSP, SG onset detection, matched-filter xcorr, STFT (ML disabled: no labels).
6. `staircase` — Staircase Thermal Modulation (`.xlsx`, `99x15x30`): Heater voltage axis `2.6..5.4 V` (`dV=0.2 V`), `dR/dV` & `cycles/V` FFT (Hz filters & temporal STFT disabled).
7. `calibration` — Calibration Chemicals (`.txt`, 419 records, Batch 1 & 2, `1 Hz`): `-5000` audit, PCA, Silhouette ranking, held-out Cross-Batch Drift Compensation.
8. `fruit` — Fruits & Vegetables (`.csv`, MOS + AS7263 NIR): Async irregular streams (global FFT/STFT blocked; feature fusion strictly by `sample_id + label`).

## Quick Start
```powershell
# Run all Python & Rust tests + clippy lint
.\run_tests.ps1

# Launch native release GUI workstation
.\run_gui.ps1
```

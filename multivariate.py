"""Stage 4c — Multivariate Analysis: PCA (StandardScaler + SVD), Silhouette Ranking & Drift Compensation.

Implements:
- PCA via StandardScaler + SVD (explained variance ratio, scree plot, PC1/PC2/PC3 scores, top loadings).
- Calibration-specific Silhouette Coefficient ranking across Batch 1 (Dec 2021) vs Batch 2 (Apr 2022).
- Cross-Batch Drift Compensation (ratio, additive, affine) calibrated STRICTLY on calibration reference
  chemical subset and evaluated on held-out chemicals/records (anti-leakage!).
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple
import numpy as np
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.metrics import accuracy_score, silhouette_score
from sklearn.preprocessing import StandardScaler

from .capabilities import require_capability
from .features import build_dataset_feature_matrix
from .loaders import build_fruit_fused_table
from .models import RecordingV2


def run_pca_analysis(
    recordings: List[RecordingV2],
    n_components: int = 5,
) -> Dict[str, Any]:
    """Compute PCA (StandardScaler + SVD) on dataset recordings (or channels if few recordings)."""
    if not recordings:
        raise ValueError("No recordings available for PCA.")

    ds_id = recordings[0].dataset_id
    batches = [r.batch_id for r in recordings]

    if ds_id == "fruit":
        X, labels, groups, feature_names = build_fruit_fused_table(recordings)
        rec_ids = groups
        batches = ["fused"] * len(labels)
    elif len(recordings) < 5:
        # When a dataset has very few recordings (e.g. polymer 8 arrays or small subset),
        # build windowed segment samples across recordings so PCA is informative.
        X_list: List[np.ndarray] = []
        labels = []
        rec_ids = []
        batches = []
        ch_names = recordings[0].gas_channels
        feature_names = list(ch_names)
        for rec in recordings:
            n = rec.n_samples
            step = max(1, n // 40)
            sub = np.nan_to_num(rec.gas_matrix[::step, : len(ch_names)], nan=0.0)
            X_list.append(sub)
            labels.extend([rec.display_name] * len(sub))
            rec_ids.extend([f"{rec.recording_id}_{i}" for i in range(len(sub))])
            batches.extend([rec.batch_id or "default"] * len(sub))
        X = np.vstack(X_list)
    else:
        X, feature_names, labels, _, rec_ids = build_dataset_feature_matrix(recordings)

    n_samples, n_features = X.shape
    if n_samples < 2 or n_features < 2:
        raise ValueError(f"Insufficient matrix size for PCA: {X.shape}.")

    # Guard quasi-constant columns before StandardScaler
    stds = np.std(X, axis=0)
    active_mask = stds > 1e-12
    if int(np.sum(active_mask)) < 2:
        active_mask = np.ones(n_features, dtype=bool)
    X_active = X[:, active_mask]
    active_names = [feature_names[i] for i in range(n_features) if active_mask[i]]

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_active)

    # Explicit SVD for numerical clarity and exact explained variance
    u, s, vt = np.linalg.svd(X_scaled, full_matrices=False)
    k = min(int(n_components), len(s))
    scores = u[:, :k] * s[:k]
    var_total = float(np.sum(s ** 2))
    evr = ((s[:k] ** 2) / var_total).tolist() if var_total > 1e-12 else [0.0] * k
    cum_evr = np.cumsum(evr).tolist()

    # Top loadings for PC1 and PC2
    loadings_pc1 = vt[0] if len(vt) >= 1 else np.zeros(len(active_names))
    loadings_pc2 = vt[1] if len(vt) >= 2 else np.zeros(len(active_names))
    top_idx = np.argsort(np.abs(loadings_pc1))[::-1][: min(12, len(active_names))]
    top_loadings = [
        {
            "feature": active_names[int(i)],
            "pc1_loading": round(float(loadings_pc1[int(i)]), 4),
            "pc2_loading": round(float(loadings_pc2[int(i)]), 4),
        }
        for i in top_idx
    ]

    points = [
        {
            "id": rec_ids[i],
            "label": labels[i],
            "batch": batches[i] if i < len(batches) else "",
            "pc1": float(scores[i, 0]),
            "pc2": float(scores[i, 1]) if k >= 2 else 0.0,
            "pc3": float(scores[i, 2]) if k >= 3 else 0.0,
        }
        for i in range(n_samples)
    ]

    return {
        "dataset_id": ds_id,
        "n_samples": int(n_samples),
        "n_features": int(len(active_names)),
        "explained_variance_ratio": [round(float(v), 5) for v in evr],
        "cumulative_variance_ratio": [round(float(v), 5) for v in cum_evr],
        "points": points,
        "top_loadings": top_loadings,
    }


def run_calibration_drift_analysis(
    recordings: List[RecordingV2],
    method: str = "ratio",
    reference_chemicals: Optional[List[str]] = None,
) -> Dict[str, Any]:
    """Calibration-specific Silhouette Coefficient ranking & Cross-Batch Drift Compensation.

    Strict anti-leakage protocol:
    - Drift mapping (ratio / additive / affine) is fitted ONLY on the selected calibration
      reference chemical(s) present in both Batch 1 and Batch 2.
    - Evaluated strictly on HELD-OUT non-reference chemicals (train LDA on Batch 1, test on Batch 2
      before and after compensation).
    """
    if not recordings:
        raise ValueError("No calibration recordings provided.")
    require_capability(recordings[0].dataset_id, "drift_comp")

    # Filter out records with severe long saturation (>5% -5000 error codes)
    valid_recs: List[RecordingV2] = []
    n_excluded_sat = 0
    for rec in recordings:
        sat_frac = float(np.mean(rec.gas_matrix <= -1000.0))
        if sat_frac > 0.05:
            n_excluded_sat += 1
            continue
        valid_recs.append(rec)

    X, feature_names, labels, _, rec_ids = build_dataset_feature_matrix(valid_recs)
    batches = [r.batch_id for r in valid_recs]
    b1_mask = np.array(["Batch 1" in b for b in batches], dtype=bool)
    b2_mask = np.array(["Batch 2" in b for b in batches], dtype=bool)

    if int(np.sum(b1_mask)) < 5 or int(np.sum(b2_mask)) < 5:
        raise ValueError("Both Batch 1 and Batch 2 recordings are required for drift compensation.")

    scaler_all = StandardScaler()
    X_std_all = scaler_all.fit_transform(X)

    # 1. Silhouette Coefficient ranking per chemical between Batch 1 and Batch 2
    unique_chems = sorted(set(labels))
    silhouette_ranking: List[Dict[str, Any]] = []
    for chem in unique_chems:
        c_mask = np.array([lbl == chem for lbl in labels], dtype=bool)
        c_b1 = int(np.sum(c_mask & b1_mask))
        c_b2 = int(np.sum(c_mask & b2_mask))
        if c_b1 >= 2 and c_b2 >= 2:
            sub_X = X_std_all[c_mask]
            sub_b = np.where(b1_mask[c_mask], 0, 1)
            sil = float(silhouette_score(sub_X, sub_b))
            silhouette_ranking.append(
                {
                    "chemical": chem,
                    "silhouette": round(sil, 4),
                    "n_batch1": c_b1,
                    "n_batch2": c_b2,
                    "stability": "High (Calibration Candidate)" if sil < 0.15 else ("Moderate" if sil < 0.30 else "Low (High Drift)"),
                }
            )
    silhouette_ranking.sort(key=lambda r: r["silhouette"])  # Lowest silhouette = most stable

    # Choose calibration reference chemicals (default: top 2 most stable, e.g. tetrahydrofuran & ethanol)
    if reference_chemicals:
        ref_set = {c.lower() for c in reference_chemicals}
    else:
        ref_set = {r["chemical"] for r in silhouette_ranking[:2]} if len(silhouette_ranking) >= 2 else {unique_chems[0]}

    ref_mask = np.array([lbl.lower() in ref_set for lbl in labels], dtype=bool)
    heldout_mask = ~ref_mask

    # Fit drift compensation ONLY on ref_mask (Batch 1 vs Batch 2)
    X_ref_b1 = X[ref_mask & b1_mask]
    X_ref_b2 = X[ref_mask & b2_mask]
    if len(X_ref_b1) == 0 or len(X_ref_b2) == 0:
        raise ValueError("Selected reference chemical(s) must exist in both Batch 1 and Batch 2.")

    mu1 = np.mean(X_ref_b1, axis=0)
    mu2 = np.mean(X_ref_b2, axis=0)
    sd1 = np.std(X_ref_b1, axis=0)
    sd2 = np.std(X_ref_b2, axis=0)

    m_l = (method or "ratio").lower().strip()
    X_comp = X.copy()
    if m_l == "ratio":
        scale = np.where(np.abs(mu2) > 1e-9, mu1 / mu2, 1.0)
        scale = np.clip(scale, 0.1, 10.0)
        X_comp[b2_mask] = X[b2_mask] * scale
    elif m_l == "additive":
        shift = mu1 - mu2
        X_comp[b2_mask] = X[b2_mask] + shift
    elif m_l == "affine":
        gain = np.where(sd2 > 1e-9, sd1 / sd2, 1.0)
        gain = np.clip(gain, 0.1, 10.0)
        X_comp[b2_mask] = (X[b2_mask] - mu2) * gain + mu1
    else:
        raise ValueError(f"Unknown drift compensation method '{method}'. Expected ratio/additive/affine.")

    # Evaluate strictly on HELD-OUT chemicals: train LDA on Batch 1 held-out, test on Batch 2 held-out
    eval_b1 = heldout_mask & b1_mask
    eval_b2 = heldout_mask & b2_mask
    y_arr = np.array(labels)

    acc_before = 0.0
    acc_after = 0.0
    if int(np.sum(eval_b1)) >= 4 and int(np.sum(eval_b2)) >= 4 and len(set(y_arr[eval_b1])) >= 2:
        sc_bef = StandardScaler()
        Xb1_bef = sc_bef.fit_transform(X[eval_b1])
        Xb2_bef = sc_bef.transform(X[eval_b2])
        clf_bef = LinearDiscriminantAnalysis()
        clf_bef.fit(Xb1_bef, y_arr[eval_b1])
        acc_before = float(accuracy_score(y_arr[eval_b2], clf_bef.predict(Xb2_bef)))

        sc_aft = StandardScaler()
        Xb1_aft = sc_aft.fit_transform(X_comp[eval_b1])
        Xb2_aft = sc_aft.transform(X_comp[eval_b2])
        clf_aft = LinearDiscriminantAnalysis()
        clf_aft.fit(Xb1_aft, y_arr[eval_b1])
        acc_after = float(accuracy_score(y_arr[eval_b2], clf_aft.predict(Xb2_aft)))

    # Compute before/after PCA coordinates (fit on Batch 1, project Batch 1 & Batch 2)
    sc_pca = StandardScaler()
    Xb1_s = sc_pca.fit_transform(X[b1_mask])
    _, _, vt = np.linalg.svd(Xb1_s, full_matrices=False)
    proj = vt[:2].T  # (D, 2)

    pts_before_all = sc_pca.transform(X) @ proj
    pts_after_all = sc_pca.transform(X_comp) @ proj

    scatter_before = [
        {"label": labels[i], "batch": batches[i], "pc1": float(pts_before_all[i, 0]), "pc2": float(pts_before_all[i, 1])}
        for i in range(len(labels))
    ]
    scatter_after = [
        {"label": labels[i], "batch": batches[i], "pc1": float(pts_after_all[i, 0]), "pc2": float(pts_after_all[i, 1])}
        for i in range(len(labels))
    ]

    return {
        "method": m_l,
        "reference_chemicals": sorted(ref_set),
        "n_excluded_saturation": n_excluded_sat,
        "n_batch1": int(np.sum(b1_mask)),
        "n_batch2": int(np.sum(b2_mask)),
        "n_heldout_eval": int(np.sum(eval_b2)),
        "heldout_accuracy_before": round(acc_before * 100.0, 2),
        "heldout_accuracy_after": round(acc_after * 100.0, 2),
        "accuracy_gain_pct": round((acc_after - acc_before) * 100.0, 2),
        "silhouette_ranking": silhouette_ranking,
        "scatter_before": scatter_before,
        "scatter_after": scatter_after,
    }

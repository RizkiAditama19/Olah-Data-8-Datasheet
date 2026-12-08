"""Stage 4d — Anti-Leakage Machine Learning (GroupKFold LDA, k-NN, Ridge) & Permutation Baseline.

Strict scientific rules:
1. NEVER use random K-Fold: ALWAYS use GroupKFold by experiment/cut/replicate/sample_id.
2. StandardScaler is fitted STRICTLY inside each CV fold (Pipeline) to avoid scaling leakage.
3. Mixed Explosives classification/regression is HARD-BLOCKED via CapabilityViolationError.
4. Polymer Vapor IDA classification/regression is HARD-BLOCKED (no labels in .xlsx).
5. Always computes a permutation sanity baseline to confirm genuine predictive signal.
"""

from __future__ import annotations

from typing import Any, Dict, List, Tuple
import numpy as np
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.linear_model import Ridge
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, mean_squared_error, r2_score
from sklearn.model_selection import GroupKFold
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from .capabilities import require_capability
from .features import build_dataset_feature_matrix
from .loaders import build_fruit_fused_table
from .models import RecordingV2


def _build_beef_windowed_dataset(
    recordings: List[RecordingV2],
    window_step: int = 15,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Subsample Beef cuts into per-cut temporal observations grouped strictly by cut sheet."""
    X_list: List[np.ndarray] = []
    y_cls_list: List[np.ndarray] = []
    y_tvc_list: List[np.ndarray] = []
    g_list: List[str] = []

    for rec in recordings:
        sub_x = np.nan_to_num(rec.gas_matrix[::window_step], nan=0.0)
        q_ser = rec.targets.get("quality_series")
        t_ser = rec.targets.get("tvc_series")
        if q_ser is None or t_ser is None:
            continue
        sub_q = q_ser[::window_step]
        sub_t = t_ser[::window_step]
        m = min(len(sub_x), len(sub_q), len(sub_t))
        valid = np.isfinite(sub_t[:m]) & (sub_q[:m] > 0)
        X_list.append(sub_x[:m][valid])
        y_cls_list.append(sub_q[:m][valid])
        y_tvc_list.append(sub_t[:m][valid])
        g_list.extend([rec.group_id] * int(np.sum(valid)))

    if not X_list:
        return np.zeros((0, 0)), np.array([]), np.array([]), np.array([])
    return np.vstack(X_list), np.concatenate(y_cls_list), np.concatenate(y_tvc_list), np.array(g_list)


def run_classification(
    recordings: List[RecordingV2],
    model_name: str = "lda",
    n_splits: int = 5,
    knn_k: int = 5,
    seed: int = 42,
) -> Dict[str, Any]:
    """Run GroupKFold classification (LDA or k-NN) with permutation sanity baseline."""
    if not recordings:
        raise ValueError("No recordings available for classification.")
    ds_id = recordings[0].dataset_id
    require_capability(ds_id, "classification")

    if ds_id == "beef":
        X, y_num, _, groups = _build_beef_windowed_dataset(recordings)
        y = np.array([f"Class_{int(v)}" for v in y_num])
    elif ds_id == "fruit":
        X, y_list, g_list, _ = build_fruit_fused_table(recordings)
        y = np.array(y_list)
        groups = np.array(g_list)
    else:
        # Exclude severely saturated calibration records (>5% -5000)
        recs_use = (
            [r for r in recordings if float(np.mean(r.gas_matrix <= -1000.0)) <= 0.05]
            if ds_id == "calibration"
            else recordings
        )
        X, _, y_list, g_list, _ = build_dataset_feature_matrix(recs_use)
        y = np.array(y_list)
        groups = np.array(g_list)

    unique_groups = np.unique(groups)
    unique_classes = sorted(set(y.tolist()))
    if len(unique_groups) < 2 or len(unique_classes) < 2:
        raise ValueError(
            f"Need at least 2 groups and 2 classes for GroupKFold; got {len(unique_groups)} groups, {len(unique_classes)} classes."
        )

    k_folds = max(2, min(int(n_splits), len(unique_groups)))
    gkf = GroupKFold(n_splits=k_folds)

    m_l = model_name.lower().strip()

    def _make_pipe() -> Pipeline:
        if m_l == "lda":
            return Pipeline([("scaler", StandardScaler()), ("clf", LinearDiscriminantAnalysis())])
        if m_l in ("knn", "k-nn"):
            return Pipeline([("scaler", StandardScaler()), ("clf", KNeighborsClassifier(n_neighbors=max(1, int(knn_k))))])
        raise ValueError(f"Unsupported classifier '{model_name}'. Expected 'lda' or 'knn'.")

    y_true_all: List[str] = []
    y_pred_all: List[str] = []
    fold_accs: List[float] = []

    for tr_idx, te_idx in gkf.split(X, y, groups):
        if len(set(y[tr_idx].tolist())) < 2:
            continue
        pipe = _make_pipe()
        pipe.fit(X[tr_idx], y[tr_idx])
        preds = pipe.predict(X[te_idx])
        fold_accs.append(float(accuracy_score(y[te_idx], preds)))
        y_true_all.extend(y[te_idx].tolist())
        y_pred_all.extend(preds.tolist())

    if not y_true_all:
        raise ValueError("GroupKFold could not form valid multi-class training folds.")

    overall_acc = float(accuracy_score(y_true_all, y_pred_all))
    macro_f1 = float(f1_score(y_true_all, y_pred_all, average="macro", zero_division=0))
    cm = confusion_matrix(y_true_all, y_pred_all, labels=unique_classes)

    # Permutation sanity baseline (shuffled labels across same GroupKFold splits)
    rng = np.random.default_rng(seed)
    y_perm = rng.permutation(y)
    perm_accs: List[float] = []
    for tr_idx, te_idx in gkf.split(X, y_perm, groups):
        if len(set(y_perm[tr_idx].tolist())) < 2:
            continue
        pipe = _make_pipe()
        pipe.fit(X[tr_idx], y_perm[tr_idx])
        perm_accs.append(float(accuracy_score(y_perm[te_idx], pipe.predict(X[te_idx]))))
    perm_mean_acc = float(np.mean(perm_accs)) if perm_accs else (1.0 / len(unique_classes))

    return {
        "dataset_id": ds_id,
        "task": "classification",
        "model": m_l,
        "cv_scheme": f"GroupKFold (k={k_folds}, {len(unique_groups)} unique groups)",
        "n_samples": int(len(y)),
        "n_features": int(X.shape[1]),
        "classes": unique_classes,
        "accuracy_pct": round(overall_acc * 100.0, 2),
        "fold_accuracy_mean_pct": round(float(np.mean(fold_accs)) * 100.0, 2),
        "fold_accuracy_std_pct": round(float(np.std(fold_accs)) * 100.0, 2),
        "macro_f1": round(macro_f1, 4),
        "permutation_baseline_acc_pct": round(perm_mean_acc * 100.0, 2),
        "confusion_matrix": cm.tolist(),
        "anti_leakage_verified": True,
    }


def run_regression(
    recordings: List[RecordingV2],
    alpha: float = 1.0,
    n_splits: int = 5,
    seed: int = 42,
) -> Dict[str, Any]:
    """Run GroupKFold Ridge regression (Beef TVC or NH3-H2 Gas A & Gas B) with permutation baseline."""
    if not recordings:
        raise ValueError("No recordings available for regression.")
    ds_id = recordings[0].dataset_id
    require_capability(ds_id, "regression")

    if ds_id == "beef":
        X, _, y_tvc, groups = _build_beef_windowed_dataset(recordings)
        targets = {"TVC": y_tvc}
    elif ds_id == "nh3_h2":
        # Log-peak + AUC features per Modul Section 5.3 (Figure 5.2)
        X_rows: List[List[float]] = []
        gas_a_list: List[float] = []
        gas_b_list: List[float] = []
        g_list: List[str] = []
        for rec in recordings:
            row: List[float] = []
            for ci in range(rec.n_gas_channels):
                col = np.nan_to_num(rec.gas_matrix[:, ci], nan=0.0)
                peak = max(float(np.max(col)), 1e-6)
                auc = float(np.trapezoid(col))
                row.extend([float(np.log1p(peak)), auc])
            X_rows.append(row)
            gas_a_list.append(float(rec.targets["gas_a"]))
            gas_b_list.append(float(rec.targets["gas_b"]))
            g_list.append(rec.group_id)
        X = np.asarray(X_rows, dtype=np.float64)
        groups = np.array(g_list)
        targets = {"Gas A (NH3)": np.asarray(gas_a_list), "Gas B (H2)": np.asarray(gas_b_list)}
    else:
        raise ValueError(f"Regression targets not defined for dataset '{ds_id}'.")

    unique_groups = np.unique(groups)
    k_folds = max(2, min(int(n_splits), len(unique_groups)))
    gkf = GroupKFold(n_splits=k_folds)
    rng = np.random.default_rng(seed)

    results_by_target: List[Dict[str, Any]] = []
    for t_name, y in targets.items():
        y_true_all: List[float] = []
        y_pred_all: List[float] = []
        for tr_idx, te_idx in gkf.split(X, y, groups):
            pipe = Pipeline([("scaler", StandardScaler()), ("reg", Ridge(alpha=float(alpha)))])
            pipe.fit(X[tr_idx], y[tr_idx])
            preds = pipe.predict(X[te_idx])
            y_true_all.extend(y[te_idx].tolist())
            y_pred_all.extend(preds.tolist())

        r2 = float(r2_score(y_true_all, y_pred_all))
        rmse = float(np.sqrt(mean_squared_error(y_true_all, y_pred_all)))

        # Permutation sanity baseline
        y_perm = rng.permutation(y)
        p_true: List[float] = []
        p_pred: List[float] = []
        for tr_idx, te_idx in gkf.split(X, y_perm, groups):
            pipe = Pipeline([("scaler", StandardScaler()), ("reg", Ridge(alpha=float(alpha)))])
            pipe.fit(X[tr_idx], y_perm[tr_idx])
            p_true.extend(y_perm[te_idx].tolist())
            p_pred.extend(pipe.predict(X[te_idx]).tolist())
        perm_r2 = float(r2_score(p_true, p_pred))

        # Downsample scatter points if huge (e.g. Beef)
        step = max(1, len(y_true_all) // 300)
        scatter = [
            {"true": float(y_true_all[i]), "pred": float(y_pred_all[i])}
            for i in range(0, len(y_true_all), step)
        ]

        results_by_target.append(
            {
                "target": t_name,
                "r2": round(r2, 4),
                "rmse": round(rmse, 4),
                "permutation_r2": round(perm_r2, 4),
                "scatter": scatter,
            }
        )

    return {
        "dataset_id": ds_id,
        "task": "regression",
        "model": f"Ridge (alpha={alpha:g})",
        "cv_scheme": f"GroupKFold (k={k_folds}, {len(unique_groups)} unique groups)",
        "n_samples": int(len(X)),
        "n_features": int(X.shape[1]),
        "targets": results_by_target,
        "anti_leakage_verified": True,
    }

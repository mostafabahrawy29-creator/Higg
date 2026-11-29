"""Model evaluation, out-of-fold validation diagnostics, and Kaggle submission helpers."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from src.metrics import AMS_REFERENCE_EVENTS, ams_at_threshold, optimize_ams_threshold


def evaluate_predictions(
    name: str,
    y_true: np.ndarray,
    probs: np.ndarray,
    weights: np.ndarray,
    n_reference: int = AMS_REFERENCE_EVENTS,
) -> dict[str, float | str]:
    """Compute ROC-AUC alongside default-0.50 and optimal-threshold AMS metrics."""
    opt = optimize_ams_threshold(y_true, probs, weights, n_reference=n_reference)
    return {
        "Experiment": name,
        "ROC_AUC": round(float(roc_auc_score(y_true, probs)), 4),
        "AMS_at_0.50": round(opt["default_ams"], 4),
        "Best_AMS": round(opt["best_ams"], 4),
        "AMS_Gain": round(opt["ams_gain"], 4),
        "Best_Threshold": round(opt["best_threshold"], 4),
        "Signal_Fraction": round(opt["signal_fraction"], 4),
    }


def evaluate_oof_folds(
    y_true: np.ndarray,
    oof_probs: np.ndarray,
    weights: np.ndarray,
    fold_ids: np.ndarray,
    oof_threshold: float | None = None,
    n_reference: int = AMS_REFERENCE_EVENTS,
) -> tuple[pd.DataFrame, dict[str, float]]:
    """Summarize per-fold AMS under default (0.50), fold-optimal, and OOF thresholds."""
    y_arr = np.asarray(y_true, dtype=np.int64)
    p_arr = np.asarray(oof_probs, dtype=np.float64)
    w_arr = np.asarray(weights, dtype=np.float64)
    folds_arr = np.asarray(fold_ids)

    global_opt = optimize_ams_threshold(y_arr, p_arr, w_arr, n_reference=n_reference)
    applied_threshold = global_opt["best_threshold"] if oof_threshold is None else oof_threshold

    rows = []
    for fold in np.unique(folds_arr):
        mask = folds_arr == fold
        fold_opt = optimize_ams_threshold(
            y_arr[mask], p_arr[mask], w_arr[mask], n_reference=n_reference
        )
        oof_thr_ams = ams_at_threshold(
            y_arr[mask],
            p_arr[mask],
            w_arr[mask],
            threshold=applied_threshold,
            n_reference=n_reference,
        )
        rows.append(
            {
                "Fold": int(fold) + 1,
                "ROC_AUC": round(float(roc_auc_score(y_arr[mask], p_arr[mask])), 4),
                "AMS_Default_0.50": round(fold_opt["default_ams"], 4),
                "AMS_OOF_Threshold": round(oof_thr_ams, 4),
                "AMS_Fold_Max": round(fold_opt["best_ams"], 4),
                "Fold_Best_Threshold": round(fold_opt["best_threshold"], 4),
                "Signal_Fraction": round(fold_opt["signal_fraction"], 4),
            }
        )

    fold_df = pd.DataFrame(rows)
    summary = {
        "oof_roc_auc": float(roc_auc_score(y_arr, p_arr)),
        "oof_default_ams": global_opt["default_ams"],
        "oof_best_ams": global_opt["best_ams"],
        "oof_best_threshold": global_opt["best_threshold"],
        "oof_signal_fraction": global_opt["signal_fraction"],
        "mean_fold_default_ams": float(fold_df["AMS_Default_0.50"].mean()),
        "mean_fold_oof_thresh_ams": float(fold_df["AMS_OOF_Threshold"].mean()),
        "std_fold_oof_thresh_ams": float(fold_df["AMS_OOF_Threshold"].std(ddof=1)),
    }
    return fold_df, summary


def build_submission(
    event_ids: np.ndarray | pd.Series,
    probs: np.ndarray,
    signal_fraction: float,
) -> pd.DataFrame:
    """Create a Kaggle-compliant submission dataframe with unique RankOrder 1..N."""
    probs_arr = np.asarray(probs, dtype=np.float64)
    n_events = len(probs_arr)
    rank_order = np.argsort(np.argsort(probs_arr, kind="mergesort"), kind="mergesort") + 1
    n_signal = int(round(float(signal_fraction) * n_events))
    class_labels = np.where(rank_order > n_events - n_signal, "s", "b")

    return pd.DataFrame(
        {
            "EventId": np.asarray(event_ids),
            "RankOrder": rank_order,
            "Class": class_labels,
        }
    )


def validate_submission(
    submission_df: pd.DataFrame,
    expected_rows: int | None = None,
) -> dict[str, float | int | bool]:
    """Validate submission schema, null counts, unique RankOrder, and class labels."""
    expected_cols = ["EventId", "RankOrder", "Class"]
    if list(submission_df.columns) != expected_cols:
        raise ValueError(f"Expected columns {expected_cols}, got {list(submission_df.columns)}")
    if submission_df.isnull().any().any():
        raise ValueError("Submission contains missing values.")

    n_rows = len(submission_df)
    if expected_rows is not None and n_rows != expected_rows:
        raise ValueError(f"Expected {expected_rows} rows, got {n_rows}.")

    ranks = submission_df["RankOrder"].to_numpy()
    if len(np.unique(ranks)) != n_rows or ranks.min() != 1 or ranks.max() != n_rows:
        raise ValueError("RankOrder must be a permutation of integers 1..N.")

    classes = set(submission_df["Class"].unique())
    if not classes.issubset({"s", "b"}):
        raise ValueError(f"Invalid Class labels found: {classes}")

    return {
        "rows": n_rows,
        "nulls": 0,
        "unique_ranks": int(submission_df["RankOrder"].nunique()),
        "signal_fraction": float((submission_df["Class"] == "s").mean()),
        "valid": True,
    }

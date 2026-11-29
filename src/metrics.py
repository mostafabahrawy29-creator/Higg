"""Exact Approximate Median Significance (AMS) metric and threshold optimization."""

from __future__ import annotations

import numpy as np

AMS_REFERENCE_EVENTS = 250_000
DEFAULT_B_REG = 10.0


def calculate_ams(
    s: float | np.ndarray,
    b: float | np.ndarray,
    b_reg: float = DEFAULT_B_REG,
) -> float | np.ndarray:
    """Compute the Higgs Boson Challenge Approximate Median Significance (AMS).

    AMS = sqrt(2 * ((s + b + b_reg) * ln(1 + s / (b + b_reg)) - s))

    Parameters
    ----------
    s : float or np.ndarray
        Weighted sum of true signal events predicted as signal.
    b : float or np.ndarray
        Weighted sum of true background events predicted as signal.
    b_reg : float, default=10.0
        Regularization term added to the background yield.

    Returns
    -------
    float or np.ndarray
        AMS score(s), clipped at 0 for numerical stability.
    """
    s_arr = np.asarray(s, dtype=np.float64)
    b_arr = np.asarray(b, dtype=np.float64)
    radicand = 2.0 * ((s_arr + b_arr + b_reg) * np.log1p(s_arr / (b_arr + b_reg)) - s_arr)
    ams = np.sqrt(np.clip(radicand, 0.0, None))
    if np.ndim(s) == 0 and np.ndim(b) == 0:
        return float(ams)
    return ams


def ams_at_threshold(
    y_true: np.ndarray,
    probs: np.ndarray,
    weights: np.ndarray,
    threshold: float = 0.5,
    n_reference: int = AMS_REFERENCE_EVENTS,
    b_reg: float = DEFAULT_B_REG,
) -> float:
    """Evaluate exact luminosity-scaled AMS at a fixed probability threshold."""
    y_arr = np.asarray(y_true, dtype=np.int64)
    p_arr = np.asarray(probs, dtype=np.float64)
    w_arr = np.asarray(weights, dtype=np.float64)

    scale = n_reference / len(y_arr)
    selected = p_arr >= threshold
    s = float(np.sum(w_arr[selected & (y_arr == 1)]) * scale)
    b = float(np.sum(w_arr[selected & (y_arr == 0)]) * scale)
    return float(calculate_ams(s, b, b_reg=b_reg))


def optimize_ams_threshold(
    y_true: np.ndarray,
    probs: np.ndarray,
    weights: np.ndarray,
    n_reference: int = AMS_REFERENCE_EVENTS,
    b_reg: float = DEFAULT_B_REG,
) -> dict[str, float]:
    """Sweep all candidate cutoffs to find the probability threshold maximizing AMS.

    Also reports the AMS at the default 0.50 cutoff so threshold optimization
    gains are directly measurable.
    """
    y_arr = np.asarray(y_true, dtype=np.int64)
    p_arr = np.asarray(probs, dtype=np.float64)
    w_arr = np.asarray(weights, dtype=np.float64)

    scale = n_reference / len(y_arr)
    order = np.argsort(-p_arr, kind="mergesort")
    sorted_probs = p_arr[order]
    sorted_w = w_arr[order] * scale
    sorted_y = y_arr[order]

    cum_s = np.cumsum(sorted_w * (sorted_y == 1))
    cum_b = np.cumsum(sorted_w * (sorted_y == 0))
    ams_all = calculate_ams(cum_s, cum_b, b_reg=b_reg)

    # Evaluate only at distinct probability boundaries to avoid split-tie artifacts
    distinct_mask = np.r_[np.diff(sorted_probs) != 0, True]
    valid_indices = np.flatnonzero(distinct_mask)
    best_idx = int(valid_indices[int(np.argmax(ams_all[valid_indices]))])

    best_ams_val = float(ams_all[best_idx])
    best_thresh = float(sorted_probs[best_idx])
    best_frac = float((best_idx + 1) / len(y_arr))
    default_ams_val = ams_at_threshold(
        y_arr, p_arr, w_arr, threshold=0.5, n_reference=n_reference, b_reg=b_reg
    )

    return {
        "best_ams": best_ams_val,
        "best_threshold": best_thresh,
        "signal_fraction": best_frac,
        "default_ams": default_ams_val,
        "ams_gain": best_ams_val - default_ams_val,
    }


def compute_ams_curve(
    y_true: np.ndarray,
    probs: np.ndarray,
    weights: np.ndarray,
    thresholds: np.ndarray | None = None,
    n_reference: int = AMS_REFERENCE_EVENTS,
    b_reg: float = DEFAULT_B_REG,
) -> dict[str, np.ndarray]:
    """Compute AMS and selected signal fraction across a grid of probability cutoffs."""
    y_arr = np.asarray(y_true, dtype=np.int64)
    p_arr = np.asarray(probs, dtype=np.float64)
    w_arr = np.asarray(weights, dtype=np.float64)

    if thresholds is None:
        thresholds = np.linspace(0.01, 0.99, 197)
    else:
        thresholds = np.asarray(thresholds, dtype=np.float64)

    scale = n_reference / len(y_arr)
    ams_scores = np.empty(len(thresholds), dtype=np.float64)
    signal_fractions = np.empty(len(thresholds), dtype=np.float64)

    for idx, thr in enumerate(thresholds):
        selected = p_arr >= thr
        signal_fractions[idx] = float(np.mean(selected))
        s = float(np.sum(w_arr[selected & (y_arr == 1)]) * scale)
        b = float(np.sum(w_arr[selected & (y_arr == 0)]) * scale)
        ams_scores[idx] = float(calculate_ams(s, b, b_reg=b_reg))

    return {
        "thresholds": thresholds,
        "ams_scores": ams_scores,
        "signal_fractions": signal_fractions,
    }


def balance_sample_weights(y_true: np.ndarray, weights: np.ndarray) -> np.ndarray:
    """Balance total event weight equally between signal and background classes.

    Preserves within-class relative physics weights while rescaling the mean
    sample weight to 1.0 for numerical stability in gradient boosting.
    """
    y_arr = np.asarray(y_true, dtype=np.int64)
    w_arr = np.asarray(weights, dtype=np.float64).copy()

    sig_mask = y_arr == 1
    bkg_mask = y_arr == 0
    if sig_mask.any():
        w_arr[sig_mask] *= 0.5 / w_arr[sig_mask].sum()
    if bkg_mask.any():
        w_arr[bkg_mask] *= 0.5 / w_arr[bkg_mask].sum()
    return w_arr * len(w_arr)

"""Sentinel handling and physics-informed feature engineering for ATLAS Higgs events."""

from __future__ import annotations

import numpy as np
import pandas as pd

SENTINEL_VALUE = -999.0
HIGGS_MASS_GEV = 125.0
_EPS = 1e-5


def delta_phi(phi1: pd.Series | np.ndarray, phi2: pd.Series | np.ndarray) -> np.ndarray:
    """Compute wrapped azimuthal angle difference |Delta phi| in [0, pi].

    Preserves NaN values when either input angle is missing.
    """
    diff = (np.asarray(phi1, dtype=np.float64) - np.asarray(phi2, dtype=np.float64) + np.pi) % (
        2.0 * np.pi
    ) - np.pi
    return np.abs(diff)


def _add_mass_features(df: pd.DataFrame) -> None:
    """Add invariant and transverse mass interaction features in-place."""
    cols = set(df.columns)
    if {"DER_mass_MMC", "DER_mass_vis"}.issubset(cols):
        df["DER_mass_ratio_MMC_vis"] = df["DER_mass_MMC"] / (df["DER_mass_vis"] + _EPS)
        df["DER_mass_MMC_diff_vis"] = df["DER_mass_MMC"] - df["DER_mass_vis"]
    if "DER_mass_MMC" in cols:
        df["DER_mass_MMC_higgs_delta"] = np.abs(df["DER_mass_MMC"] - HIGGS_MASS_GEV)
    if {"DER_mass_transverse_met_lep", "DER_mass_vis"}.issubset(cols):
        df["DER_transverse_to_vis_mass"] = df["DER_mass_transverse_met_lep"] / (
            df["DER_mass_vis"] + _EPS
        )
    if {"DER_mass_vis", "PRI_lep_pt", "PRI_tau_pt"}.issubset(cols):
        df["DER_vis_to_sum_pt_mass"] = df["DER_mass_vis"] / (
            df["PRI_lep_pt"] + df["PRI_tau_pt"] + _EPS
        )


def _add_momentum_features(df: pd.DataFrame) -> None:
    """Add transverse momentum ratio and balance features in-place."""
    cols = set(df.columns)
    if {"DER_pt_h", "DER_pt_tot"}.issubset(cols):
        df["DER_pt_ratio_h_tot"] = df["DER_pt_h"] / (df["DER_pt_tot"] + _EPS)
    if {"PRI_lep_pt", "PRI_tau_pt"}.issubset(cols):
        pt_sum = df["PRI_lep_pt"] + df["PRI_tau_pt"]
        pt_diff = df["PRI_lep_pt"] - df["PRI_tau_pt"]
        df["PRI_lep_tau_pt_diff"] = pt_diff
        df["PRI_lep_tau_pt_sum"] = pt_sum
        df["DER_tau_lep_pt_balance"] = pt_diff / (pt_sum + _EPS)
        if "DER_sum_pt" in cols:
            df["DER_lep_tau_sum_to_sumpt"] = pt_sum / (df["DER_sum_pt"] + _EPS)
    if {"PRI_jet_all_pt", "DER_sum_pt"}.issubset(cols):
        df["DER_jet_all_to_sum_pt"] = df["PRI_jet_all_pt"] / (df["DER_sum_pt"] + _EPS)
    if {"DER_pt_tot", "DER_sum_pt"}.issubset(cols):
        df["DER_pt_tot_to_sum_pt"] = df["DER_pt_tot"] / (df["DER_sum_pt"] + _EPS)
    if {"PRI_jet_subleading_pt", "PRI_jet_leading_pt"}.issubset(cols):
        df["PRI_jet_pt_ratio"] = df["PRI_jet_subleading_pt"] / (df["PRI_jet_leading_pt"] + _EPS)


def _add_met_and_angular_features(df: pd.DataFrame) -> None:
    """Add missing transverse energy (MET) and angular kinematics features in-place."""
    cols = set(df.columns)
    if {"PRI_met", "PRI_met_sumet"}.issubset(cols):
        df["DER_met_to_sumet_ratio"] = df["PRI_met"] / (df["PRI_met_sumet"] + _EPS)
    if {"PRI_met", "DER_pt_h"}.issubset(cols):
        df["DER_met_to_pt_h_ratio"] = df["PRI_met"] / (df["DER_pt_h"] + _EPS)

    if {"PRI_lep_phi", "PRI_met_phi"}.issubset(cols):
        df["PRI_dphi_lep_met"] = delta_phi(df["PRI_lep_phi"], df["PRI_met_phi"])
        if "PRI_lep_pt" in cols and "PRI_met" in cols:
            df["DER_mt_lep_met"] = np.sqrt(
                np.clip(
                    2.0 * df["PRI_lep_pt"] * df["PRI_met"] * (1.0 - np.cos(df["PRI_dphi_lep_met"])),
                    0.0,
                    None,
                )
            )

    if {"PRI_tau_phi", "PRI_met_phi"}.issubset(cols):
        df["PRI_dphi_tau_met"] = delta_phi(df["PRI_tau_phi"], df["PRI_met_phi"])
        if "PRI_tau_pt" in cols and "PRI_met" in cols:
            df["DER_mt_tau_met"] = np.sqrt(
                np.clip(
                    2.0 * df["PRI_tau_pt"] * df["PRI_met"] * (1.0 - np.cos(df["PRI_dphi_tau_met"])),
                    0.0,
                    None,
                )
            )

    if {"PRI_tau_phi", "PRI_lep_phi"}.issubset(cols):
        df["PRI_dphi_tau_lep"] = delta_phi(df["PRI_tau_phi"], df["PRI_lep_phi"])
    if {"PRI_tau_eta", "PRI_lep_eta"}.issubset(cols):
        df["PRI_deta_tau_lep"] = np.abs(df["PRI_tau_eta"] - df["PRI_lep_eta"])

    if {"PRI_tau_pt", "PRI_tau_phi", "PRI_lep_pt", "PRI_lep_phi"}.issubset(cols):
        px_vis = df["PRI_tau_pt"] * np.cos(df["PRI_tau_phi"]) + df["PRI_lep_pt"] * np.cos(
            df["PRI_lep_phi"]
        )
        py_vis = df["PRI_tau_pt"] * np.sin(df["PRI_tau_phi"]) + df["PRI_lep_pt"] * np.sin(
            df["PRI_lep_phi"]
        )
        df["DER_pt_vis"] = np.hypot(px_vis, py_vis)
        if "PRI_met_phi" in cols:
            phi_vis = np.arctan2(py_vis, px_vis)
            df["DER_dphi_vis_met"] = delta_phi(phi_vis, df["PRI_met_phi"])

    if {"PRI_jet_leading_phi", "PRI_jet_subleading_phi"}.issubset(cols):
        df["PRI_dphi_jet_jet"] = delta_phi(df["PRI_jet_leading_phi"], df["PRI_jet_subleading_phi"])


def prepare_features(
    data: pd.DataFrame,
    add_engineered: bool = True,
    sentinel: float = SENTINEL_VALUE,
) -> pd.DataFrame:
    """Replace sentinel -999.0 values with NaN and build physics-informed features.

    Parameters
    ----------
    data : pd.DataFrame
        Input dataframe containing raw Higgs collision features.
    add_engineered : bool, default=True
        Whether to append domain-specific kinematic ratios and angular features.
    sentinel : float, default=-999.0
        Sentinel value encoding physically undefined measurements.

    Returns
    -------
    pd.DataFrame
        Cleaned and optionally feature-engineered copy of ``data``.
    """
    df_prep = data.replace(sentinel, np.nan).copy()

    if add_engineered:
        raw_cols = list(df_prep.columns)
        df_prep["n_missing_features"] = df_prep[raw_cols].isna().sum(axis=1).astype(np.int16)
        if "DER_mass_MMC" in raw_cols:
            df_prep["MMC_missing"] = df_prep["DER_mass_MMC"].isna().astype(np.int8)

        _add_mass_features(df_prep)
        _add_momentum_features(df_prep)
        _add_met_and_angular_features(df_prep)

    return df_prep.replace([np.inf, -np.inf], np.nan)

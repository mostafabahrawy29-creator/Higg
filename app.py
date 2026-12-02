"""Streamlit application for Higgs Boson Signal vs. Background Classification."""

from __future__ import annotations

from pathlib import Path
import sys

import numpy as np
import pandas as pd
import streamlit as st

PROJECT_DIR = Path(__file__).resolve().parent
if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))

from src.features import SENTINEL_VALUE, engineer_features  # noqa: E402
from src.metrics import DEFAULT_B_REG, calculate_ams  # noqa: E402

st.set_page_config(
    page_title="Higgs Boson Classification | AMS Dashboard",
    page_icon="⚛️",
    layout="wide",
)

st.title("⚛️ Higgs Boson Signal vs. Background Classification")
st.caption(
    "End-to-end ATLAS detector event classification ($H \\to \\tau^+\\tau^-$) "
    "with physics-informed feature engineering and Approximate Median Significance (AMS) optimization."
)

DATA_DIR = PROJECT_DIR / "data"
OUTPUTS_DIR = PROJECT_DIR / "outputs"
TRAINING_CSV = DATA_DIR / "training.csv"
SUBMISSION_CSV = OUTPUTS_DIR / "submission.csv"

tab_overview, tab_ams, tab_data = st.tabs(
    ["Overview & Status", "AMS Metric Simulator", "Data & Feature Engineering"]
)

with tab_overview:
    col1, col2, col3 = st.columns(3)
    col1.metric("Target Decay", "H → τ⁺τ⁻")
    col2.metric("Reference Luminosity", "250,000 events")
    col3.metric("Sentinel Value", f"{SENTINEL_VALUE:.1f}")

    st.subheader("Repository Artifact Status")
    status_rows = [
        {"Artifact": "data/training.csv", "Present": TRAINING_CSV.exists()},
        {"Artifact": "outputs/submission.csv", "Present": SUBMISSION_CSV.exists()},
    ]
    st.dataframe(pd.DataFrame(status_rows), use_container_width=True, hide_index=True)

    st.markdown(
        """
        ### Pipeline Highlights
        - **Sentinel Handling**: Converts `-999.0` structural missing values to `NaN` and adds missingness indicators.
        - **Kinematic Feature Engineering** (`src/features.py`): Mass ratios, transverse momentum balances, MET ratios, and wrapped azimuthal separations (`delta_phi`).
        - **Weighted GBDT Ensemble**: Combines class-balanced `XGBoost` and `CatBoost` with 5-fold out-of-fold (OOF) AMS threshold optimization.
        """
    )

with tab_ams:
    st.subheader("Interactive Approximate Median Significance (AMS) Calculator")
    st.latex(
        r"\text{AMS}(s, b) = \sqrt{2 \left( (s + b + b_{\text{reg}}) \ln\left(1 + \frac{s}{b + b_{\text{reg}}}\right) - s \right)}"
    )

    c1, c2, c3 = st.columns(3)
    s_val = c1.slider("Weighted Signal Yield (s)", min_value=1.0, max_value=500.0, value=120.0, step=1.0)
    b_val = c2.slider("Weighted Background Yield (b)", min_value=1.0, max_value=5000.0, value=900.0, step=10.0)
    b_reg = c3.number_input("Regularization (b_reg)", min_value=0.0, max_value=100.0, value=float(DEFAULT_B_REG), step=1.0)

    ams_score = calculate_ams(s_val, b_val, b_reg=b_reg)
    st.metric("Computed AMS Score", f"{ams_score:.4f}")

    s_grid = np.linspace(10.0, 500.0, 50)
    ams_curve = calculate_ams(s_grid, b_val, b_reg=b_reg)
    chart_df = pd.DataFrame({"Signal Yield (s)": s_grid, "AMS": ams_curve}).set_index("Signal Yield (s)")
    st.line_chart(chart_df)

with tab_data:
    st.subheader("Dataset & Kinematic Feature Preview")
    uploaded_file = st.file_uploader("Upload a Higgs event CSV sample (optional)", type=["csv"])

    df_sample: pd.DataFrame | None = None
    if uploaded_file is not None:
        df_sample = pd.read_csv(uploaded_file, nrows=500)
    elif TRAINING_CSV.exists():
        df_sample = pd.read_csv(TRAINING_CSV, nrows=500)
        st.info("Loaded first 500 rows from local `data/training.csv`.")
    else:
        st.warning(
            "`data/training.csv` is gitignored and not present in this environment. "
            "Upload a CSV sample above to inspect features."
        )

    if df_sample is not None:
        st.write(f"Raw shape: `{df_sample.shape[0]}` rows × `{df_sample.shape[1]}` columns")
        st.dataframe(df_sample.head(20), use_container_width=True)

        if st.button("Run Physics Feature Engineering (`src/features.py`)"):
            df_engineered = engineer_features(df_sample.copy())
            st.success(f"Engineered shape: `{df_engineered.shape[0]}` rows × `{df_engineered.shape[1]}` columns")
            st.dataframe(df_engineered.head(20), use_container_width=True)

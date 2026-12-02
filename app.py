"""Streamlit application for Higgs Boson Signal vs. Background Classification."""

from __future__ import annotations

from pathlib import Path
import sys

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.figure_factory as ff
import plotly.graph_objects as go
from scipy.stats import entropy, ks_2samp
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
import streamlit as st

PROJECT_DIR = Path(__file__).resolve().parent
if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))

from src.features import SENTINEL_VALUE, prepare_features  # noqa: E402
from src.metrics import DEFAULT_B_REG, calculate_ams  # noqa: E402

st.set_page_config(
    page_title="Higgs Boson Classifier | ATLAS LHC",
    page_icon="⚛️",
    layout="wide",
)

BG_URL = "https://images.unsplash.com/photo-1462331940025-496dfbfc7564?auto=format&fit=crop&w=1920&q=80"

st.markdown(
    f"""
    <style>
    .stApp {{
        background: linear-gradient(rgba(5, 8, 20, 0.55), rgba(5, 8, 20, 0.65)),
                    url("{BG_URL}") no-repeat center center fixed;
        background-size: cover;
        color: #FFFFFF;
    }}
    [data-testid="stSidebar"] {{
        background-color: rgba(0, 0, 0, 0.80) !important;
        backdrop-filter: blur(12px);
        border-right: 1px solid rgba(255, 255, 255, 0.15);
    }}
    .glass-card {{
        background: rgba(0, 0, 0, 0.75);
        backdrop-filter: blur(12px);
        border: 1px solid rgba(255, 255, 255, 0.18);
        border-radius: 14px;
        padding: 1.25rem 1.5rem;
        margin-bottom: 1rem;
        color: #FFFFFF;
    }}
    [data-testid="stMetric"] {{
        background: rgba(0, 0, 0, 0.75);
        backdrop-filter: blur(10px);
        border: 1px solid rgba(255, 255, 255, 0.18);
        border-radius: 12px;
        padding: 1rem;
    }}
    h1, h2, h3, h4, h5, h6, p, label, span, div, .stMarkdown {{
        color: #FFFFFF !important;
    }}
    .stDataFrame {{
        background: rgba(0, 0, 0, 0.75);
        border-radius: 10px;
    }}
    </style>
    """,
    unsafe_allow_html=True,
)

CORE_FEATURES = [
    "DER_mass_MMC",
    "DER_mass_transverse_met_lep",
    "DER_mass_vis",
    "DER_pt_h",
    "DER_deltaeta_jet_jet",
    "DER_mass_jet_jet",
    "DER_prodeta_jet_jet",
    "DER_deltar_tau_lep",
    "PRI_tau_pt",
    "PRI_met",
]

FEATURE_DESCRIPTIONS = {
    "DER_mass_MMC": "Estimated Higgs boson invariant mass (~125 GeV resonance peak for Signal).",
    "DER_mass_transverse_met_lep": "Transverse mass between MET and lepton; lower values favor Higgs decays.",
    "DER_mass_vis": "Invariant mass of visible tau + lepton decay products.",
    "DER_pt_h": "Transverse momentum of the reconstructed Higgs candidate.",
    "DER_deltaeta_jet_jet": "Pseudorapidity gap between leading & subleading jets (Vector Boson Fusion signature).",
    "DER_mass_jet_jet": "Invariant mass of the dijet system.",
    "DER_prodeta_jet_jet": "Product of leading/subleading jet pseudorapidities.",
    "DER_deltar_tau_lep": "Angular separation ΔR between hadronic tau and lepton.",
    "PRI_tau_pt": "Transverse momentum of the hadronic tau.",
    "PRI_met": "Missing transverse energy (MET) from escaping neutrinos.",
}


def apply_transparent_plotly(fig: go.Figure) -> go.Figure:
    """Apply transparent dark space styling to any Plotly figure."""
    fig.update_layout(
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(color="#FFFFFF"),
        legend=dict(bgcolor="rgba(0,0,0,0.4)", font=dict(color="#FFFFFF")),
        xaxis=dict(gridcolor="rgba(255,255,255,0.12)", zerolinecolor="rgba(255,255,255,0.2)"),
        yaxis=dict(gridcolor="rgba(255,255,255,0.12)", zerolinecolor="rgba(255,255,255,0.2)"),
    )
    return fig


@st.cache_data
def load_higgs_data(uploaded_bytes: bytes | None = None) -> tuple[pd.DataFrame, str]:
    """Load local training.csv sample, uploaded CSV, or generate a physics-matched fallback."""
    if uploaded_bytes is not None:
        from io import BytesIO

        df = pd.read_csv(BytesIO(uploaded_bytes), nrows=4000)
        return df, "Uploaded CSV Sample"

    local_csv = PROJECT_DIR / "data" / "training.csv"
    if local_csv.exists():
        df = pd.read_csv(local_csv, nrows=4000)
        return df, "Local data/training.csv (4,000-row sample)"

    # Fallback physics-matched synthetic sample when gitignored CSV is absent on Streamlit Cloud
    rng = np.random.default_rng(42)
    n_sig, n_bkg = 1028, 1972
    sig = pd.DataFrame(
        {
            "DER_mass_MMC": rng.normal(125.0, 18.0, n_sig).clip(40, 350),
            "DER_mass_transverse_met_lep": rng.gamma(2.2, 14.0, n_sig),
            "DER_mass_vis": rng.normal(82.0, 16.0, n_sig).clip(20, 250),
            "DER_pt_h": rng.gamma(2.5, 28.0, n_sig),
            "DER_deltaeta_jet_jet": rng.uniform(0.5, 5.5, n_sig),
            "DER_mass_jet_jet": rng.gamma(2.5, 160.0, n_sig),
            "DER_prodeta_jet_jet": rng.normal(-1.5, 3.2, n_sig),
            "DER_deltar_tau_lep": rng.normal(2.1, 0.55, n_sig).clip(0.3, 4.5),
            "PRI_tau_pt": rng.gamma(3.0, 15.0, n_sig),
            "PRI_met": rng.gamma(2.4, 18.0, n_sig),
            "PRI_jet_num": rng.choice([0, 1, 2, 3], size=n_sig, p=[0.35, 0.30, 0.25, 0.10]),
            "Label": "s",
        }
    )
    bkg = pd.DataFrame(
        {
            "DER_mass_MMC": rng.normal(98.0, 34.0, n_bkg).clip(20, 350),
            "DER_mass_transverse_met_lep": rng.gamma(3.2, 18.0, n_bkg),
            "DER_mass_vis": rng.normal(74.0, 26.0, n_bkg).clip(15, 250),
            "DER_pt_h": rng.gamma(1.8, 22.0, n_bkg),
            "DER_deltaeta_jet_jet": rng.uniform(0.1, 3.8, n_bkg),
            "DER_mass_jet_jet": rng.gamma(1.8, 120.0, n_bkg),
            "DER_prodeta_jet_jet": rng.normal(0.4, 2.8, n_bkg),
            "DER_deltar_tau_lep": rng.normal(2.5, 0.75, n_bkg).clip(0.3, 4.8),
            "PRI_tau_pt": rng.gamma(2.2, 14.0, n_bkg),
            "PRI_met": rng.gamma(2.1, 16.0, n_bkg),
            "PRI_jet_num": rng.choice([0, 1, 2, 3], size=n_bkg, p=[0.42, 0.32, 0.18, 0.08]),
            "Label": "b",
        }
    )
    df = pd.concat([sig, bkg], ignore_index=True).sample(frac=1.0, random_state=42).reset_index(drop=True)
    return df, "Synthetic ATLAS Demo Sample (data/training.csv is gitignored)"


@st.cache_resource
def train_higgs_pipeline(df_hash: int, df: pd.DataFrame) -> Pipeline:
    """Train and cache a RandomForest pipeline on the 10 core ATLAS features."""
    work = df.replace(SENTINEL_VALUE, np.nan).copy()
    X = work[CORE_FEATURES]
    y = (work["Label"] == "s").astype(int)
    pipe = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("rf", RandomForestClassifier(n_estimators=150, max_depth=10, random_state=42, n_jobs=-1)),
        ]
    )
    pipe.fit(X, y)
    return pipe


def compute_separability(df: pd.DataFrame, features: list[str]) -> pd.DataFrame:
    """Rank features by KS statistic and KL Divergence between Signal and Background."""
    sig_df = df[df["Label"] == "s"]
    bkg_df = df[df["Label"] == "b"]
    rows = []
    for feat in features:
        s_vals = sig_df[feat].replace(SENTINEL_VALUE, np.nan).dropna().values
        b_vals = bkg_df[feat].replace(SENTINEL_VALUE, np.nan).dropna().values
        if len(s_vals) < 10 or len(b_vals) < 10:
            continue
        ks_stat, ks_p = ks_2samp(s_vals, b_vals)
        bins = np.histogram_bin_edges(np.concatenate([s_vals, b_vals]), bins=30)
        p_hist, _ = np.histogram(s_vals, bins=bins, density=False)
        q_hist, _ = np.histogram(b_vals, bins=bins, density=False)
        p_prob = (p_hist + 1e-6) / (p_hist.sum() + 1e-6 * len(p_hist))
        q_prob = (q_hist + 1e-6) / (q_hist.sum() + 1e-6 * len(q_hist))
        kl_div = float(entropy(p_prob, q_prob))
        rows.append(
            {
                "Feature": feat,
                "KS Statistic": round(float(ks_stat), 4),
                "KS p-value": f"{ks_p:.2e}",
                "KL Divergence": round(kl_div, 4),
            }
        )
    if not rows:
        return pd.DataFrame(columns=["Feature", "KS Statistic", "KS p-value", "KL Divergence"])
    return pd.DataFrame(rows).sort_values("KS Statistic", ascending=False).reset_index(drop=True)


# --- Sidebar Navigation & Filters ---
st.sidebar.title("⚛️ ATLAS Navigation")
page = st.sidebar.radio(
    "Select Page",
    ["🌠 Overview", "📊 Physics Analytics", "🔭 Particle Classifier"],
)

uploaded = st.sidebar.file_uploader("Upload Custom Higgs CSV (Optional)", type=["csv"])
raw_df, data_source = load_higgs_data(uploaded.getvalue() if uploaded else None)

st.sidebar.markdown("---")
st.sidebar.subheader("🎛️ Event Filters")
class_filter = st.sidebar.multiselect(
    "Event Class",
    options=["s", "b"],
    default=["s", "b"],
    format_func=lambda x: "Signal (H → τ⁺τ⁻)" if x == "s" else "Background",
)
jet_options = sorted(raw_df["PRI_jet_num"].dropna().unique().astype(int).tolist()) if "PRI_jet_num" in raw_df.columns else [0, 1, 2, 3]
jet_filter = st.sidebar.multiselect("Jet Multiplicity (PRI_jet_num)", options=jet_options, default=jet_options)
mmc_clean = raw_df["DER_mass_MMC"].replace(SENTINEL_VALUE, np.nan).dropna()
mmc_min, mmc_max = float(mmc_clean.min()), float(min(mmc_clean.max(), 400.0))
mmc_range = st.sidebar.slider("DER_mass_MMC Range (GeV)", min_value=0.0, max_value=400.0, value=(mmc_min, mmc_max))

filtered_df = raw_df[raw_df["Label"].isin(class_filter)].copy()
if "PRI_jet_num" in filtered_df.columns:
    filtered_df = filtered_df[filtered_df["PRI_jet_num"].isin(jet_filter)]
filtered_df = filtered_df[
    (filtered_df["DER_mass_MMC"] == SENTINEL_VALUE)
    | ((filtered_df["DER_mass_MMC"] >= mmc_range[0]) & (filtered_df["DER_mass_MMC"] <= mmc_range[1]))
]

model_pipe = train_higgs_pipeline(len(raw_df), raw_df)

# --- Page 1: Overview ---
if page == "🌠 Overview":
    st.title("⚛️ Higgs Boson Signal vs. Background Classification")
    st.markdown(
        f'<div class="glass-card"><b>Active Data Source:</b> {data_source} | '
        f"<b>Filtered Events:</b> {len(filtered_df):,}</div>",
        unsafe_allow_html=True,
    )

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Reference Events", "250,000")
    k2.metric("Signal Ratio", "34.27%")
    k3.metric("Engineered Features", "56")
    k4.metric("Model Stack", "XGB + CatBoost")

    st.markdown(
        """
        <div class="glass-card">
        <h3>🔬 Physics & Machine Learning Challenge</h3>
        <p>At the Large Hadron Collider (LHC), identifying rare Higgs boson decays (<b>H → τ⁺τ⁻</b>) amidst
        overwhelming Standard Model background processes requires optimizing the <b>Approximate Median Significance (AMS)</b>
        rather than standard accuracy:</p>
        <ul>
            <li><b>Signal (s):</b> Genuine Higgs boson decays peaking near <code>125 GeV</code> in <code>DER_mass_MMC</code>.</li>
            <li><b>Background (b):</b> Z → τ⁺τ⁻, tt̄, and W+jets events carrying non-uniform physics cross-section weights.</li>
            <li><b>Sentinel Missingness (-999.0):</b> Structural undefined kinematics (e.g., dijet angles when <code>PRI_jet_num &lt; 2</code>).</li>
        </ul>
        </div>
        """,
        unsafe_allow_html=True,
    )

    with st.expander("🧮 Interactive AMS Metric Simulator"):
        c1, c2, c3 = st.columns(3)
        s_val = c1.slider("Signal Weight (s)", 1.0, 500.0, 120.0)
        b_val = c2.slider("Background Weight (b)", 1.0, 5000.0, 900.0)
        b_reg = c3.number_input("b_reg", 0.0, 100.0, float(DEFAULT_B_REG))
        st.metric("AMS Score", f"{calculate_ams(s_val, b_val, b_reg):.4f}")

# --- Page 2: Physics Analytics ---
elif page == "📊 Physics Analytics":
    st.title("📊 Cosmic & Kinematic Analytics")
    if len(filtered_df) < 20:
        st.warning("Too few events match the current sidebar filters. Please broaden your filter selection.")
    else:
        st.markdown('<div class="glass-card"><h3>1. Feature Separability Ranking (KS Test & KL Divergence)</h3></div>', unsafe_allow_html=True)
        sep_df = compute_separability(filtered_df, CORE_FEATURES)
        st.dataframe(sep_df, use_container_width=True, hide_index=True)

        st.markdown('<div class="glass-card"><h3>2. Distribution & SHAP-Style Feature Impact</h3></div>', unsafe_allow_html=True)
        c1, c2 = st.columns([2, 1])
        selected_feat = c1.selectbox("Select Kinematic Feature", CORE_FEATURES)
        plot_mode = c2.radio("Plot Type", ["Violin Plot", "KDE Plot"], horizontal=True)

        plot_df = filtered_df[[selected_feat, "Label"]].replace(SENTINEL_VALUE, np.nan).dropna()
        plot_df["Class"] = plot_df["Label"].map({"s": "Signal (Higgs)", "b": "Background"})

        if plot_mode == "Violin Plot":
            fig = px.violin(
                plot_df,
                x="Class",
                y=selected_feat,
                color="Class",
                box=True,
                points=False,
                color_discrete_map={"Signal (Higgs)": "#39FF14", "Background": "#DC143C"},
                title=f"{selected_feat} Distribution by Class",
            )
            st.plotly_chart(apply_transparent_plotly(fig), use_container_width=True)
        else:
            sig_vals = plot_df[plot_df["Label"] == "s"][selected_feat].values
            bkg_vals = plot_df[plot_df["Label"] == "b"][selected_feat].values
            if len(sig_vals) > 5 and len(bkg_vals) > 5:
                fig = ff.create_distplot(
                    [sig_vals, bkg_vals],
                    ["Signal (Higgs)", "Background"],
                    colors=["#39FF14", "#DC143C"],
                    show_hist=False,
                    show_rug=False,
                )
                fig.update_layout(title=f"KDE Density: {selected_feat}")
                st.plotly_chart(apply_transparent_plotly(fig), use_container_width=True)
            else:
                st.info("Select both Signal and Background in the sidebar to compare KDE curves.")

        importances = model_pipe.named_steps["rf"].feature_importances_
        feat_imp = dict(zip(CORE_FEATURES, importances))
        imp_val = feat_imp.get(selected_feat, 0.0)
        sig_mean = plot_df[plot_df["Label"] == "s"][selected_feat].mean()
        bkg_mean = plot_df[plot_df["Label"] == "b"][selected_feat].mean()
        direction = "higher" if sig_mean > bkg_mean else "lower"
        st.markdown(
            f"""
            <div class="glass-card">
            <b>SHAP-Style Model Insight ({selected_feat}):</b><br>
            • Random Forest Importance: <code>{imp_val:.2%}</code><br>
            • Physics Meaning: {FEATURE_DESCRIPTIONS[selected_feat]}<br>
            • Directional Impact: Signal events exhibit <b>{direction}</b> mean values
              (<code>{sig_mean:.2f}</code> vs. Background <code>{bkg_mean:.2f}</code>), driving positive Higgs probability.
            </div>
            """,
            unsafe_allow_html=True,
        )

        st.markdown('<div class="glass-card"><h3>3. PCA 2D Projection & Approximate Decision Boundary</h3></div>', unsafe_allow_html=True)
        pca_work = filtered_df[CORE_FEATURES + ["Label"]].replace(SENTINEL_VALUE, np.nan).dropna()
        if len(pca_work) >= 30 and pca_work["Label"].nunique() == 2:
            X_pca_in = StandardScaler().fit_transform(pca_work[CORE_FEATURES])
            pca = PCA(n_components=2, random_state=42)
            coords = pca.fit_transform(X_pca_in)
            y_bin = (pca_work["Label"] == "s").astype(int).values
            lr = LogisticRegression().fit(coords, y_bin)

            x_min, x_max = coords[:, 0].min() - 0.5, coords[:, 0].max() + 0.5
            xs = np.linspace(x_min, x_max, 100)
            w0, w1 = lr.coef_[0]
            b0 = lr.intercept_[0]
            ys = -(w0 * xs + b0) / (w1 + 1e-8)

            pca_df = pd.DataFrame(
                {
                    "PC1": coords[:, 0],
                    "PC2": coords[:, 1],
                    "Class": pca_work["Label"].map({"s": "Signal (Higgs)", "b": "Background"}),
                }
            )
            fig_pca = px.scatter(
                pca_df.sample(min(1500, len(pca_df)), random_state=42),
                x="PC1",
                y="PC2",
                color="Class",
                opacity=0.7,
                color_discrete_map={"Signal (Higgs)": "#39FF14", "Background": "#DC143C"},
                title=f"2-Component PCA (Explained Variance: {pca.explained_variance_ratio_.sum():.1%})",
            )
            fig_pca.add_trace(
                go.Scatter(
                    x=xs,
                    y=ys,
                    mode="lines",
                    name="Approx. Decision Boundary",
                    line=dict(color="#00E5FF", width=2.5, dash="dash"),
                )
            )
            st.plotly_chart(apply_transparent_plotly(fig_pca), use_container_width=True)

        if st.checkbox("Preview Engineered Features (`src/features.py`)"):
            st.dataframe(prepare_features(filtered_df.head(50).copy()), use_container_width=True)

# --- Page 3: Particle Classifier ---
else:
    st.title("🔭 Higgs Event Classifier")
    st.markdown(
        '<div class="glass-card">Enter 10 ATLAS detector kinematic parameters to classify the collision event.</div>',
        unsafe_allow_html=True,
    )

    medians = raw_df[CORE_FEATURES].replace(SENTINEL_VALUE, np.nan).median().to_dict()
    with st.form("higgs_classifier_form"):
        col_left, col_right = st.columns(2)
        inputs: dict[str, float] = {}
        for idx, feat in enumerate(CORE_FEATURES):
            target_col = col_left if idx < 5 else col_right
            default_v = float(medians.get(feat, 0.0))
            inputs[feat] = target_col.number_input(feat, value=round(default_v, 3), format="%.3f")
        submitted = st.form_submit_button("Analyze Particle Event")

    if submitted:
        X_in = pd.DataFrame([inputs])[CORE_FEATURES]
        proba = model_pipe.predict_proba(X_in)[0]
        sig_prob = float(proba[1])
        is_signal = sig_prob >= 0.5
        label_text = "HIGGS SIGNAL (H → τ⁺τ⁻)" if is_signal else "STANDARD MODEL BACKGROUND"
        color_hex = "#39FF14" if is_signal else "#DC143C"

        res_col, gauge_col = st.columns([1, 1.3])
        with res_col:
            st.markdown(
                f"""
                <div class="glass-card" style="border-color: {color_hex}; text-align: center; padding: 2rem;">
                    <h2 style="color: {color_hex} !important; margin-bottom: 0.5rem;">{label_text}</h2>
                    <p style="font-size: 1.2rem;">Signal Probability: <b>{sig_prob:.2%}</b></p>
                </div>
                """,
                unsafe_allow_html=True,
            )
        with gauge_col:
            fig_gauge = go.Figure(
                go.Indicator(
                    mode="gauge+number",
                    value=sig_prob * 100.0,
                    number={"suffix": "%", "font": {"color": "#FFFFFF"}},
                    title={"text": "Signal Confidence", "font": {"color": "#FFFFFF"}},
                    gauge={
                        "axis": {"range": [0, 100], "tickcolor": "#FFFFFF"},
                        "bar": {"color": color_hex},
                        "bgcolor": "rgba(255,255,255,0.1)",
                        "steps": [
                            {"range": [0, 50], "color": "rgba(220, 20, 60, 0.25)"},
                            {"range": [50, 100], "color": "rgba(57, 255, 20, 0.25)"},
                        ],
                    },
                )
            )
            st.plotly_chart(apply_transparent_plotly(fig_gauge), use_container_width=True)

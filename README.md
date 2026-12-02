# Higgs Boson Signal vs. Background Classification

[![Streamlit App](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://higgs-atlas-classifier.streamlit.app/)

End-to-end machine learning pipeline for identifying Higgs boson decays ($H \to \tau^+\tau^-$) from simulated ATLAS detector collision events using physics-informed feature engineering, class-balanced event weighting, gradient-boosted decision trees, and out-of-fold Approximate Median Significance (AMS) threshold optimization.

---

## Problem Statement

In high-energy particle physics experiments at the Large Hadron Collider (LHC), detecting rare Higgs boson decays amidst overwhelming Standard Model background processes is a weighted binary classification problem. Unlike standard accuracy or ROC-AUC optimization, discovery significance depends directly on:

1. **Physics Event Weights (`Weight`)**: Simulated events carry non-uniform importance weights reflecting cross-sections and detector acceptance. Misclassifying a high-weight background event severely degrades statistical discovery power.
2. **Structural Sentinel Missingness (`-999.0`)**: Quantities requiring two jets (`DER_mass_jet_jet`, `PRI_jet_subleading_*`) or Missing Mass Calculator convergence (`DER_mass_MMC`) are undefined for certain event topologies and encoded as `-999.0`.
3. **Asymmetric Decision Cutoffs**: Maximizing discovery significance requires tuning the probability cutoff $\tau^*$ on out-of-fold validation predictions rather than defaulting to $\tau = 0.50$.

---

## Evaluation Metric: Approximate Median Significance (AMS)

Model performance is governed by the official Higgs Boson Challenge **AMS** metric:

$$\text{AMS}(s, b) = \sqrt{2 \left( (s + b + b_{\text{reg}}) \ln\left(1 + \frac{s}{b + b_{\text{reg}}}\right) - s \right)}$$

where:
- $s = \alpha \sum_{i \in \hat{S} \cap S} w_i$ is the luminosity-scaled weighted sum of true signal events (`s`) classified as signal.
- $b = \alpha \sum_{i \in \hat{S} \cap B} w_i$ is the luminosity-scaled weighted sum of true background events (`b`) classified as signal.
- $b_{\text{reg}} = 10.0$ is a regularization constant stabilizing low-background regimes.
- $\alpha = \frac{N_{\text{ref}}}{N_{\text{eval}}}$ scales any stratified evaluation fold of size $N_{\text{eval}}$ back to the reference luminosity of $N_{\text{ref}} = 250{,}000$ training events.

---

## Repository Architecture

```text
Higg_Project/
├── data/
│   └── README.md             # Download instructions and schema documentation (CSVs gitignored)
├── src/
│   ├── __init__.py
│   ├── metrics.py            # Vectorized AMS calculation, curve sweep, OOF cutoff solver, weight balancing
│   ├── features.py           # Sentinel (-999.0 -> NaN) conversion and kinematic feature engineering
│   └── evaluation.py         # Benchmark evaluation, OOF fold reporting, and Kaggle submission builder
├── models/
│   └── .gitkeep              # Placeholder for local serialized artifacts (binaries gitignored)
├── outputs/
│   └── .gitkeep              # Placeholder for generated predictions and figures (CSVs gitignored)
├── task_higg.ipynb           # Main end-to-end EDA, modeling, OOF tuning, and explainability notebook
├── requirements.txt          # Minimal Python dependencies
├── .gitignore                # Excludes datasets, model binaries, logs, secrets, and OS artifacts
└── README.md
```

---

## Pipeline & Methodology

1. **Exploratory Data Analysis (`task_higg.ipynb`)**
   - Audits class imbalance (`65.73%` background vs. `34.27%` signal by count, with total physics weights ~`411,000` background vs. ~`692` signal), jet-multiplicity sentinel patterns, and `DER_mass_MMC` resonance around `125 GeV`.
2. **Sentinel & Physics Feature Engineering (`src/features.py`)**
   - Converts `-999.0` to `NaN` so tree models learn native missing-branch splits while linear/RF pipelines use leakage-safe median imputation with missingness indicators.
   - Derives 26 domain-specific kinematic features (56 total features):
     - **Mass Ratios & Resonance Proximity**: `DER_mass_ratio_MMC_vis`, `DER_mass_MMC_diff_vis`, `DER_mass_MMC_higgs_delta`, `DER_transverse_to_vis_mass`, `DER_vis_to_sum_pt_mass`.
     - **Transverse Momentum Balances**: `DER_pt_ratio_h_tot`, `DER_tau_lep_pt_balance`, `DER_lep_tau_sum_to_sumpt`, `DER_jet_all_to_sum_pt`, `DER_pt_tot_to_sum_pt`, `PRI_jet_pt_ratio`.
     - **MET & Wrapped Angular Kinematics**: `DER_met_to_sumet_ratio`, `DER_met_to_pt_h_ratio`, periodic `delta_phi` separations (`PRI_dphi_lep_met`, `PRI_dphi_tau_met`, `PRI_dphi_tau_lep`, `PRI_dphi_jet_jet`), reconstructed transverse masses (`DER_mt_tau_met`, `DER_mt_lep_met`), and visible $\tau\ell$ momentum alignment (`DER_pt_vis`, `DER_dphi_vis_met`).
3. **Ablations & Weighted Gradient Boosting**
   - Validates `-999.0` literal vs. `NaN` imputation and compares unweighted, raw-weighted, and class-balanced physics-weighted (`balance_sample_weights`) training.
   - Tunes `XGBClassifier` (`tree_method="hist"`) with `RandomizedSearchCV` using balanced physics weights and combines it with balanced `CatBoostClassifier`.
4. **5-Fold Out-of-Fold (OOF) Threshold Optimization & Diagnostics (`src/metrics.py`, `src/evaluation.py`)**
   - Sweeps ensemble blend weights and probability cutoffs strictly on 5-fold stratified OOF predictions within the 80% development split, verifying generalization on the untouched 20% holdout set (`AMS @ 0.50` vs. `AMS @ tau*`).
   - Plots **AMS-vs-Threshold** sensitivity curves, multi-model **ROC curves**, and the OOF-threshold **Confusion Matrix**.
5. **Explainability & Bagged Test Inference**
   - Generates **TreeSHAP** global + directional summary plots (using `shap.TreeExplainer` or XGBoost native C++ `pred_contribs`) and **AMS-weighted Permutation Importance** error-bar plots.
   - Trains a 5-fold bagged ensemble on 100% of `training.csv` and exports a validated `outputs/submission.csv` (`EventId`, `RankOrder`, `Class`).

---

## Setup & Usage

1. **Clone the repository and enter the project directory:**
   ```bash
   git clone <your-repo-url>
   cd Higg_Project
   ```

2. **Create a virtual environment and install dependencies:**
   ```bash
   python -m venv venv
   # Windows PowerShell:
   .\venv\Scripts\Activate.ps1
   # Linux / macOS:
   # source venv/bin/activate

   pip install -r requirements.txt
   ```

3. **Download the dataset:**
   Follow [`data/README.md`](data/README.md) to place `training.csv` and `test.csv` inside `./data/`.

4. **Run the notebook:**
   Open `task_higg.ipynb` in JupyterLab or VS Code and run all cells sequentially. Generated test predictions are written to `outputs/submission.csv`.

---

## Results Summary

Evaluated on the stratified 50,000-event holdout validation set (`N_ref = 250,000` luminosity scaling) and 5-fold out-of-fold (OOF) cross-validation on the 200,000-event development split.

| Model | Holdout ROC-AUC | AMS @ Default (0.50) | Optimal Threshold ($\tau^*$) | Holdout Best AMS | Signal Fraction |
|---|---:|---:|---:|---:|---:|
| Dummy Classifier | 0.5000 | 0.0000 | 0.3427 | 1.0873 | 100.00% |
| Logistic Regression | 0.8739 | 2.5811 | 0.6738 | 2.8838 | 19.56% |
| Random Forest | 0.9074 | 2.9206 | 0.7872 | 3.5792 | 15.08% |
| CatBoost (Balanced) | 0.9019 | 2.4048 | 0.9380 | 3.7065 | 14.79% |
| Tuned XGBoost (Balanced) | 0.9026 | 2.4340 | 0.9401 | 3.8098 | 13.77% |
| **Blended Ensemble (70% XGB + 30% CB)** | **0.9029** | **2.4260** | **0.9389** | **3.8101** | **14.20%** |

### Out-of-Fold & Ablation Summary
- **Selected Blend Ratio:** `70% Tuned XGBoost + 30% Balanced CatBoost` (`OOF ROC-AUC = 0.9009`)
- **5-Fold Mean OOF AMS (Default `0.50`):** `2.3964` (`Global OOF AMS @ 0.50 = 2.3962`)
- **5-Fold Mean OOF AMS (OOF-Tuned $\tau^* = 0.9344$):** `3.6794 +/- 0.0898` (`Global OOF AMS @ 0.9344 = 3.6773`, OOF signal fraction `14.95%`)
- **Holdout AMS at Leak-Free OOF Threshold (`0.9344`):** `3.7644` (`+1.3385` gain over default `0.50`)
- **Preprocessing & Weight Ablations (Holdout Best AMS):**
  - `NaN + Median Impute` (`3.5792`) outperformed keeping `-999.0` literally (`3.4841`) on Random Forest.
  - Balanced/weighted XGBoost (`3.7290` balanced / `3.7517` raw) outperformed unweighted XGBoost (`3.7079`).

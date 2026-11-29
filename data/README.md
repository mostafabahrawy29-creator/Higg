# Dataset Instructions

Raw collision data files are excluded from version control due to size (`training.csv` ~55 MB, `test.csv` ~112 MB).

## Source

Download the **Higgs Boson Machine Learning Challenge** dataset from either:
- **Kaggle Competition:** [Higgs Boson Machine Learning Challenge](https://www.kaggle.com/c/higgs-boson/data)
- **CERN Open Data Portal:** [ATLAS Higgs Boson Machine Learning Challenge 2014 (Record 328)](https://opendata.cern.ch/record/328)

## Option 1: Kaggle CLI

```bash
kaggle competitions download -c higgs-boson -p ./data
```

Extract the downloaded archives so that the CSV files live directly inside `./data/`:

```text
data/
├── README.md
├── training.csv    # 250,000 labeled collision events (33 columns)
└── test.csv        # 550,000 unlabeled collision events (31 columns)
```

## Schema Summary

- **`EventId`**: Unique integer identifier for each simulated collision event.
- **`DER_*` (13 features)**: Derived physics quantities computed from primitive detector measurements (e.g., `DER_mass_MMC`, `DER_mass_transverse_met_lep`, `DER_mass_vis`).
- **`PRI_*` (17 features)**: Primitive raw detector measurements for hadronic tau (`tau`), lepton (`lep`), missing transverse energy (`met`), and hadronic jets (`jet`).
- **`-999.0` Sentinel**: Encodes physically undefined quantities (for example, dijet invariant mass when `PRI_jet_num < 2`, or failed Missing Mass Calculator convergence).
- **`Weight`** (`training.csv` only): Non-negative physics luminosity weight normalized to the full expected event yield.
- **`Label`** (`training.csv` only): Event class (`s` for $H \to \tau^+\tau^-$ signal, `b` for background).

# DL-Based Creep Behaviour Prediction of Grade 91 Steel

A machine learning project comparing Polynomial Ridge Regression and a feedforward Artificial Neural Network (ANN) for strain-rate prediction from creep simulation data. The selected ANN uses physics-informed input transformations and an early-time weighted loss to improve curve reconstruction across temperature and stress conditions.

## Problem statement

The scope of creep behaviour prediction in this project is **strain-rate estimation conditioned on known strain**, not autonomous strain evolution or lifetime prediction.

Predict the creep strain rate (Dvm) using temperature (T), nominal stress (Stress), time (Time) and known strain (Evm). Creep response is nonlinear and spans several orders of magnitude, making accurate prediction across conditions challenging.

## Dataset and evaluation design

The recorded experiment uses 45 simulation curves across three temperatures (873, 923 and 973 K) and 15 nominal stresses (2–200 MPa). Data cleaning produced 1,181,108 observations. Splitting was performed by complete curves rather than randomly splitting individual rows.

| Split | Conditions | Curves |
| --- | --- | ---: |
| Training | 873 and 973 K, excluding 6, 60 and 140 MPa | 24 |
| Validation | 873 and 973 K at 6, 60 and 140 MPa | 6 |
| Temperature generalization | 923 K, all 15 stress levels | 15 |

Training curves were sampled on a logarithmic time grid (up to 1,000 points per curve), resulting in 17,177 training observations. Validation and 923 K evaluation use the full cleaned curves. All scalers are fitted using the training split only.

## Methodology

- **Data preparation:** parse simulation output files, remove duplicate rows, consolidate duplicate timestamps and organize curves by temperature and stress.
- **Feature engineering:** inverse absolute temperature `1/T`, `log10(Stress)`, `log10(Time)` and `log10(1 + Evm/s)`, where `s` is the minimum positive training strain. The target is `log10(Dvm)`; inputs and target are standardized.
- **Baseline:** polynomial features with temperature exponent limited to at most one, followed by standardization and Ridge regression. The selected polynomial degree is 3 and alpha is 0.01.
- **Neural network:** 4 → 64 → 64 → 32 → 1, SiLU activations, 6,593 trainable parameters. Adam optimizer (learning rate 0.001), batch size 256, maximum 300 epochs, and early stopping based on curve-balanced validation MSE.
- **Weighted loss:** `sum(w * (y_pred - y_true)^2) / sum(w)` in standardized log-target space; weight 3 for `Time <= 10`, otherwise 1. The recorded best checkpoint was epoch 60 (early stopping at epoch 110).
- **Inference:** inverse-standardize the predicted log target and exponentiate base 10 to obtain Dvm.

## Recorded results

These are metrics from the saved notebook outputs of the completed experiments, not a fresh execution of this repository. R² is computed in original strain-rate space unless labeled logarithmic.

| Metric | Polynomial Ridge | Final weighted ANN |
| --- | ---: | ---: |
| Training R² | 0.908937 | 0.943660 |
| Stress-validation R² | 0.973621 | 0.987542 |
| 923 K R² | -8.281973 | 0.966552 |
| 923 K log R² | 0.866082 | 0.997278 |
| 923 K log RMSE | 0.670294 | 0.095571 |
| 923 K curve-balanced log MSE | 0.439537 | 0.008195 |

The final weighted ANN reduced the curve-balanced log MSE at 923 K from approximately 0.012681 (original unweighted ANN) to 0.008195 (approximately 35.4% reduction). Initial-region R² improved from 0.650281 to 0.739987, and remaining-region R² improved from 0.977147 to 0.981780. The original ANN retained slightly better stress-validation performance (R² 0.993485).

## Repository structure

```text
.
├── 01_Data_Preparation.ipynb
├── 02_EDA_and_Feature_Engineering.ipynb
├── 03_Polynomial_Ridge_Regression.ipynb
├── 04_Artificial_Neural_Network.ipynb
├── 05_Generalization_and_Prediction.ipynb
├── requirements.txt
├── .gitignore
└── README.md
```

## Setup and execution

The notebooks were originally run using Python 3.14.6. Use a Python environment supported by PyTorch and the other dependencies. Exact package versions from the original run were not recorded in the notebook sources; `requirements.txt` lists the directly required packages rather than a locked environment.

```bash
python -m venv .venv
# Windows PowerShell (use the environment's Python directly):
.venv\Scripts\python.exe -m pip install -r requirements.txt
.venv\Scripts\python.exe -m notebook
```

For Linux/macOS, replace `.venv\Scripts\python.exe` with `.venv/bin/python`.

The original raw data, processed arrays, trained weights and generated CSV files are not distributed in this repository. To reproduce the workflow, obtain authorized access to the original simulation data, create `raw_data/` in the repository root, and place the 45 `.OUT` files in it, named like `creep_873K_2MPa.OUT`. The parser expects whitespace-separated simulation output with time, strain, strain rate and stress as the first four numeric fields. Run the five notebooks in numerical order from the repository root. Notebooks create `data/`, `models/` and `results/` as needed. The final evaluation notebook loads `models/ann_weighted.pth`, `models/ridge_model.pkl` and the preprocessing artifacts. If these already exist and correspond to the same run, retraining is not necessary to perform evaluation.

The repository includes clean notebook source without embedded simulation outputs. The reported aggregate metrics above are retained for reference. Numerical results can vary when retraining with different package versions, hardware or environments.

## Limitations

- The 923 K data were excluded from gradient fitting, but used in feature and model selection. Reported scores are development/generalization results, not an independent final test.
- The strain rate is conditioned on known strain. This is not a standalone autonomous creep-curve generator or a rupture-life predictor.
- The weighted loss improved early-region metrics at 923 K but did not resolve the exact first-point error: the recorded mean absolute percentage error at the first point was 51.97%.
- The temperature range, material and stress conditions are limited to the available simulations; independent evaluation and physical validation are needed before engineering deployment.

## Tools

Python, NumPy, pandas, Matplotlib, scikit-learn, PyTorch, joblib and Jupyter Notebook.

## Data and publication

Simulation data and model artifacts are excluded by default. Sharing them, plots, or additional results requires permission from the relevant research data owner. No redistribution license is asserted for those materials.

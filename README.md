# Freightly: Freight Cost Prediction

A machine learning project that predicts the **freight cost** of a vendor invoice from its **invoice amount (Dollars)**, with a modern dark-mode **Streamlit** app for single estimates, batch predictions and model training.

![Python](https://img.shields.io/badge/Python-3.x-3776AB?logo=python&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-ML-F7931E?logo=scikit-learn&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-App-FF4B4B?logo=streamlit&logoColor=white)
![SQLite](https://img.shields.io/badge/SQLite-Data-003B57?logo=sqlite&logoColor=white)

## Preview

**Estimate page:** predicted freight, share of invoice, landed total and a sensitivity chart.

![Estimate freight cost](docs/estimate.png)

**Train and compare page:** three models benchmarked, best one saved automatically.

![Train and compare models](docs/training.png)

## Overview

Freight is a hidden but significant part of procurement cost. This project learns the relationship between what a vendor invoices and what is charged for freight, so teams can:

- estimate freight for a new invoice before it is booked,
- score many invoices at once from a CSV,
- retrain and compare models whenever new data arrives.

## Features

- **Estimate:** enter an invoice amount and get predicted freight, freight as a share of the invoice, landed total and a sensitivity chart.
- **Batch:** upload a CSV with a `Dollars` column, get a freight estimate for every row and download the results.
- **Model:** see the algorithm in use, its parameters, the response curve and configuration.
- **Train and compare:** train Linear Regression, Decision Tree and Random Forest on the database, compare MAE / RMSE / R², and automatically save the best model (lowest MAE).

## Model performance

Evaluated on a held-out 20% test set (`random_state=42`).

| Model | MAE ($) | RMSE ($) | R² (%) |
| --- | --- | --- | --- |
| **Linear Regression** (selected) | **24.11** | **124.72** | **96.99** |
| Random Forest (`max_depth=5`) | 27.20 | 131.76 | 96.64 |
| Decision Tree (`max_depth=4`) | 38.12 | 138.25 | 96.30 |

Linear Regression gave the lowest error, which suggests freight grows almost linearly with invoice value in this dataset. It is also the simplest and most explainable of the three, so it is the model the app serves.

## Tech stack

| Area | Tools |
| --- | --- |
| Language | Python |
| ML | scikit-learn (LinearRegression, DecisionTreeRegressor, RandomForestRegressor) |
| Data | SQLite, pandas, NumPy |
| App | Streamlit with a custom CSS dark theme |
| Persistence | joblib |
| Packaging | uv, `pyproject.toml` |

## Project structure

```
freight_cost_prediction/
├── data/
│   └── freight_cost.db              # SQLite database (vendor_invoice table)
├── freight_cost_prediction/
│   ├── app.py                       # Streamlit app
│   ├── data_preprocesing.py         # load data, select features, train/test split
│   ├── model_evaluation.py          # model training and evaluation functions
│   └── train.py                     # trains all models and saves the best one
├── models/
│   └── predict_freight_model.pkl    # saved best model
├── notebooks/
│   ├── predicting_freight_cost.ipynb
│   ├── invoice_flagging.ipynb
│   └── INFO.TXT
├── docs/                            # README screenshots
├── src/ml_project/
├── pyproject.toml
├── uv.lock
└── README.md
```

## How it works

1. **Load:** `load_vendor_invoice_data` reads the `vendor_invoice` table from SQLite.
2. **Prepare:** the feature is `Dollars` and the target is `Freight`. Data is split 80/20.
3. **Train:** three regressors are trained: Linear Regression, Decision Tree (`max_depth=4`) and Random Forest (`max_depth=5`).
4. **Evaluate:** each model is scored with MAE, RMSE and R² on the test set.
5. **Select and save:** the model with the lowest MAE is saved to `models/predict_freight_model.pkl` and used by the app.

## Getting started

### 1. Clone

```bash
git clone https://github.com/aMIT-sHAHARE/freight_cost_prediction.git
cd freight_cost_prediction
```

### 2. Install dependencies

With [uv](https://docs.astral.sh/uv/):

```bash
uv sync
```

Or with pip:

```bash
python -m venv .venv
# Windows
.venv\Scripts\activate
# macOS / Linux
source .venv/bin/activate

pip install streamlit pandas numpy scikit-learn joblib
```

### 3. Train the model (optional if `models/predict_freight_model.pkl` already exists)

Update `db_path` in `freight_cost_prediction/train.py` to point to your database, then run:

```bash
uv run python freight_cost_prediction/train.py
```

You can also train from inside the app on the **Train and compare** page.

### 4. Run the app

```bash
uv run streamlit run freight_cost_prediction/app.py
```

Then open the local URL shown in the terminal (usually http://localhost:8501).

## Batch CSV format

```csv
Dollars
1200.00
5400.50
18250.00
```

The column name `Dollars` is matched case-insensitively. Any extra columns are kept in the output, and a `Predicted_Freight` column is added.

## Notes and limitations

- The model uses a single feature (`Dollars`), so it captures the overall relationship between invoice size and freight but not vendor, distance or shipping method.
- The `.pkl` file depends on the scikit-learn version it was created with. If loading fails on another machine, retrain with `train.py`.
- Predictions are estimates and should support, not replace, actual freight quotes.

## Roadmap

- Add more features (vendor, quantity, shipping region) and compare against the baseline.
- Hyperparameter tuning and cross-validation.
- Invoice flagging for unusual freight charges (see `notebooks/invoice_flagging.ipynb`).
- Deploy on Streamlit Community Cloud.

## Author

**Amit Shahare**
MCA student, aspiring Data Analyst

- GitHub: [aMIT-sHAHARE](https://github.com/aMIT-sHAHARE)
- LinkedIn: [Amit Shahare](https://www.linkedin.com/in/amit-shahare-9b1450301/)

If you found this project useful, consider giving it a star.

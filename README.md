# Tamil Nadu Fiscal Forecasting

A Streamlit app and notebook that forecast Tamil Nadu's monthly state finances 1 to 12 months ahead.

> **Synthetic data, not for official use.** This project is not affiliated with or endorsed by the Government of Tamil Nadu. The monthly values are not official records.

## What it forecasts

- Revenue receipts
- Own tax revenue
- Revenue expenditure

All amounts are in Rs crore. The fiscal year runs April to March.

## Features

- Target and forecast horizon selectors
- History and forecast chart with 80% and 95% intervals
- Forecast table with CSV download
- Totals by fiscal year
- Backtest scores for every model
- Upload of your own CSV with the same columns

## Data

`tn_fiscal_synthetic_monthly.csv` has 120 monthly rows, April 2015 to March 2025.

- **Annual totals** follow figures published by the Comptroller and Auditor General of India (CAG).
- **Monthly values** are synthetic. Some are shaped on published monthly accounts and the rest are simulated.

## Models and results

Six methods are compared: seasonal naive, seasonal naive with growth, Exponential Smoothing, SARIMAX, Ridge and LightGBM.

Each was tested by forecasting 2022-23, 2023-24 and 2024-25 using only earlier data. MAPE is the average percentage error, so lower is better.

| Target | Chosen model | MAPE | Best baseline MAPE |
|---|---|---|---|
| Own tax revenue | SARIMAX | 8.9% | 12.5% |
| Revenue receipts | Exponential Smoothing | 13.1% | 15.6% |
| Revenue expenditure | SARIMAX | 13.9% | 15.5% |

### Limitations

- The same three years were used to pick and score the models, so the scores are somewhat optimistic.
- In 2024-25, the chosen models for revenue receipts and expenditure did worse than the simple seasonal naive method.
- The dataset is small and the forecast intervals are wide.
- Good results on synthetic data do not show that the models will work on real accounts.

## Project structure

```
.
├── app.py                              # Streamlit app
├── forecast_utils.py                   # Data checks, models and backtest
├── forecast_model.ipynb                # Analysis and training notebook
├── tn_fiscal_synthetic_monthly.csv     # Dataset
├── models/
│   └── bundle.joblib                   # Saved models and results
├── requirements.txt                    # Python packages
├── packages.txt                        # System package for LightGBM
└── README.md
```

## Run locally

Use Python 3.13, or regenerate the files with the notebook on your own version.

```bash
git clone https://github.com/YOUR-USERNAME/YOUR-REPOSITORY.git
cd YOUR-REPOSITORY
pip install -r requirements.txt
streamlit run app.py
```

On a Mac, LightGBM may also need `brew install libomp`.

## Retrain the models

Open `forecast_model.ipynb` in Jupyter or Google Colab and run all cells. It writes a new `tn_forecast_app` folder and zip file. Copy the new files to the repository, but keep this README, as the notebook creates a shorter one.

## Deploy on Streamlit Community Cloud

1. Push this project to GitHub.
2. Sign in at [share.streamlit.io](https://share.streamlit.io) and create an app.
3. Select your repository and branch, and set the main file to `app.py`.
4. In Advanced settings, choose Python 3.13.
5. Deploy.

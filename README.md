# Demand Planner — Enterprise Supply Chain & Forecasting Platform

Production-grade pharmaceutical demand forecasting, inventory optimization (`Safety Stock` & `Reorder Point`), anomaly detection (`IsolationForest`), and AI executive planning platform built with **FastAPI**, **XGBoost**, **scikit-learn**, and **pandas**.

## Key Capabilities

- **Portfolio Overview (`GET /api/overview`)**: Cross-SKU executive triage table showing stockout risk, total forecasted units, average `MAPE`, anomalies, and demand share.
- **Residual-Learning `XGBoost` (`app/forecaster.py`)**: Predicts L1-robust residuals over a smooth `rolling_mean_7` anchor with `TimeSeriesSplit` (5-fold walk-forward CV), avoiding tree trend-extrapolation clipping and outlier overfitting.
- **Zero-Leakage Feature Engineering (`app/features.py`)**: Strictly backward-looking lags (`1/7/14/28`), shifted rolling statistics, and cyclical calendar features (`sin/cos`).
- **Dynamic Inventory Triggers**: Real-time calculation of `Lead Time Demand`, `Safety Stock` ($Z \times \sigma_{\text{error}} \times \sqrt{LT}$), `Reorder Point (ROP)`, `Days of Inventory`, and recommended order quantity.
- **Interactive Canvas Dashboard (`app/static/index.html`)**: Crafted with **unslop** design principles using **100% local fonts** (`Geist`, `Geist Mono`, `Digikala Variable`) — zero external CDN dependencies, interactive hover crosshair, `Forecast / Backtest` views, print-ready PDF report mode, and drag-and-drop CSV Data Lab.
- **AI Planning Analyst (`POST /api/explain`)**: Optional FreeAI (`auto/coding:free`) executive summary and Q&A grounded strictly in live metrics (with deterministic fallback).

## Verified Benchmark (`CG-BIO-101`, 730 days, 5-fold `TimeSeriesSplit`)

| Model | MAE | RMSE | MAPE |
| :--- | :---: | :---: | :---: |
| Baseline (`lag_7` Seasonal Naive) | `29.30` | `57.58` | `6.44%` |
| **Residual `XGBoost` (L1 over `rolling_mean_7`)** | **`24.33`** | **`43.32`** | **`5.38%`** |
| Improvement vs Baseline | **`+16.96%`** | **`+24.77%`** | **`-1.06 pp`** |

## Run Locally

```powershell
.\.venv\Scripts\python.exe -m uvicorn app.main:app --reload
```

Open `http://127.0.0.1:8000`.

## Run Tests

```powershell
.\.venv\Scripts\python.exe -m pytest -v
```

## Contributing

Contributions are welcome! Please open a pull request from a feature branch and ensure tests pass before merging:

```powershell
.\.venv\Scripts\python.exe -m pytest -v
```

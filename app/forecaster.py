"""Time-Series Forecasting (Residual XGBoost vs Baselines), Backtest, Inventory Metrics & Anomaly Detection."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.model_selection import TimeSeriesSplit
from xgboost import XGBRegressor

from app.config import (
    ANOMALY_CONTAMINATION,
    DEFAULT_HORIZON_DAYS,
    MIN_TRAINING_ROWS,
    N_CV_SPLITS,
    RANDOM_SEED,
)
from app.features import FEATURE_COLUMNS, build_next_step_feature_row, build_supervised_features

_SERVICE_LEVEL_Z: dict[float, float] = {
    0.90: 1.282,
    0.95: 1.645,
    0.98: 2.054,
    0.99: 2.326,
}


def _compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    mae = float(mean_absolute_error(y_true, y_pred))
    rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    safe_denom = np.where(np.abs(y_true) < 1e-6, 1.0, np.abs(y_true))
    mape = float(np.mean(np.abs((y_true - y_pred) / safe_denom)) * 100.0)
    bias = float(np.mean(y_true - y_pred))
    return {
        "mae": round(mae, 2),
        "rmse": round(rmse, 2),
        "mape_pct": round(mape, 2),
        "bias": round(bias, 2),
    }


def _build_xgb_model(n_estimators: int = 140) -> XGBRegressor:
    return XGBRegressor(
        n_estimators=n_estimators,
        max_depth=3,
        min_child_weight=8,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        reg_lambda=5.0,
        objective="reg:absoluteerror",
        random_state=RANDOM_SEED,
        n_jobs=1,
    )


def _nearest_z(service_level: float) -> tuple[float, float]:
    clamped = min(_SERVICE_LEVEL_Z.keys(), key=lambda lvl: abs(lvl - service_level))
    return clamped, _SERVICE_LEVEL_Z[clamped]


def detect_anomalies(df: pd.DataFrame, target_col: str = "demand") -> list[dict[str, Any]]:
    """Detect sudden spikes or drops using IsolationForest over demand & local residual."""
    work = df.copy()
    work["date"] = pd.to_datetime(work["date"])
    work = work.sort_values("date").reset_index(drop=True)

    rolling_med = work[target_col].rolling(window=7, center=True, min_periods=3).median()
    residual = (work[target_col] - rolling_med).fillna(0.0)
    features = np.column_stack(
        [
            work[target_col].to_numpy(dtype=float),
            residual.to_numpy(dtype=float),
        ]
    )

    iso = IsolationForest(
        contamination=ANOMALY_CONTAMINATION,
        random_state=RANDOM_SEED,
    )
    preds = iso.fit_predict(features)
    scores = iso.decision_function(features)

    anomalies: list[dict[str, Any]] = []
    for i, label in enumerate(preds):
        if label == -1:
            expected = float(rolling_med.iloc[i])
            actual = float(work[target_col].iloc[i])
            delta_pct = round(((actual - expected) / max(expected, 1.0)) * 100.0, 1)
            anomalies.append(
                {
                    "date": work["date"].iloc[i].strftime("%Y-%m-%d"),
                    "actual": round(actual, 1),
                    "expected": round(expected, 1),
                    "delta_pct": delta_pct,
                    "kind": "spike" if actual > expected else "drop",
                    "score": round(float(scores[i]), 4),
                }
            )
    return anomalies


def run_forecast_pipeline(
    product_df: pd.DataFrame,
    horizon: int = DEFAULT_HORIZON_DAYS,
    product_id: str = "CUSTOM",
    product_name: str = "سری زمانی",
    lead_time_days: int = 14,
    service_level: float = 0.95,
    on_hand_stock: float | None = None,
) -> dict[str, Any]:
    """Validate Residual XGBoost vs Baselines, compute backtest, inventory triggers, and anomalies."""
    if "date" not in product_df.columns or "demand" not in product_df.columns:
        raise ValueError("Dataset must contain 'date' and 'demand' columns.")

    raw = product_df[["date", "demand"]].copy()
    raw["date"] = pd.to_datetime(raw["date"])
    raw["demand"] = pd.to_numeric(raw["demand"], errors="coerce")
    raw = raw.dropna(subset=["date", "demand"]).sort_values("date").reset_index(drop=True)
    raw = raw.groupby("date", as_index=False)["demand"].sum()

    if len(raw) < MIN_TRAINING_ROWS:
        raise ValueError(f"At least {MIN_TRAINING_ROWS} daily records are required (got {len(raw)}).")

    supervised = build_supervised_features(raw, target_col="demand")
    X = supervised[list(FEATURE_COLUMNS)]
    y = supervised["demand"].to_numpy(dtype=float)
    sup_dates = supervised["date"].dt.strftime("%Y-%m-%d").tolist()

    n_splits = min(N_CV_SPLITS, max(2, len(supervised) // 40))
    tscv = TimeSeriesSplit(n_splits=n_splits)

    base_lag7_pred: list[np.ndarray] = []
    base_rm7_pred: list[np.ndarray] = []
    xgb_y_true: list[np.ndarray] = []
    xgb_y_pred: list[np.ndarray] = []
    bt_dates: list[str] = []

    for train_idx, test_idx in tscv.split(X):
        X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
        y_train, y_test = y[train_idx], y[test_idx]

        train_anchor = X_train["rolling_mean_7"].to_numpy(dtype=float)
        test_anchor = X_test["rolling_mean_7"].to_numpy(dtype=float)
        test_lag7 = X_test["lag_7"].to_numpy(dtype=float)

        base_lag7_pred.append(test_lag7)
        base_rm7_pred.append(test_anchor)

        model = _build_xgb_model(n_estimators=120)
        model.fit(X_train, y_train - train_anchor)
        preds = np.maximum(test_anchor + model.predict(X_test), 0.0)

        xgb_y_true.append(y_test)
        xgb_y_pred.append(preds)
        bt_dates.extend(sup_dates[i] for i in test_idx)

    all_true = np.concatenate(xgb_y_true)
    all_xgb = np.concatenate(xgb_y_pred)
    all_lag7 = np.concatenate(base_lag7_pred)
    all_rm7 = np.concatenate(base_rm7_pred)

    baseline_metrics = _compute_metrics(all_true, all_lag7)
    rolling_metrics = _compute_metrics(all_true, all_rm7)
    xgb_metrics = _compute_metrics(all_true, all_xgb)

    improvement_mae_pct = 0.0
    if baseline_metrics["mae"] > 0:
        improvement_mae_pct = round(
            ((baseline_metrics["mae"] - xgb_metrics["mae"]) / baseline_metrics["mae"]) * 100.0,
            2,
        )

    residual_std = float(np.std(all_true - all_xgb))

    # Build backtest array (last 90 out-of-fold points)
    backtest_points = [
        {
            "date": bt_dates[i],
            "actual": round(float(all_true[i]), 1),
            "xgboost": round(float(all_xgb[i]), 1),
            "baseline": round(float(all_lag7[i]), 1),
        }
        for i in range(max(0, len(bt_dates) - 90), len(bt_dates))
    ]

    # Fit final model on full supervised history for recursive future forecast
    final_model = _build_xgb_model(n_estimators=140)
    final_model.fit(X, y - X["rolling_mean_7"].to_numpy(dtype=float))

    history_vals = raw["demand"].astype(float).tolist()
    last_date = raw["date"].iloc[-1]
    base_time_idx = len(raw)

    safe_horizon = max(7, min(int(horizon), 90))
    safe_lead_time = max(1, min(int(lead_time_days), 60))
    lvl_key, z_score = _nearest_z(float(service_level))

    forecast_points: list[dict[str, Any]] = []
    for step in range(1, max(safe_horizon, safe_lead_time) + 1):
        target_date = last_date + pd.Timedelta(days=step)
        row_df = build_next_step_feature_row(
            history_values=history_vals,
            target_date=target_date,
            time_index=base_time_idx + step - 1,
        )
        anchor_val = float(row_df["rolling_mean_7"].iloc[0])
        pred = float(max(0.0, anchor_val + final_model.predict(row_df)[0]))
        spread = z_score * residual_std * np.sqrt(1.0 + 0.02 * (step - 1))
        forecast_points.append(
            {
                "date": target_date.strftime("%Y-%m-%d"),
                "predicted": round(pred, 1),
                "lower": round(max(0.0, pred - spread), 1),
                "upper": round(pred + spread, 1),
            }
        )
        history_vals.append(pred)

    # Supply-chain inventory triggers (Safety Stock & Reorder Point)
    lt_slice = [p["predicted"] for p in forecast_points[:safe_lead_time]]
    avg_daily_forecast = float(np.mean(lt_slice))
    lead_time_demand = float(np.sum(lt_slice))
    safety_stock = float(z_score * residual_std * np.sqrt(safe_lead_time))
    reorder_point = lead_time_demand + safety_stock

    effective_stock = (
        float(max(0.0, on_hand_stock))
        if on_hand_stock is not None
        else round(reorder_point * 1.18, 0)
    )
    days_of_inventory = round(effective_stock / max(avg_daily_forecast, 1.0), 1)

    if effective_stock <= safety_stock or days_of_inventory < safe_lead_time:
        stock_status = "risk"
    elif effective_stock <= reorder_point:
        stock_status = "watch"
    else:
        stock_status = "ok"

    inventory = {
        "lead_time_days": safe_lead_time,
        "service_level": lvl_key,
        "z_score": z_score,
        "avg_daily_forecast": round(avg_daily_forecast, 1),
        "lead_time_demand": round(lead_time_demand, 0),
        "safety_stock": round(safety_stock, 0),
        "reorder_point": round(reorder_point, 0),
        "on_hand_stock": round(effective_stock, 0),
        "days_of_inventory": days_of_inventory,
        "recommended_order_qty": round(max(0.0, reorder_point * 1.35 - effective_stock), 0),
        "status": stock_status,
    }

    importances = final_model.feature_importances_
    top_features = sorted(
        (
            {"feature": col, "importance": round(float(imp), 4)}
            for col, imp in zip(FEATURE_COLUMNS, importances)
        ),
        key=lambda item: item["importance"],
        reverse=True,
    )[:6]

    anomalies = detect_anomalies(raw, target_col="demand")
    anomaly_dates = {a["date"] for a in anomalies}

    tail = raw.tail(150)
    history_points = [
        {
            "date": row["date"].strftime("%Y-%m-%d"),
            "demand": round(float(row["demand"]), 1),
            "is_anomaly": row["date"].strftime("%Y-%m-%d") in anomaly_dates,
        }
        for _, row in tail.iterrows()
    ]

    recent_anomaly_count = sum(1 for p in history_points if p["is_anomaly"])

    return {
        "product_id": product_id,
        "product_name": product_name,
        "total_observations": int(len(raw)),
        "horizon_days": safe_horizon,
        "cv_splits": n_splits,
        "metrics": {
            "baseline_seasonal_naive": baseline_metrics,
            "baseline_rolling_mean_7": rolling_metrics,
            "xgboost": xgb_metrics,
            "mae_improvement_pct": improvement_mae_pct,
        },
        "inventory": inventory,
        "top_features": top_features,
        "history": history_points,
        "forecast": forecast_points[:safe_horizon],
        "backtest": backtest_points,
        "anomalies": anomalies,
        "recent_anomaly_count": recent_anomaly_count,
    }

"""Leakage-free time-series feature engineering for lag, rolling, and calendar features."""

from __future__ import annotations

import numpy as np
import pandas as pd

FEATURE_COLUMNS: tuple[str, ...] = (
    "lag_1",
    "lag_7",
    "lag_14",
    "lag_28",
    "rolling_mean_7",
    "rolling_std_7",
    "rolling_mean_14",
    "rolling_mean_28",
    "dayofweek",
    "is_weekend_ir",
    "day",
    "month",
    "dow_sin",
    "dow_cos",
    "doy_sin",
    "doy_cos",
    "time_index",
)


def _calendar_features(dt_series: pd.Series, time_indices: np.ndarray) -> dict[str, np.ndarray]:
    dow = dt_series.dt.day_of_week.to_numpy(dtype=float)
    doy = dt_series.dt.day_of_year.to_numpy(dtype=float)
    return {
        "dayofweek": dow,
        "is_weekend_ir": np.isin(dow, [3.0, 4.0]).astype(float),
        "day": dt_series.dt.day.to_numpy(dtype=float),
        "month": dt_series.dt.month.to_numpy(dtype=float),
        "dow_sin": np.sin(2.0 * np.pi * dow / 7.0),
        "dow_cos": np.cos(2.0 * np.pi * dow / 7.0),
        "doy_sin": np.sin(2.0 * np.pi * doy / 365.25),
        "doy_cos": np.cos(2.0 * np.pi * doy / 365.25),
        "time_index": time_indices.astype(float),
    }


def build_supervised_features(df: pd.DataFrame, target_col: str = "demand") -> pd.DataFrame:
    """Create strictly backward-looking lag, rolling, and calendar features (zero future leakage).

    All lag and rolling aggregations are computed on `.shift(1)` so row `t` only sees data <= `t-1`.
    """
    work = df.copy()
    work["date"] = pd.to_datetime(work["date"])
    work = work.sort_values("date").reset_index(drop=True)

    shifted = work[target_col].shift(1)
    work["lag_1"] = work[target_col].shift(1)
    work["lag_7"] = work[target_col].shift(7)
    work["lag_14"] = work[target_col].shift(14)
    work["lag_28"] = work[target_col].shift(28)

    work["rolling_mean_7"] = shifted.rolling(window=7, min_periods=7).mean()
    work["rolling_std_7"] = shifted.rolling(window=7, min_periods=7).std().fillna(0.0)
    work["rolling_mean_14"] = shifted.rolling(window=14, min_periods=14).mean()
    work["rolling_mean_28"] = shifted.rolling(window=28, min_periods=28).mean()

    cal = _calendar_features(work["date"], np.arange(len(work)))
    for col, values in cal.items():
        work[col] = values

    return work.dropna(subset=list(FEATURE_COLUMNS)).reset_index(drop=True)


def build_next_step_feature_row(
    history_values: list[float],
    target_date: pd.Timestamp,
    time_index: int,
) -> pd.DataFrame:
    """Build a single feature row for recursive multi-step forecasting from strictly past values."""
    arr = np.asarray(history_values, dtype=float)
    if len(arr) < 28:
        raise ValueError("At least 28 historical observations are required for lag_28 features.")

    dow = float(target_date.day_of_week)
    doy = float(target_date.day_of_year)
    row = {
        "lag_1": float(arr[-1]),
        "lag_7": float(arr[-7]),
        "lag_14": float(arr[-14]),
        "lag_28": float(arr[-28]),
        "rolling_mean_7": float(np.mean(arr[-7:])),
        "rolling_std_7": float(np.std(arr[-7:], ddof=1)),
        "rolling_mean_14": float(np.mean(arr[-14:])),
        "rolling_mean_28": float(np.mean(arr[-28:])),
        "dayofweek": dow,
        "is_weekend_ir": 1.0 if dow in (3.0, 4.0) else 0.0,
        "day": float(target_date.day),
        "month": float(target_date.month),
        "dow_sin": float(np.sin(2.0 * np.pi * dow / 7.0)),
        "dow_cos": float(np.cos(2.0 * np.pi * dow / 7.0)),
        "doy_sin": float(np.sin(2.0 * np.pi * doy / 365.25)),
        "doy_cos": float(np.cos(2.0 * np.pi * doy / 365.25)),
        "time_index": float(time_index),
    }
    return pd.DataFrame([row], columns=list(FEATURE_COLUMNS))

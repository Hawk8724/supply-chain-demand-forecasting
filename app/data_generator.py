"""Synthetic pharmaceutical supply-chain demand dataset generator (730 days)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from app.config import DEFAULT_DATASET_PATH, RANDOM_SEED

SAMPLE_PRODUCTS: list[dict[str, object]] = [
    {
        "product_id": "CG-BIO-101",
        "product_name": "محلول تزریقی زیستی A-101",
        "base_demand": 420.0,
        "trend_per_day": 0.16,
        "weekly_amp": 58.0,
        "yearly_amp": 72.0,
        "noise_std": 22.0,
        "anomalies": [(180, 1.95), (410, 0.35), (615, 2.05)],
    },
    {
        "product_id": "CG-RAW-204",
        "product_name": "ماده اولیه پروتئینی B-204",
        "base_demand": 260.0,
        "trend_per_day": 0.09,
        "weekly_amp": 35.0,
        "yearly_amp": 48.0,
        "noise_std": 14.0,
        "anomalies": [(240, 1.85), (520, 0.40)],
    },
    {
        "product_id": "CG-VIAL-309",
        "product_name": "ویال بسته‌بندی استریل V-309",
        "base_demand": 950.0,
        "trend_per_day": 0.30,
        "weekly_amp": 120.0,
        "yearly_amp": 110.0,
        "noise_std": 45.0,
        "anomalies": [(120, 0.38), (360, 1.90), (670, 1.80)],
    },
]


def generate_pharma_demand_df(
    days: int = 730,
    seed: int = RANDOM_SEED,
    end_date: str = "2026-12-25",
) -> pd.DataFrame:
    """Create a realistic multi-product daily demand DataFrame with seasonality & anomalies."""
    rng = np.random.default_rng(seed)
    dates = pd.date_range(end=end_date, periods=days, freq="D")
    t = np.arange(days, dtype=float)

    frames: list[pd.DataFrame] = []
    for prod in SAMPLE_PRODUCTS:
        base = float(prod["base_demand"])
        trend = float(prod["trend_per_day"]) * t
        weekly = float(prod["weekly_amp"]) * np.sin(2.0 * np.pi * dates.day_of_week.to_numpy(dtype=float) / 7.0)
        # Weekend dip (Thu/Fri in Iran calendar)
        weekend_factor = np.where(dates.day_of_week.isin([3, 4]), -0.14 * base, 0.0)
        yearly = float(prod["yearly_amp"]) * np.sin(2.0 * np.pi * t / 365.25)
        noise = rng.normal(0.0, float(prod["noise_std"]), size=days)

        demand = np.asarray(base + trend + weekly + weekend_factor + yearly + noise, dtype=float)
        demand = np.maximum(demand, 20.0).copy()

        for idx, mult in prod["anomalies"]:  # type: ignore[union-attr]
            if 0 <= idx < days:
                demand[idx] = demand[idx] * mult

        frames.append(
            pd.DataFrame(
                {
                    "date": dates.strftime("%Y-%m-%d"),
                    "product_id": str(prod["product_id"]),
                    "product_name": str(prod["product_name"]),
                    "demand": np.round(demand, 1),
                }
            )
        )

    return pd.concat(frames, ignore_index=True)


def ensure_demo_dataset(path: Path | None = None, force: bool = False) -> Path:
    """Generate and persist the demo CSV dataset if missing."""
    target = Path(path) if path is not None else DEFAULT_DATASET_PATH
    target.parent.mkdir(parents=True, exist_ok=True)
    if force or not target.is_file():
        df = generate_pharma_demand_df()
        df.to_csv(target, index=False, encoding="utf-8")
    return target

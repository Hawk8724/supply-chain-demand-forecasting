"""FastAPI service exposing portfolio overview, forecasting, backtest, inventory triggers, AI analyst, and CSV lab."""

from __future__ import annotations

import io
from contextlib import asynccontextmanager
from typing import Any

import pandas as pd
from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import FileResponse, PlainTextResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from app.ai_analyst import explain_forecast
from app.config import DEFAULT_DATASET_PATH, DEFAULT_HORIZON_DAYS, STATIC_DIR, get_llm_config
from app.data_generator import ensure_demo_dataset
from app.forecaster import run_forecast_pipeline

_FORECAST_CACHE: dict[tuple[Any, ...], dict[str, Any]] = {}


@asynccontextmanager
async def lifespan(_app: FastAPI):
    ensure_demo_dataset()
    yield


app = FastAPI(title="Demand Planner — Enterprise Forecasting Platform", lifespan=lifespan)
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


class CsvUploadRequest(BaseModel):
    """JSON CSV upload (avoids python-multipart dependency)."""

    filename: str = Field(default="custom.csv", max_length=120)
    content: str = Field(..., min_length=10, max_length=500000)
    horizon: int = Field(default=DEFAULT_HORIZON_DAYS, ge=7, le=90)
    lead_time_days: int = Field(default=14, ge=1, le=60)
    service_level: float = Field(default=0.95, ge=0.80, le=0.99)
    on_hand_stock: float | None = Field(default=None, ge=0)


class ExplainRequest(BaseModel):
    """Request payload for the AI supply-chain analyst endpoint."""

    product_id: str = Field(default="CG-BIO-101")
    horizon: int = Field(default=DEFAULT_HORIZON_DAYS, ge=7, le=90)
    lead_time_days: int = Field(default=14, ge=1, le=60)
    service_level: float = Field(default=0.95, ge=0.80, le=0.99)
    on_hand_stock: float | None = Field(default=None, ge=0)
    question: str = Field(default="", max_length=500)
    csv_filename: str | None = Field(default=None, max_length=120)
    csv_content: str | None = Field(default=None, max_length=500000)


def _load_demo_df() -> tuple[pd.DataFrame, float]:
    path = ensure_demo_dataset(DEFAULT_DATASET_PATH)
    mtime = path.stat().st_mtime
    return pd.read_csv(path), mtime


def _cached_sku_forecast(
    product_id: str,
    horizon: int,
    lead_time_days: int,
    service_level: float,
    on_hand_stock: float | None,
) -> dict[str, Any]:
    df, mtime = _load_demo_df()
    stock_key = None if on_hand_stock is None else round(float(on_hand_stock), 1)
    cache_key = (mtime, product_id, int(horizon), int(lead_time_days), round(float(service_level), 2), stock_key)
    if cache_key in _FORECAST_CACHE:
        return _FORECAST_CACHE[cache_key]

    subset = df[df["product_id"] == product_id]
    if subset.empty:
        raise HTTPException(status_code=404, detail=f"Product '{product_id}' not found.")

    res = run_forecast_pipeline(
        subset,
        horizon=horizon,
        product_id=product_id,
        product_name=str(subset["product_name"].iloc[0]),
        lead_time_days=lead_time_days,
        service_level=service_level,
        on_hand_stock=on_hand_stock,
    )
    if len(_FORECAST_CACHE) > 64:
        _FORECAST_CACHE.clear()
    _FORECAST_CACHE[cache_key] = res
    return res


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok", "ai_provider": get_llm_config()["active_provider"]}


@app.get("/api/products")
def list_products() -> dict[str, list[dict[str, object]]]:
    df, _ = _load_demo_df()
    rows: list[dict[str, object]] = []
    for pid, group in df.groupby("product_id", sort=False):
        latest = float(group["demand"].tail(7).mean())
        rows.append(
            {
                "product_id": str(pid),
                "product_name": str(group["product_name"].iloc[0]),
                "avg_7d": round(latest, 1),
            }
        )
    return {"products": rows}


@app.get("/api/overview")
def get_overview(
    horizon: int = Query(default=DEFAULT_HORIZON_DAYS, ge=7, le=90),
    lead_time_days: int = Query(default=14, ge=1, le=60),
    service_level: float = Query(default=0.95, ge=0.80, le=0.99),
) -> dict[str, Any]:
    """Portfolio-wide executive overview across all demo SKUs."""
    df, _ = _load_demo_df()
    sku_ids = list(dict.fromkeys(df["product_id"].astype(str).tolist()))

    items: list[dict[str, Any]] = []
    total_forecast_units = 0.0
    total_recommended_order = 0.0
    total_anomalies = 0
    mape_values: list[float] = []
    status_counts = {"ok": 0, "watch": 0, "risk": 0}

    for pid in sku_ids:
        fc = _cached_sku_forecast(pid, horizon, lead_time_days, service_level, None)
        inv = fc["inventory"]
        xgb = fc["metrics"]["xgboost"]
        fc_sum = round(sum(p["predicted"] for p in fc["forecast"]), 0)

        total_forecast_units += fc_sum
        total_recommended_order += float(inv["recommended_order_qty"])
        total_anomalies += int(fc["recent_anomaly_count"])
        mape_values.append(float(xgb["mape_pct"]))
        status_counts[inv["status"]] = status_counts.get(inv["status"], 0) + 1

        items.append(
            {
                "product_id": pid,
                "product_name": fc["product_name"],
                "forecast_total": fc_sum,
                "avg_daily_forecast": inv["avg_daily_forecast"],
                "on_hand_stock": inv["on_hand_stock"],
                "safety_stock": inv["safety_stock"],
                "reorder_point": inv["reorder_point"],
                "days_of_inventory": inv["days_of_inventory"],
                "recommended_order_qty": inv["recommended_order_qty"],
                "status": inv["status"],
                "mae": xgb["mae"],
                "mape_pct": xgb["mape_pct"],
                "mae_improvement_pct": fc["metrics"]["mae_improvement_pct"],
                "recent_anomalies": fc["recent_anomaly_count"],
            }
        )

    avg_mape = round(sum(mape_values) / max(1, len(mape_values)), 2)
    return {
        "horizon_days": horizon,
        "lead_time_days": lead_time_days,
        "service_level": service_level,
        "total_skus": len(items),
        "total_forecast_units": round(total_forecast_units, 0),
        "total_recommended_order": round(total_recommended_order, 0),
        "avg_mape_pct": avg_mape,
        "total_recent_anomalies": total_anomalies,
        "status_counts": status_counts,
        "items": items,
    }


@app.get("/api/template.csv", response_class=PlainTextResponse)
def download_template_csv() -> PlainTextResponse:
    """Download a clean CSV template (90 rows of CG-BIO-101) for custom testing."""
    df, _ = _load_demo_df()
    sample = df[df["product_id"] == "CG-BIO-101"][["date", "demand"]].tail(120)
    return PlainTextResponse(
        content=sample.to_csv(index=False),
        media_type="text/csv",
        headers={"Content-Disposition": 'attachment; filename="demand_template.csv"'},
    )


@app.get("/api/forecast")
def get_forecast(
    product_id: str = Query(default="CG-BIO-101"),
    horizon: int = Query(default=DEFAULT_HORIZON_DAYS, ge=7, le=90),
    lead_time_days: int = Query(default=14, ge=1, le=60),
    service_level: float = Query(default=0.95, ge=0.80, le=0.99),
    on_hand_stock: float | None = Query(default=None, ge=0),
) -> dict[str, Any]:
    return _cached_sku_forecast(product_id, horizon, lead_time_days, service_level, on_hand_stock)


@app.post("/api/forecast/upload")
def upload_and_forecast(payload: CsvUploadRequest) -> dict[str, Any]:
    try:
        df = pd.read_csv(io.StringIO(payload.content))
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Invalid CSV: {exc}") from exc

    try:
        return run_forecast_pipeline(
            df,
            horizon=payload.horizon,
            product_id="CSV",
            product_name=payload.filename,
            lead_time_days=payload.lead_time_days,
            service_level=payload.service_level,
            on_hand_stock=payload.on_hand_stock,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/api/explain")
async def explain_current_forecast(payload: ExplainRequest) -> dict[str, str]:
    try:
        if payload.csv_content:
            df = pd.read_csv(io.StringIO(payload.csv_content))
            fc = run_forecast_pipeline(
                df,
                horizon=payload.horizon,
                product_id="CSV",
                product_name=payload.csv_filename or "custom.csv",
                lead_time_days=payload.lead_time_days,
                service_level=payload.service_level,
                on_hand_stock=payload.on_hand_stock,
            )
        else:
            fc = _cached_sku_forecast(
                payload.product_id,
                payload.horizon,
                payload.lead_time_days,
                payload.service_level,
                payload.on_hand_stock,
            )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    return await explain_forecast(fc, question=payload.question)


@app.get("/")
def index() -> FileResponse:
    return FileResponse(STATIC_DIR / "index.html")

"""Automated pytest suite for data generation, zero-leakage features, XGBoost CV, anomaly detection & API."""

from __future__ import annotations

import pandas as pd
from fastapi.testclient import TestClient

from app.data_generator import generate_pharma_demand_df
from app.features import FEATURE_COLUMNS, build_supervised_features
from app.forecaster import run_forecast_pipeline
from app.main import app


def test_data_generator_creates_multi_product_series() -> None:
    df = generate_pharma_demand_df(days=120)
    assert {"date", "product_id", "product_name", "demand"}.issubset(df.columns)
    assert df["product_id"].nunique() == 3
    assert len(df) == 360
    assert (df["demand"] > 0).all()


def test_features_have_no_future_leakage() -> None:
    df = generate_pharma_demand_df(days=90)
    prod = df[df["product_id"] == "CG-BIO-101"].reset_index(drop=True)
    feat = build_supervised_features(prod)
    assert set(FEATURE_COLUMNS).issubset(feat.columns)
    # Changing the very last target value must NOT affect lag_1 / rolling_mean_7 on that same row
    prod_mod = prod.copy()
    prod_mod.loc[prod_mod.index[-1], "demand"] = 999999.0
    feat_mod = build_supervised_features(prod_mod)
    assert feat.iloc[-1]["lag_1"] == feat_mod.iloc[-1]["lag_1"]
    assert feat.iloc[-1]["rolling_mean_7"] == feat_mod.iloc[-1]["rolling_mean_7"]


def test_xgboost_beats_baseline_and_detects_anomalies() -> None:
    df = generate_pharma_demand_df(days=730)
    prod = df[df["product_id"] == "CG-BIO-101"]
    res = run_forecast_pipeline(prod, horizon=30, product_id="CG-BIO-101", product_name="Bio A-101")
    assert res["horizon_days"] == 30
    assert len(res["forecast"]) == 30
    assert res["metrics"]["xgboost"]["mae"] < res["metrics"]["baseline_seasonal_naive"]["mae"]
    assert res["metrics"]["mae_improvement_pct"] > 0
    assert len(res["anomalies"]) >= 2
    assert len(res["top_features"]) == 6
    assert len(res["backtest"]) >= 30
    assert res["inventory"]["safety_stock"] > 0
    assert res["inventory"]["reorder_point"] > res["inventory"]["safety_stock"]
    assert res["inventory"]["status"] in {"ok", "watch", "risk"}
    assert "bias" in res["metrics"]["xgboost"]
    assert "baseline_rolling_mean_7" in res["metrics"]


def test_api_endpoints_and_csv_upload() -> None:
    with TestClient(app) as client:
        assert client.get("/health").status_code == 200
        assert "Demand Planner" in client.get("/").text

        products = client.get("/api/products").json()["products"]
        assert len(products) == 3

        fc = client.get("/api/forecast?product_id=CG-BIO-101&horizon=14&lead_time_days=10&service_level=0.99&on_hand_stock=500")
        assert fc.status_code == 200
        payload = fc.json()
        assert len(payload["forecast"]) == 14
        assert payload["inventory"]["service_level"] == 0.99
        assert payload["inventory"]["lead_time_days"] == 10
        assert payload["inventory"]["status"] == "risk"

        df = generate_pharma_demand_df(days=120)
        csv_text = df[df["product_id"] == "CG-RAW-204"][["date", "demand"]].to_csv(index=False)
        up = client.post("/api/forecast/upload", json={"filename": "custom.csv", "content": csv_text, "horizon": 7})
        assert up.status_code == 200
        assert len(up.json()["forecast"]) == 7

        bad = client.post("/api/forecast/upload", json={"filename": "bad.csv", "content": "a,b\n1,2\n3,4\n5,6"})
        assert bad.status_code == 400

        # Verify local Persian & English fonts are served cleanly
        assert client.get("/static/fonts/digikala-variable.woff2").status_code == 200
        assert client.get("/static/fonts/geist-latin.woff2").status_code == 200
        assert client.get("/static/fonts/geist-mono-latin.woff2").status_code == 200

        # Verify on_hand_stock=0 triggers risk status cleanly
        zero = client.get("/api/forecast?product_id=CG-BIO-101&horizon=7&on_hand_stock=0")
        assert zero.status_code == 200
        assert zero.json()["inventory"]["status"] == "risk"

        # Verify portfolio overview and sample CSV template endpoints
        ov = client.get("/api/overview?horizon=30&lead_time_days=14&service_level=0.95")
        assert ov.status_code == 200
        ov_data = ov.json()
        assert ov_data["total_skus"] == 3
        assert len(ov_data["items"]) == 3
        assert ov_data["total_forecast_units"] > 0

        tpl = client.get("/api/template.csv")
        assert tpl.status_code == 200
        assert "date,demand" in tpl.text


def test_explain_endpoint_deterministic_fallback(monkeypatch) -> None:
    from app import ai_analyst

    async def fake_none(system_prompt: str, user_prompt: str):
        return None

    monkeypatch.setattr(ai_analyst, "call_freeai", fake_none)
    with TestClient(app) as client:
        res = client.post(
            "/api/explain",
            json={"product_id": "CG-BIO-101", "horizon": 14, "on_hand_stock": 500},
        )
    assert res.status_code == 200
    body = res.json()
    assert body["provider"] == "deterministic"
    assert "MAE" in body["analysis"]

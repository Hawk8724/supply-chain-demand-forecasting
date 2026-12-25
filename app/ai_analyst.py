"""AI Supply-Chain Analyst powered by FreeAI (with deterministic Persian fallback)."""

from __future__ import annotations

from typing import Any

import httpx

from app.config import get_llm_config


def _deterministic_brief(forecast_data: dict[str, Any]) -> str:
    inv = forecast_data.get("inventory") or {}
    metrics = forecast_data.get("metrics") or {}
    xgb = metrics.get("xgboost") or {}
    imp = metrics.get("mae_improvement_pct", 0.0)
    status = inv.get("status", "ok")
    status_fa = {
        "risk": "ریسک کمبود موجودی (نیاز به سفارش فوری)",
        "watch": "نزدیک به نقطه سفارش",
        "ok": "موجودی در محدوده امن",
    }.get(status, "پایدار")

    rec = float(inv.get("recommended_order_qty", 0.0))
    order_line = (
        f"پیشنهاد سفارش: {rec:,.0f} واحد برای بازگشت به حاشیه امن بالای ROP."
        if rec > 0
        else "در حال حاضر نیاز به ثبت سفارش فوری وجود ندارد."
    )
    return (
        f"• وضعیت انبار {forecast_data.get('product_name', '')}: {status_fa} "
        f"(پوشش {inv.get('days_of_inventory', 0)} روز در برابر زمان تأمین {inv.get('lead_time_days', 0)} روز).\n"
        f"• دقت مدل XGBoost: خطای MAE برابر {xgb.get('mae', 0)} "
        f"({imp:+.1f}% نسبت به مدل پایه Seasonal Naive) و MAPE برابر {xgb.get('mape_pct', 0)}%.\n"
        f"• {order_line}\n"
        f"• تعداد ناهنجاری‌های ثبت‌شده در ۱۵۰ روز اخیر: {forecast_data.get('recent_anomaly_count', 0)} مورد."
    )


async def call_freeai(system_prompt: str, user_prompt: str) -> str | None:
    """Call FreeAI OpenAI-compatible chat completions endpoint via httpx."""
    cfg = get_llm_config()
    if cfg["active_provider"] != "freeai":
        return None

    url = f"{cfg['base_url'].rstrip('/')}/chat/completions"
    headers = {
        "Content-Type": "application/json",
        "Authorization": f"Bearer {cfg['api_key']}",
    }
    payload = {
        "model": cfg["model"],
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        "temperature": 0.25,
    }
    async with httpx.AsyncClient(timeout=25.0) as client:
        for _ in range(2):
            try:
                resp = await client.post(url, headers=headers, json=payload)
                resp.raise_for_status()
                choices = resp.json().get("choices") or []
                if choices:
                    content = ((choices[0].get("message") or {}).get("content") or "").strip()
                    if content:
                        return content
            except Exception:
                continue
    return None


async def explain_forecast(
    forecast_data: dict[str, Any],
    question: str = "",
) -> dict[str, str]:
    """Generate a concise executive Persian explanation grounded strictly in forecast metrics."""
    inv = forecast_data.get("inventory") or {}
    metrics = forecast_data.get("metrics") or {}
    top_feats = [f["feature"] for f in (forecast_data.get("top_features") or [])[:4]]
    recent_anoms = (forecast_data.get("anomalies") or [])[-3:]

    context = (
        f"Product: {forecast_data.get('product_name')} ({forecast_data.get('product_id')})\n"
        f"XGBoost: MAE={metrics.get('xgboost', {}).get('mae')}, RMSE={metrics.get('xgboost', {}).get('rmse')}, "
        f"MAPE={metrics.get('xgboost', {}).get('mape_pct')}%, Bias={metrics.get('xgboost', {}).get('bias')}\n"
        f"Baseline (lag_7): MAE={metrics.get('baseline_seasonal_naive', {}).get('mae')}, "
        f"MAE Improvement vs Baseline: {metrics.get('mae_improvement_pct')}%\n"
        f"Inventory: status={inv.get('status')}, on_hand={inv.get('on_hand_stock')}, "
        f"safety_stock={inv.get('safety_stock')}, lead_time_demand={inv.get('lead_time_demand')}, "
        f"reorder_point={inv.get('reorder_point')}, days_of_inventory={inv.get('days_of_inventory')}, "
        f"lead_time_days={inv.get('lead_time_days')}, service_level={inv.get('service_level')}, "
        f"recommended_order_qty={inv.get('recommended_order_qty')}\n"
        f"Top features: {top_feats}\n"
        f"Recent anomalies: {recent_anoms}"
    )

    user_msg = (
        f"User question: {question.strip()}\n\nData:\n{context}"
        if question.strip()
        else f"Provide a crisp 3-bullet executive planning brief in Persian (plain text, no markdown bold/stars):\n{context}"
    )

    ai_text = await call_freeai(
        system_prompt=(
            "You are a senior pharmaceutical supply-chain planning analyst. "
            "Respond strictly in concise Persian using ONLY the supplied numbers. "
            "Do not use markdown symbols (** or #) or exclamation marks."
        ),
        user_prompt=user_msg,
    )
    if ai_text:
        return {"provider": "freeai", "analysis": ai_text}
    return {"provider": "deterministic", "analysis": _deterministic_brief(forecast_data)}

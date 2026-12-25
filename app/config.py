"""Centralized configuration paths, forecasting defaults, and lightweight .env loader."""

from __future__ import annotations

import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
DEFAULT_DATASET_PATH = DATA_DIR / "pharma_demand.csv"
STATIC_DIR = Path(__file__).resolve().parent / "static"

DEFAULT_HORIZON_DAYS = 30
MIN_TRAINING_ROWS = 45
N_CV_SPLITS = 5
ANOMALY_CONTAMINATION = 0.025
RANDOM_SEED = 42


def _load_dotenv(env_path: Path) -> None:
    if not env_path.is_file():
        return
    try:
        for raw_line in env_path.read_text(encoding="utf-8-sig").splitlines():
            line = raw_line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, val = line.split("=", 1)
            key = key.strip()
            val = val.strip().strip('"').strip("'")
            if key and key not in os.environ:
                os.environ[key] = val
    except OSError:
        return


_load_dotenv(PROJECT_ROOT / ".env")


def get_llm_config() -> dict[str, str]:
    """Return active AI provider settings dynamically from environment."""
    provider = os.environ.get("LLM_PROVIDER", "mock").strip().lower()
    api_key = os.environ.get("FREEAI_API_KEY", "").strip()
    base_url = os.environ.get("FREEAI_BASE_URL", "https://www.freeai.com/api/v1").strip()
    model = os.environ.get("FREEAI_MODEL", "auto/coding:free").strip() or "auto/coding:free"
    active = "freeai" if (provider == "freeai" and api_key) else "mock"
    return {
        "active_provider": active,
        "api_key": api_key,
        "base_url": base_url,
        "model": model,
    }

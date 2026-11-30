"""Настройки приложения (можно переопределить переменными окружения или файлом .env)."""
from __future__ import annotations

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def _load_dotenv():
    env = ROOT / ".env"
    if env.exists():
        for line in env.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if line and not line.startswith("#") and "=" in line:
                k, v = line.split("=", 1)
                os.environ.setdefault(k.strip(), v.strip())


_load_dotenv()


def _bool(name: str, default: bool) -> bool:
    return os.getenv(name, str(default)).strip().lower() in {"1", "true", "yes", "on"}


class Settings:
    root = ROOT
    frontend_dir = ROOT / "frontend"
    reports_dir = ROOT / "reports"
    bert_dir = Path(os.getenv("BERT_MODEL_DIR", ROOT / "saved_model"))
    baseline_path = Path(os.getenv("BASELINE_PATH", ROOT / "models" / "baseline" / "tfidf_lr.joblib"))
    demo_data = ROOT / "data" / "demo" / "demo_reviews.csv"

    # auto | bert | baseline
    model_engine = os.getenv("MODEL_ENGINE", "auto").lower()
    max_len = int(os.getenv("MAX_LEN", 128))
    batch_size = int(os.getenv("BATCH_SIZE", 32))
    # если максимальная вероятность ниже порога — показываем «спорный» (лавандовый) бейдж
    uncertain_threshold = float(os.getenv("UNCERTAIN_THRESHOLD", 0.65))

    translate_enabled = _bool("TRANSLATE_ENABLED", True)
    translate_timeout = float(os.getenv("TRANSLATE_TIMEOUT", 10))

    max_csv_rows = int(os.getenv("MAX_CSV_ROWS", 20000))
    max_upload_mb = int(os.getenv("MAX_UPLOAD_MB", 20))
    cors_origins = [o.strip() for o in os.getenv("CORS_ORIGINS", "*").split(",") if o.strip()]


settings = Settings()

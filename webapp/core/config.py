import os
import secrets
from pathlib import Path
from typing import List


BASE_DIR = Path(__file__).resolve().parent.parent
DB_DIR = BASE_DIR / "database"
DB_DIR.mkdir(parents=True, exist_ok=True)
DB_FILE = DB_DIR / "federated_healthcare.db"

_EPHEMERAL_DEV_SECRET = secrets.token_urlsafe(48)


def _parse_cors_origins() -> List[str]:
    raw = os.getenv("CORS_ORIGINS", "").strip()
    if raw:
        origins = [o.strip() for o in raw.split(",") if o.strip() and o.strip() != "*"]
        if origins:
            return origins
    if os.getenv("APP_ENV", "development").strip().lower() == "production":
        return []
    return [
        "http://localhost:5173",
        "http://127.0.0.1:5173",
        "http://localhost:8000",
        "http://127.0.0.1:8000",
    ]


def _resolve_secret_key() -> str:
    env_mode = os.getenv("APP_ENV", "development").strip().lower()
    secret = os.getenv("SECRET_KEY", "").strip()
    if env_mode == "production":
        if not secret or len(secret) < 32:
            raise RuntimeError(
                "SECRET_KEY environment variable must be set to at least 32 characters in production."
            )
        return secret
    return secret if secret else _EPHEMERAL_DEV_SECRET


class Settings:
    APP_NAME: str = "Federated Healthcare AI Platform"
    APP_VERSION: str = "2.0.0"
    APP_ENV: str = os.getenv("APP_ENV", "development").strip().lower()
    DEBUG: bool = os.getenv("DEBUG", "0" if APP_ENV == "production" else "1") == "1"

    SECRET_KEY: str = _resolve_secret_key()
    ALGORITHM: str = "HS256"
    ACCESS_TOKEN_EXPIRE_MINUTES: int = int(os.getenv("ACCESS_TOKEN_EXPIRE_MINUTES", str(60 * 8)))
    WS_TICKET_EXPIRE_SECONDS: int = int(os.getenv("WS_TICKET_EXPIRE_SECONDS", "30"))

    ALLOWED_ORIGINS: List[str] = _parse_cors_origins()

    _db_path = os.getenv("DB_FILE", str(DB_FILE.resolve()))
    _db_path_posix = Path(_db_path).resolve().as_posix()
    if os.name == "nt":
        DATABASE_URL: str = os.getenv("DATABASE_URL", f"sqlite:///{_db_path_posix}")
    else:
        DATABASE_URL: str = os.getenv("DATABASE_URL", f"sqlite:////{_db_path_posix}")

    USE_QUANTIZATION: bool = os.getenv("USE_QUANTIZATION", "1") == "1"
    USE_DP: bool = os.getenv("USE_DP", "0") == "1"
    DP_EPSILON: float = float(os.getenv("DP_EPSILON", "1.0"))
    TOTAL_ROUNDS: int = int(os.getenv("NUM_ROUNDS", "20"))

    ADMIN_USERNAME: str = os.getenv("ADMIN_USERNAME", "admin")
    ADMIN_PASSWORD: str = os.getenv("ADMIN_PASSWORD", "")
    ADMIN_EMAIL: str = os.getenv("ADMIN_EMAIL", "admin@federated.ai")

    FL_SERVER_ADDRESS: str = os.getenv("FL_SERVER_ADDRESS", "localhost:8080")


settings = Settings()

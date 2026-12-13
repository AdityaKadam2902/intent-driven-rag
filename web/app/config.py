from functools import lru_cache
from pydantic import AliasChoices, Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    # --- secrets: required, no fallback values ---
    APP_USERNAME: str
    APP_PASSWORD: str
    SECRET_KEY: str
    WEB_DATABASE_URL: str = Field(
        validation_alias=AliasChoices("WEB_DATABASE_URL", "DATABASE_URL")
    )

    # --- non-sensitive config: safe defaults ---
    APP_BRAND_NAME: str = "VeriPolicy AI"
    SESSION_COOKIE_NAME: str = "veripolicy_session"
    SESSION_MAX_AGE_SECONDS: int = 60 * 60 * 12  # 12 hours
    SESSION_HTTPS_ONLY: bool = False
    SESSION_REVALIDATE: bool = True
    CSRF_ENABLED: bool = True
    APP_ENV: str = "development"
    AUDIT_ADMIN_ACTIONS: bool = True

    # --- login brute-force protection ---
    LOGIN_RATE_LIMIT_ENABLED: bool = True
    LOGIN_MAX_ATTEMPTS: int = 5
    LOGIN_WINDOW_SECONDS: int = 300
    LOGIN_LOCKOUT_SECONDS: int = 300

    UPLOAD_STAGING_DIR: str = "web/data/staging"
    MAX_UPLOAD_SIZE_BYTES: int = 5 * 1024 * 1024  # 5 MB per file

    # --- web Postgres connection pool ---
    WEB_DB_POOL_MAX: int = 10
    WEB_DB_CONNECT_TIMEOUT_SECONDS: int = 5


@lru_cache
def get_settings() -> Settings:
    return Settings()

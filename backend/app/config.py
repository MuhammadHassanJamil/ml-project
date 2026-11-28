"""Application configuration via environment variables."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import List

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    APP_NAME: str = "LandWatch AI"
    APP_ENV: str = "development"
    DEBUG: bool = True
    SECRET_KEY: str = "dev-secret-change-in-production"

    DATABASE_URL: str = "sqlite:///./landwatch_dev.db"

    DEFAULT_STUDY_AREA: str = "lahore_district"
    CITIES_CONFIG_PATH: str = "config/cities.yaml"

    DATA_DIR: str = "data"
    REPORTS_DIR: str = "reports"
    CHECKPOINTS_DIR: str = "ml/checkpoints"

    CHANGE_CONFIDENCE_THRESHOLD: float = 0.65
    CORS_ORIGINS: str = "http://localhost:5173,http://127.0.0.1:5173,http://localhost:3000"

    @property
    def cors_origins_list(self) -> List[str]:
        return [o.strip() for o in self.CORS_ORIGINS.split(",") if o.strip()]

    @property
    def is_postgis(self) -> bool:
        return self.DATABASE_URL.startswith("postgresql")

    def ensure_directories(self) -> None:
        for d in (
            Path(self.DATA_DIR) / "boundaries",
            Path(self.DATA_DIR) / "satellite",
            Path(self.DATA_DIR) / "processed",
            Path(self.DATA_DIR) / "training",
            Path(self.REPORTS_DIR),
            Path(self.CHECKPOINTS_DIR),
        ):
            d.mkdir(parents=True, exist_ok=True)


@lru_cache
def get_settings() -> Settings:
    s = Settings()
    s.ensure_directories()
    return s

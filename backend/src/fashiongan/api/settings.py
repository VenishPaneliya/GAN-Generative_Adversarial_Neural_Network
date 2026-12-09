"""Runtime configuration, read from environment variables prefixed with ``GAN_``."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="GAN_", env_file=".env", extra="ignore", protected_namespaces=("settings_",)
    )

    # Directory holding generator.keras + metadata.json (output of the training CLI).
    model_dir: Path = Path("artifacts")
    # When no trained model exists: serve a randomly initialised generator (handy for UI
    # development) instead of failing at startup. Set to false in production.
    allow_untrained: bool = True
    # Comma-separated list of allowed browser origins. Empty = no CORS headers
    # (the Docker setup serves UI and API from one origin, so none are needed).
    cors_origins: str = "http://localhost:5173,http://127.0.0.1:5173"
    max_images: int = Field(default=64, ge=1, le=256)
    max_frames: int = Field(default=48, ge=2, le=256)
    log_level: str = "INFO"
    # Expose interactive API docs at /api/docs.
    enable_docs: bool = True

    @property
    def cors_origin_list(self) -> list[str]:
        return [o.strip() for o in self.cors_origins.split(",") if o.strip()]


@lru_cache
def get_settings() -> Settings:
    return Settings()

"""Application settings, loaded from environment variables and an optional .env file.

Settings are validated at startup so the app fails fast with a clear message
instead of failing later in an unrelated place.
"""

from pathlib import Path
from typing import Literal

from pydantic import field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

# Project root = the folder that contains `src/`. Computed, never hardcoded.
PROJECT_ROOT = Path(__file__).resolve().parent.parent


class Settings(BaseSettings):
    """All configuration for the application. Field names map to env vars (case-insensitive)."""

    model_config = SettingsConfigDict(
        env_file=PROJECT_ROOT / ".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # Required: no default, so the app refuses to start if APP_ENV is missing.
    app_env: Literal["development", "staging", "production"]

    # Optional, with safe defaults.
    app_name: str = "Secure Knowledge Assistant"
    log_level: Literal["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"] = "INFO"

    # Data folders. Relative paths are resolved against PROJECT_ROOT.
    data_source_dir: Path = Path("data/source")
    data_processed_dir: Path = Path("data/processed")
    data_vector_store_dir: Path = Path("data/vector_store")

    @field_validator("log_level", mode="before")
    @classmethod
    def normalize_log_level(cls, value: object) -> object:
        """Accept 'info', 'Info', etc. by upper-casing before validation."""
        return value.upper() if isinstance(value, str) else value

    @field_validator("data_source_dir", "data_processed_dir", "data_vector_store_dir")
    @classmethod
    def resolve_relative_to_project_root(cls, value: Path) -> Path:
        """Turn relative data paths into absolute paths under the project root."""
        return value if value.is_absolute() else (PROJECT_ROOT / value).resolve()


def load_settings() -> Settings:
    """Load and validate settings. Raises pydantic.ValidationError if invalid."""
    return Settings()

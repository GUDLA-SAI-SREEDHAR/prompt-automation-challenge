"""Application configuration loaded from environment variables and `.env`."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Optional

from dotenv import load_dotenv
from pydantic import BaseModel, Field, SecretStr, field_validator

from src.exceptions import ConfigurationError

# Known deprecated or retired Gemini model identifiers that must not be used.
DEPRECATED_GEMINI_MODELS: frozenset[str] = frozenset(
    {
        "gemini-pro",
        "gemini-pro-vision",
        "gemini-1.0-pro",
        "gemini-1.0-pro-001",
        "gemini-1.0-pro-latest",
        "gemini-1.5-pro",
        "gemini-1.5-pro-latest",
        "gemini-1.5-flash",
        "gemini-1.5-flash-latest",
        "gemini-1.5-flash-8b",
    }
)

DEFAULT_GEMINI_MODEL = "gemini-2.5-flash"


class Settings(BaseModel):
    """Typed runtime configuration for the ANITS Prompt Automation framework."""

    gemini_model: str = Field(default=DEFAULT_GEMINI_MODEL)
    google_api_key: Optional[SecretStr] = Field(default=None)
    gemini_api_key: Optional[SecretStr] = Field(default=None)
    temperature: float = Field(default=0.2, ge=0.0, le=2.0)
    timeout_seconds: float = Field(default=60.0, gt=0.0, le=600.0)
    max_retries: int = Field(default=3, ge=0, le=10)
    retry_min_wait_seconds: float = Field(default=1.0, gt=0.0, le=60.0)
    retry_max_wait_seconds: float = Field(default=16.0, gt=0.0, le=120.0)
    max_input_length: int = Field(default=4000, ge=100, le=50000)
    reports_dir: Path = Field(default=Path("reports"))
    log_level: str = Field(default="INFO")

    @field_validator("gemini_model")
    @classmethod
    def validate_model_identifier(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ConfigurationError("GEMINI_MODEL cannot be empty.")
        normalized = cleaned.removeprefix("models/").lower()
        if normalized in DEPRECATED_GEMINI_MODELS:
            raise ConfigurationError(
                f"Configured GEMINI_MODEL '{cleaned}' is deprecated. "
                "Use a current supported model identifier (e.g. 'gemini-2.5-flash' or 'gemini-3.1-pro-preview')."
            )
        return cleaned

    @field_validator("log_level")
    @classmethod
    def validate_log_level(cls, value: str) -> str:
        allowed = {"DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"}
        upper = value.strip().upper()
        if upper not in allowed:
            raise ConfigurationError(
                f"Invalid LOG_LEVEL '{value}'. Must be one of {sorted(allowed)}."
            )
        return upper

    def resolve_api_key(self) -> tuple[SecretStr, str]:
        """Resolve API key with GOOGLE_API_KEY as primary and GEMINI_API_KEY as fallback.

        Returns:
            Tuple of (SecretStr key, source env var name).

        Raises:
            ConfigurationError: If neither key is configured.
        """
        if self.google_api_key and self.google_api_key.get_secret_value().strip():
            return self.google_api_key, "GOOGLE_API_KEY"
        if self.gemini_api_key and self.gemini_api_key.get_secret_value().strip():
            return self.gemini_api_key, "GEMINI_API_KEY"
        raise ConfigurationError(
            "Missing Gemini API credentials. Set GOOGLE_API_KEY (primary) or "
            "GEMINI_API_KEY (fallback) in your environment or .env file, or run "
            "with --mock for offline deterministic verification."
        )

    def has_api_key(self) -> bool:
        """Return True if either primary or fallback API key is configured."""
        try:
            self.resolve_api_key()
            return True
        except ConfigurationError:
            return False


def _parse_float(name: str, default: float) -> float:
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    try:
        return float(raw)
    except ValueError as exc:
        raise ConfigurationError(f"Environment variable {name} must be a valid number.") from exc


def _parse_int(name: str, default: int) -> int:
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    try:
        return int(raw)
    except ValueError as exc:
        raise ConfigurationError(f"Environment variable {name} must be a valid integer.") from exc


def load_settings(
    env_file: Path | str | None = None,
    *,
    reports_dir_override: Path | None = None,
) -> Settings:
    """Load settings from `.env` (if present) and environment variables."""
    if env_file is not None:
        load_dotenv(dotenv_path=env_file, override=False)
    else:
        load_dotenv(override=False)

    google_key_raw = os.getenv("GOOGLE_API_KEY", "").strip()
    gemini_key_raw = os.getenv("GEMINI_API_KEY", "").strip()
    model_raw = os.getenv("GEMINI_MODEL", "").strip() or DEFAULT_GEMINI_MODEL
    reports_raw = os.getenv("REPORTS_DIR", "").strip() or "reports"
    log_level_raw = os.getenv("LOG_LEVEL", "").strip() or "INFO"

    try:
        return Settings(
            gemini_model=model_raw,
            google_api_key=SecretStr(google_key_raw) if google_key_raw else None,
            gemini_api_key=SecretStr(gemini_key_raw) if gemini_key_raw else None,
            temperature=_parse_float("GEMINI_TEMPERATURE", 0.2),
            timeout_seconds=_parse_float("REQUEST_TIMEOUT_SECONDS", 60.0),
            max_retries=_parse_int("MAX_RETRIES", 3),
            retry_min_wait_seconds=_parse_float("RETRY_MIN_WAIT_SECONDS", 1.0),
            retry_max_wait_seconds=_parse_float("RETRY_MAX_WAIT_SECONDS", 16.0),
            max_input_length=_parse_int("MAX_INPUT_LENGTH", 4000),
            reports_dir=reports_dir_override if reports_dir_override else Path(reports_raw),
            log_level=log_level_raw,
        )
    except ConfigurationError:
        raise
    except Exception as exc:
        raise ConfigurationError(f"Invalid configuration: {exc}") from exc

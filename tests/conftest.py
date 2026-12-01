"""Pytest fixtures ensuring every test runs completely isolated from external environment state."""

from __future__ import annotations

import pytest

from src.llm import clear_model_cache
from src.utils.cache import configure_response_cache, get_response_cache

_ISOLATED_ENV_VARS: tuple[str, ...] = (
    "GOOGLE_API_KEY",
    "GEMINI_API_KEY",
    "GEMINI_MODEL",
    "GEMINI_TEMPERATURE",
    "REQUEST_TIMEOUT_SECONDS",
    "MAX_RETRIES",
    "RETRY_MIN_WAIT_SECONDS",
    "RETRY_MAX_WAIT_SECONDS",
    "MAX_INPUT_LENGTH",
    "REPORTS_DIR",
    "LOG_LEVEL",
    "SECRET_BACKEND",
    "GOOGLE_API_KEY_FILE",
    "VAULT_ADDR",
    "VAULT_TOKEN",
    "VAULT_SECRET_PATH",
    "AWS_SECRET_NAME",
    "ENABLE_RESPONSE_CACHE",
    "CACHE_TTL_SECONDS",
    "CACHE_DIR",
    "PARALLEL_EXECUTION",
    "MAX_WORKERS",
)


@pytest.fixture(autouse=True)
def isolate_test_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    """Clear external env vars, disable auto .env loading, and reset caches around every test."""
    for name in _ISOLATED_ENV_VARS:
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("ANITS_DISABLE_DOTENV", "1")
    configure_response_cache(cache_dir=None, ttl_seconds=300.0).clear()
    clear_model_cache()
    yield
    get_response_cache().clear()
    configure_response_cache(cache_dir=None, ttl_seconds=300.0)
    clear_model_cache()

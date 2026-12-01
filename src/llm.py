"""LangChain Google GenAI client factory with client reuse, error mapping, and Tenacity retries."""

from __future__ import annotations

import hashlib
import logging
import threading
from typing import Callable, TypeVar

import httpx
from google import genai
from google.genai import errors as genai_errors
from langchain_core.caches import InMemoryCache
from langchain_core.globals import get_llm_cache, set_llm_cache
from langchain_google_genai import ChatGoogleGenerativeAI
from tenacity import (
    RetryCallState,
    Retrying,
    retry_if_exception,
    stop_after_attempt,
    wait_exponential_jitter,
)

from src.config import Settings
from src.exceptions import (
    AutomationError,
    ConfigurationError,
    LLMAuthenticationError,
    LLMInvocationError,
    LLMModelNotFoundError,
    LLMNetworkError,
    LLMRateLimitError,
    LLMTimeoutError,
    SecurityValidationError,
    StructuredOutputError,
)
from src.security import safe_error_message

T = TypeVar("T")

logger = logging.getLogger("anits_automation.llm")

_MODEL_CACHE_LOCK = threading.RLock()
_MODEL_CACHE: dict[tuple[str, float, float, str], ChatGoogleGenerativeAI] = {}


def clear_model_cache() -> None:
    """Clear cached ChatGoogleGenerativeAI client instances and LangChain LLM cache."""
    with _MODEL_CACHE_LOCK:
        _MODEL_CACHE.clear()
        set_llm_cache(None)


def configure_langchain_cache(enabled: bool = True) -> None:
    """Enable or disable LangChain's global InMemoryCache for LLM calls."""
    with _MODEL_CACHE_LOCK:
        if enabled:
            if get_llm_cache() is None:
                set_llm_cache(InMemoryCache())
        else:
            set_llm_cache(None)


def build_chat_model(settings: Settings) -> ChatGoogleGenerativeAI:
    """Instantiate ChatGoogleGenerativeAI from validated settings.

    Note:
        `max_retries` is set to 0 on the LangChain client so that Tenacity
        controls exponential backoff with jitter and accurately records retry_count.
    """
    api_key, key_source = settings.resolve_api_key()
    logger.debug(
        "Initializing ChatGoogleGenerativeAI with model=%s using %s",
        settings.gemini_model,
        key_source,
    )
    return ChatGoogleGenerativeAI(
        model=settings.gemini_model,
        google_api_key=api_key,
        temperature=settings.temperature,
        timeout=settings.timeout_seconds,
        max_retries=0,
    )


def get_cached_chat_model(settings: Settings) -> ChatGoogleGenerativeAI:
    """Return a cached ChatGoogleGenerativeAI client for identical connection settings."""
    configure_langchain_cache(settings.enable_cache)
    api_key, _ = settings.resolve_api_key()
    key_hash = hashlib.sha256(api_key.get_secret_value().encode("utf-8")).hexdigest()[:16]
    cache_key = (
        settings.gemini_model,
        float(settings.temperature),
        float(settings.timeout_seconds),
        key_hash,
    )
    with _MODEL_CACHE_LOCK:
        cached = _MODEL_CACHE.get(cache_key)
        if cached is not None:
            return cached
        model = build_chat_model(settings)
        _MODEL_CACHE[cache_key] = model
        return model


def map_sdk_exception(exc: Exception) -> LLMInvocationError:
    """Translate Google GenAI, HTTPX, and network exceptions into custom domain errors."""
    if isinstance(exc, LLMInvocationError):
        return exc

    msg = safe_error_message(exc)
    base_ctx = {"original_exception": type(exc).__name__}

    if isinstance(exc, (httpx.TimeoutException, TimeoutError)):
        return LLMTimeoutError(f"Gemini API request timed out: {msg}", context=base_ctx)

    if isinstance(exc, (httpx.ConnectError, httpx.NetworkError, ConnectionError, OSError)):
        return LLMNetworkError(
            f"Network transport error communicating with Gemini API: {msg}",
            context=base_ctx,
        )

    if isinstance(exc, genai_errors.APIError):
        status_code = getattr(exc, "code", None)
        api_ctx = {**base_ctx, "status_code": status_code}
        lower = msg.lower()
        if status_code in (401, 403) or "api key" in lower or "permission_denied" in lower or "unauthenticated" in lower:
            return LLMAuthenticationError(f"Gemini API authentication failed: {msg}", context=api_ctx)
        if status_code == 404 or "not_found" in lower or "not found" in lower:
            return LLMModelNotFoundError(
                f"Configured Gemini model is unavailable or not found: {msg}",
                context=api_ctx,
            )
        if status_code == 429 or "resource_exhausted" in lower or "rate limit" in lower or "quota" in lower:
            return LLMRateLimitError(f"Gemini API rate limit or quota exceeded: {msg}", context=api_ctx)
        if status_code is not None and 500 <= int(status_code) < 600:
            return LLMInvocationError(
                f"Transient Gemini server error ({status_code}): {msg}",
                retryable=True,
                context=api_ctx,
            )
        return LLMInvocationError(f"Gemini API error: {msg}", retryable=False, context=api_ctx)

    lower = msg.lower()
    if "429" in lower or "rate limit" in lower or "resource_exhausted" in lower:
        return LLMRateLimitError(f"Gemini API rate limit or quota exceeded: {msg}", context=base_ctx)
    if "timeout" in lower or "timed out" in lower:
        return LLMTimeoutError(f"Gemini API request timed out: {msg}", context=base_ctx)
    if "401" in lower or "403" in lower or "api_key_invalid" in lower or "unauthorized" in lower:
        return LLMAuthenticationError(f"Gemini API authentication failed: {msg}", context=base_ctx)
    if "404" in lower or "model not found" in lower:
        return LLMModelNotFoundError(f"Configured Gemini model was not found: {msg}", context=base_ctx)
    if "connection" in lower or "dns" in lower or "socket" in lower:
        return LLMNetworkError(f"Network error communicating with Gemini API: {msg}", context=base_ctx)

    return LLMInvocationError(
        f"Unexpected LLM invocation failure: {msg}",
        retryable=False,
        context=base_ctx,
    )


def _is_retryable_error(exc: BaseException) -> bool:
    return isinstance(exc, LLMInvocationError) and exc.retryable


def invoke_with_retry(
    fn: Callable[[], T],
    settings: Settings,
    *,
    task_label: str = "task",
) -> tuple[T, int]:
    """Execute a live LLM callable with Tenacity exponential backoff + jitter.

    Returns:
        Tuple of (result, retry_count) where retry_count is the number of retries
        performed after the initial attempt (0 means succeeded on first attempt).
    """
    attempts_used = 0

    def _before_sleep(retry_state: RetryCallState) -> None:
        err = retry_state.outcome.exception() if retry_state.outcome else None
        err_ctx = err.to_log_dict() if isinstance(err, AutomationError) else {}
        logger.warning(
            "Transient failure in %s (attempt %d/%d, context=%s): %s. Backing off before retry.",
            task_label,
            retry_state.attempt_number,
            settings.max_retries + 1,
            err_ctx,
            safe_error_message(err) if isinstance(err, Exception) else "unknown error",
        )

    retrying = Retrying(
        stop=stop_after_attempt(settings.max_retries + 1),
        wait=wait_exponential_jitter(
            initial=settings.retry_min_wait_seconds,
            max=settings.retry_max_wait_seconds,
        ),
        retry=retry_if_exception(_is_retryable_error),
        before_sleep=_before_sleep,
        reraise=True,
    )

    try:
        for attempt in retrying:
            with attempt:
                attempts_used = attempt.retry_state.attempt_number
                try:
                    result = fn()
                    return result, max(0, attempts_used - 1)
                except (
                    ConfigurationError,
                    SecurityValidationError,
                    StructuredOutputError,
                ):
                    raise
                except Exception as exc:
                    mapped = map_sdk_exception(exc)
                    mapped.with_context(task_label=task_label, attempt=attempts_used)
                    raise mapped from exc
    except AutomationError as exc:
        exc.retry_count = max(0, attempts_used - 1)
        exc.with_context(task_label=task_label, total_attempts=attempts_used)
        raise

    raise LLMInvocationError("Retry loop exited unexpectedly.", retryable=False)


def verify_model_access(settings: Settings) -> tuple[bool, list[str]]:
    """Verify whether the configured GEMINI_MODEL is accessible to the active API key."""
    api_key, _ = settings.resolve_api_key()
    try:
        client = genai.Client(api_key=api_key.get_secret_value())
        models = [
            (m.name or "").removeprefix("models/")
            for m in client.models.list()
            if getattr(m, "name", None)
        ]
    except Exception as exc:
        raise map_sdk_exception(exc) from exc

    target = settings.gemini_model.removeprefix("models/")
    return target in models, models

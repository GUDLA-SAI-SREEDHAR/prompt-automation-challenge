"""LangChain Google GenAI client factory, error mapping, Tenacity retry logic, and model verification."""

from __future__ import annotations

import logging
from typing import Callable, TypeVar

import httpx
from google import genai
from google.genai import errors as genai_errors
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


def map_sdk_exception(exc: Exception) -> LLMInvocationError:
    """Translate Google GenAI, HTTPX, and network exceptions into custom domain errors."""
    if isinstance(exc, LLMInvocationError):
        return exc

    msg = safe_error_message(exc)

    if isinstance(exc, (httpx.TimeoutException, TimeoutError)):
        return LLMTimeoutError(f"Gemini API request timed out: {msg}")

    if isinstance(exc, (httpx.ConnectError, httpx.NetworkError, ConnectionError, OSError)):
        return LLMNetworkError(f"Network transport error communicating with Gemini API: {msg}")

    if isinstance(exc, genai_errors.APIError):
        status_code = getattr(exc, "code", None)
        lower = msg.lower()
        if status_code in (401, 403) or "api key" in lower or "permission_denied" in lower or "unauthenticated" in lower:
            return LLMAuthenticationError(f"Gemini API authentication failed: {msg}")
        if status_code == 404 or "not_found" in lower or "not found" in lower:
            return LLMModelNotFoundError(
                f"Configured Gemini model is unavailable or not found: {msg}"
            )
        if status_code == 429 or "resource_exhausted" in lower or "rate limit" in lower or "quota" in lower:
            return LLMRateLimitError(f"Gemini API rate limit or quota exceeded: {msg}")
        if status_code is not None and 500 <= int(status_code) < 600:
            return LLMInvocationError(
                f"Transient Gemini server error ({status_code}): {msg}",
                retryable=True,
            )
        return LLMInvocationError(f"Gemini API error: {msg}", retryable=False)

    lower = msg.lower()
    if "429" in lower or "rate limit" in lower or "resource_exhausted" in lower:
        return LLMRateLimitError(f"Gemini API rate limit or quota exceeded: {msg}")
    if "timeout" in lower or "timed out" in lower:
        return LLMTimeoutError(f"Gemini API request timed out: {msg}")
    if "401" in lower or "403" in lower or "api_key_invalid" in lower or "unauthorized" in lower:
        return LLMAuthenticationError(f"Gemini API authentication failed: {msg}")
    if "404" in lower or "model not found" in lower:
        return LLMModelNotFoundError(f"Configured Gemini model was not found: {msg}")
    if "connection" in lower or "dns" in lower or "socket" in lower:
        return LLMNetworkError(f"Network error communicating with Gemini API: {msg}")

    return LLMInvocationError(f"Unexpected LLM invocation failure: {msg}", retryable=False)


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
        logger.warning(
            "Transient failure in %s (attempt %d/%d): %s. Backing off before retry.",
            task_label,
            retry_state.attempt_number,
            settings.max_retries + 1,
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
                    raise mapped from exc
    except AutomationError as exc:
        exc.retry_count = max(0, attempts_used - 1)
        raise

    raise LLMInvocationError("Retry loop exited unexpectedly.", retryable=False)


def verify_model_access(settings: Settings) -> tuple[bool, list[str]]:
    """Verify whether the configured GEMINI_MODEL is accessible to the active API key.

    Returns:
        Tuple of (is_configured_model_available, available_model_names).
    """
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

"""Custom exception hierarchy with structured debugging context for the ANITS Prompt Automation system."""

from __future__ import annotations

from typing import Any, Optional


class AutomationError(Exception):
    """Base exception for all application errors with structured diagnostic context."""

    def __init__(
        self,
        message: str,
        *,
        error_code: str = "AUTOMATION_ERROR",
        retry_count: int = 0,
        context: Optional[dict[str, Any]] = None,
    ) -> None:
        super().__init__(message)
        self.error_code = error_code
        self.retry_count = retry_count
        self.context: dict[str, Any] = dict(context) if context else {}

    def with_context(self, **extra: Any) -> "AutomationError":
        """Attach additional non-secret diagnostic metadata in place and return self."""
        for key, value in extra.items():
            if value is not None:
                self.context[key] = value
        return self

    def to_log_dict(self) -> dict[str, Any]:
        """Return structured metadata suitable for contextual error logging."""
        return {
            "error_type": type(self).__name__,
            "error_code": self.error_code,
            "retry_count": self.retry_count,
            "context": dict(self.context),
        }


class ConfigurationError(AutomationError):
    """Raised when required configuration or API credentials are missing or invalid."""

    def __init__(
        self,
        message: str,
        *,
        context: Optional[dict[str, Any]] = None,
    ) -> None:
        super().__init__(message, error_code="CONFIGURATION_ERROR", context=context)


class SecurityValidationError(AutomationError):
    """Raised when untrusted input or model output violates security controls."""

    def __init__(
        self,
        message: str,
        *,
        reason: str = "policy_violation",
        context: Optional[dict[str, Any]] = None,
    ) -> None:
        merged_context = {"reason": reason, **(context or {})}
        super().__init__(
            message,
            error_code="SECURITY_VALIDATION_ERROR",
            context=merged_context,
        )
        self.reason = reason


class LLMInvocationError(AutomationError):
    """Base exception for live LLM API failures."""

    def __init__(
        self,
        message: str,
        *,
        error_code: str = "LLM_INVOCATION_ERROR",
        retryable: bool = False,
        context: Optional[dict[str, Any]] = None,
    ) -> None:
        super().__init__(message, error_code=error_code, context=context)
        self.retryable = retryable


class LLMNetworkError(LLMInvocationError):
    """Raised when a transient network or transport error occurs."""

    def __init__(
        self,
        message: str,
        *,
        context: Optional[dict[str, Any]] = None,
    ) -> None:
        super().__init__(
            message,
            error_code="LLM_NETWORK_ERROR",
            retryable=True,
            context=context,
        )


class LLMTimeoutError(LLMInvocationError):
    """Raised when a live LLM API request exceeds its timeout."""

    def __init__(
        self,
        message: str,
        *,
        context: Optional[dict[str, Any]] = None,
    ) -> None:
        super().__init__(
            message,
            error_code="LLM_TIMEOUT_ERROR",
            retryable=True,
            context=context,
        )


class LLMRateLimitError(LLMInvocationError):
    """Raised when the Gemini API returns rate-limit or quota-exhausted responses."""

    def __init__(
        self,
        message: str,
        *,
        context: Optional[dict[str, Any]] = None,
    ) -> None:
        super().__init__(
            message,
            error_code="LLM_RATE_LIMIT_ERROR",
            retryable=True,
            context=context,
        )


class LLMAuthenticationError(LLMInvocationError):
    """Raised when the configured API key is rejected by the Gemini API."""

    def __init__(
        self,
        message: str,
        *,
        context: Optional[dict[str, Any]] = None,
    ) -> None:
        super().__init__(
            message,
            error_code="LLM_AUTHENTICATION_ERROR",
            retryable=False,
            context=context,
        )


class LLMModelNotFoundError(LLMInvocationError):
    """Raised when the configured GEMINI_MODEL is not accessible or does not exist."""

    def __init__(
        self,
        message: str,
        *,
        context: Optional[dict[str, Any]] = None,
    ) -> None:
        super().__init__(
            message,
            error_code="LLM_MODEL_NOT_FOUND",
            retryable=False,
            context=context,
        )


class StructuredOutputError(AutomationError):
    """Raised when LLM output is malformed or fails Pydantic schema validation."""

    def __init__(
        self,
        message: str,
        *,
        context: Optional[dict[str, Any]] = None,
    ) -> None:
        super().__init__(
            message,
            error_code="STRUCTURED_OUTPUT_ERROR",
            context=context,
        )


class ReportExportError(AutomationError):
    """Raised when writing Markdown or JSON artifacts fails."""

    def __init__(
        self,
        message: str,
        *,
        context: Optional[dict[str, Any]] = None,
    ) -> None:
        super().__init__(
            message,
            error_code="REPORT_EXPORT_ERROR",
            context=context,
        )

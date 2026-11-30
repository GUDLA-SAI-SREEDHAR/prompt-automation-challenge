"""Custom exception hierarchy for the ANITS Prompt Automation system."""

from __future__ import annotations


class AutomationError(Exception):
    """Base exception for all application errors."""

    def __init__(
        self,
        message: str,
        *,
        error_code: str = "AUTOMATION_ERROR",
        retry_count: int = 0,
    ) -> None:
        super().__init__(message)
        self.error_code = error_code
        self.retry_count = retry_count


class ConfigurationError(AutomationError):
    """Raised when required configuration or API credentials are missing or invalid."""

    def __init__(self, message: str) -> None:
        super().__init__(message, error_code="CONFIGURATION_ERROR")


class SecurityValidationError(AutomationError):
    """Raised when untrusted input or model output violates security controls."""

    def __init__(self, message: str, *, reason: str = "policy_violation") -> None:
        super().__init__(message, error_code="SECURITY_VALIDATION_ERROR")
        self.reason = reason


class LLMInvocationError(AutomationError):
    """Base exception for live LLM API failures."""

    def __init__(
        self,
        message: str,
        *,
        error_code: str = "LLM_INVOCATION_ERROR",
        retryable: bool = False,
    ) -> None:
        super().__init__(message, error_code=error_code)
        self.retryable = retryable


class LLMNetworkError(LLMInvocationError):
    """Raised when a transient network or transport error occurs."""

    def __init__(self, message: str) -> None:
        super().__init__(message, error_code="LLM_NETWORK_ERROR", retryable=True)


class LLMTimeoutError(LLMInvocationError):
    """Raised when a live LLM API request exceeds its timeout."""

    def __init__(self, message: str) -> None:
        super().__init__(message, error_code="LLM_TIMEOUT_ERROR", retryable=True)


class LLMRateLimitError(LLMInvocationError):
    """Raised when the Gemini API returns rate-limit or quota-exhausted responses."""

    def __init__(self, message: str) -> None:
        super().__init__(message, error_code="LLM_RATE_LIMIT_ERROR", retryable=True)


class LLMAuthenticationError(LLMInvocationError):
    """Raised when the configured API key is rejected by the Gemini API."""

    def __init__(self, message: str) -> None:
        super().__init__(message, error_code="LLM_AUTHENTICATION_ERROR", retryable=False)


class LLMModelNotFoundError(LLMInvocationError):
    """Raised when the configured GEMINI_MODEL is not accessible or does not exist."""

    def __init__(self, message: str) -> None:
        super().__init__(message, error_code="LLM_MODEL_NOT_FOUND", retryable=False)


class StructuredOutputError(AutomationError):
    """Raised when LLM output is malformed or fails Pydantic schema validation."""

    def __init__(self, message: str) -> None:
        super().__init__(message, error_code="STRUCTURED_OUTPUT_ERROR")


class ReportExportError(AutomationError):
    """Raised when writing Markdown or JSON artifacts fails."""

    def __init__(self, message: str) -> None:
        super().__init__(message, error_code="REPORT_EXPORT_ERROR")

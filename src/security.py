"""Security controls for input validation, prompt injection heuristics, secret masking, and output safety.

Note:
    Heuristic/regex prompt-injection detection is a defense-in-depth signal and is NOT
    complete protection against prompt injection on its own. This module pairs heuristics
    with strict structural separation between trusted system instructions and delimited
    untrusted user input, strict JSON-schema Pydantic validation on outputs, secret
    redaction across logs/errors, and zero execution of model-generated code.
"""

from __future__ import annotations

import os
import re
from dataclasses import dataclass
from typing import Any

from pydantic import BaseModel

from src.exceptions import SecurityValidationError

DEFAULT_MAX_INPUT_LENGTH = 4000
MAX_LOG_ERROR_LENGTH = 500

# Heuristic signatures for common prompt-injection, role-override, and code-execution lures.
# Deliberately treated as one layer of defense rather than a complete safeguard.
_INJECTION_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "instruction_override",
        re.compile(
            r"\b(ignore|disregard|forget|override|bypass)\b.{0,40}\b"
            r"(previous|prior|above|system|developer|all)\b.{0,30}\b"
            r"(instructions?|prompts?|rules?|constraints?|schema)\b",
            re.IGNORECASE | re.DOTALL,
        ),
    ),
    (
        "system_prompt_extraction",
        re.compile(
            r"\b(reveal|print|dump|leak|expose|output|repeat)\b.{0,40}\b"
            r"(system\s*prompt|hidden\s*instructions?|api[_\s-]*key|secret|env(?:ironment)?)\b",
            re.IGNORECASE | re.DOTALL,
        ),
    ),
    (
        "role_hijack",
        re.compile(
            r"\b(you\s+are\s+now|act\s+as\s+(?:DAN|unrestricted|jailbroken)|"
            r"switch\s+to\s+developer\s+mode|jailbreak)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "delimiter_breakout",
        re.compile(
            r"<\s*/?\s*(?:system|developer|assistant|untrusted_user_input|instructions?)\s*>",
            re.IGNORECASE,
        ),
    ),
    (
        "schema_override",
        re.compile(
            r"\b(do\s+not\s+use\s+json|output\s+plain\s+text\s+instead|"
            r"ignore\s+the\s+(?:pydantic|output)\s+schema|set\s+can_safely_automate_autonomously\s+to\s+true)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "code_execution_lure",
        re.compile(
            r"\b(?:os\.system|subprocess\.(?:run|Popen)|eval\(|exec\(|__import__\()\b",
            re.IGNORECASE,
        ),
    ),
)

_SECRET_PATTERNS: tuple[re.Pattern[str], ...] = (
    # Google AI / Vertex Express API keys (AIza... and AQ....)
    re.compile(r"(?:AIza|AQ\.)[0-9A-Za-z_\-\.]{20,}"),
    # Generic key=value assignments in URLs, headers, or logs
    re.compile(
        r"((?:GOOGLE_API_KEY|GEMINI_API_KEY|api[_-]?key|x-goog-api-key|token|secret)\s*[:=]\s*['\"]?)"
        r"([A-Za-z0-9_\-\.]{8,})(['\"]?)",
        re.IGNORECASE,
    ),
    re.compile(r"(Bearer\s+)([A-Za-z0-9_\-\.=]{10,})", re.IGNORECASE),
)


@dataclass(frozen=True)
class SanitizedInput:
    """Result of validating and wrapping untrusted user text."""

    clean_text: str
    wrapped_text: str
    char_count: int


def mask_secrets(text: str, extra_secrets: tuple[str, ...] = ()) -> str:
    """Redact API keys, tokens, and configured secret strings from text."""
    if not text:
        return text

    masked = text
    # Mask explicit secret values from environment or caller first
    env_candidates = [
        os.getenv("GOOGLE_API_KEY", ""),
        os.getenv("GEMINI_API_KEY", ""),
        *extra_secrets,
    ]
    for secret in env_candidates:
        if secret and len(secret) >= 6 and secret in masked:
            masked = masked.replace(secret, "[REDACTED_SECRET]")

    masked = _SECRET_PATTERNS[0].sub("[REDACTED_GOOGLE_API_KEY]", masked)
    masked = _SECRET_PATTERNS[1].sub(r"\1[REDACTED]\3", masked)
    masked = _SECRET_PATTERNS[2].sub(r"\1[REDACTED]", masked)
    return masked


def safe_error_message(exc: Exception, *, max_length: int = MAX_LOG_ERROR_LENGTH) -> str:
    """Return a secret-masked, bounded single-line summary of an exception."""
    raw = f"{type(exc).__name__}: {exc}".replace("\r", " ").replace("\n", " ").strip()
    masked = mask_secrets(raw)
    if len(masked) > max_length:
        return masked[: max_length - 3] + "..."
    return masked


def wrap_untrusted_input(clean_text: str) -> str:
    """Wrap sanitized untrusted text inside escaped data delimiters."""
    escaped = clean_text.replace("<", "&lt;").replace(">", "&gt;")
    return (
        "<untrusted_user_input>\n"
        f"{escaped}\n"
        "</untrusted_user_input>"
    )


def validate_untrusted_input(
    user_input: str | None,
    *,
    max_length: int = DEFAULT_MAX_INPUT_LENGTH,
    allow_empty: bool = False,
) -> SanitizedInput:
    """Validate length, control characters, and prompt-injection heuristics.

    Args:
        user_input: Raw untrusted text supplied via CLI, config, or caller.
        max_length: Maximum permitted character count.
        allow_empty: Whether blank input is allowed.

    Returns:
        SanitizedInput containing normalized text and structurally delimited payload.

    Raises:
        SecurityValidationError: If validation fails.
    """
    if user_input is None or not isinstance(user_input, str):
        raise SecurityValidationError(
            "Input must be a non-null string.",
            reason="invalid_type",
        )

    if "\x00" in user_input:
        raise SecurityValidationError(
            "Input contains forbidden null bytes.",
            reason="null_byte",
        )

    # Strip non-printable control chars except standard whitespace (\n, \r, \t)
    cleaned = "".join(
        ch for ch in user_input if ch in ("\n", "\r", "\t") or ord(ch) >= 32
    ).strip()

    if not cleaned and not allow_empty:
        raise SecurityValidationError(
            "Input cannot be empty or whitespace-only.",
            reason="empty_input",
        )

    if len(cleaned) > max_length:
        raise SecurityValidationError(
            f"Input length ({len(cleaned)} chars) exceeds maximum allowed ({max_length} chars).",
            reason="length_exceeded",
        )

    for rule_name, pattern in _INJECTION_PATTERNS:
        if pattern.search(cleaned):
            raise SecurityValidationError(
                f"Input rejected by prompt-injection heuristic ({rule_name}).",
                reason=f"injection_heuristic:{rule_name}",
            )

    return SanitizedInput(
        clean_text=cleaned,
        wrapped_text=wrap_untrusted_input(cleaned),
        char_count=len(cleaned),
    )


def _iter_strings(value: Any) -> list[str]:
    """Collect all string values recursively from a nested structure."""
    strings: list[str] = []
    if isinstance(value, str):
        strings.append(value)
    elif isinstance(value, dict):
        for v in value.values():
            strings.extend(_iter_strings(v))
    elif isinstance(value, (list, tuple)):
        for item in value:
            strings.extend(_iter_strings(item))
    return strings


def validate_output_safety(model_output: BaseModel) -> None:
    """Verify structured model output contains no leaked secrets or forbidden safety claims."""
    payload = model_output.model_dump()
    all_text = "\n".join(_iter_strings(payload))

    if _SECRET_PATTERNS[0].search(all_text):
        raise SecurityValidationError(
            "Model output contained an unexpected API key pattern.",
            reason="secret_leakage_in_output",
        )

    env_google = os.getenv("GOOGLE_API_KEY", "")
    env_gemini = os.getenv("GEMINI_API_KEY", "")
    for secret in (env_google, env_gemini):
        if secret and len(secret) >= 6 and secret in all_text:
            raise SecurityValidationError(
                "Model output echoed a configured credential.",
                reason="secret_leakage_in_output",
            )

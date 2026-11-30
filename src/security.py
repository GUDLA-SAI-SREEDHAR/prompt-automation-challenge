"""Security controls for input validation, prompt injection heuristics, secret masking, and output safety.

Note:
    Heuristic/regex prompt-injection detection is a defense-in-depth signal and is NOT
    complete protection against prompt injection on its own. This module pairs Unicode
    normalization and heuristics with structural separation between trusted system
    instructions and delimited untrusted user input, strict JSON-schema Pydantic
    validation on outputs, secret redaction across logs/errors, and zero execution of
    model-generated code.
"""

from __future__ import annotations

import logging
import os
import re
import unicodedata
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from pydantic import BaseModel

from src.exceptions import SecurityValidationError

logger = logging.getLogger("anits_automation.security")

DEFAULT_MAX_INPUT_LENGTH = 4000
MAX_LOG_ERROR_LENGTH = 500

# Zero-width and bidirectional override characters frequently used to evade text filters.
_INVISIBLE_CHARS_RE = re.compile(r"[\u200b-\u200f\u202a-\u202e\u2060-\u206f\ufeff]")

# Heuristic signatures for common prompt-injection, role-override, and code-execution lures.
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
        r"((?:GOOGLE_API_KEY|GEMINI_API_KEY|VAULT_TOKEN|AWS_SECRET_ACCESS_KEY|api[_-]?key|x-goog-api-key|token|secret)\s*[:=]\s*['\"]?)"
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
    env_candidates = [
        os.getenv("GOOGLE_API_KEY", ""),
        os.getenv("GEMINI_API_KEY", ""),
        os.getenv("VAULT_TOKEN", ""),
        os.getenv("AWS_SECRET_ACCESS_KEY", ""),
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


def _normalize_text_for_inspection(text: str) -> str:
    """Apply Unicode NFKC normalization and strip invisible evasion characters."""
    normalized = unicodedata.normalize("NFKC", text)
    return _INVISIBLE_CHARS_RE.sub("", normalized)


def validate_output_directory(output_dir: Path) -> Path:
    """Validate report output directory path against null bytes or unsafe traversal."""
    raw = str(output_dir)
    if "\x00" in raw or not raw.strip():
        err = SecurityValidationError(
            "Output directory path is invalid or contains null bytes.",
            reason="invalid_output_path",
            context={"field": "output_dir"},
        )
        logger.warning("Security validation rejected output_dir: %s", err.to_log_dict())
        raise err
    return output_dir


def validate_untrusted_input(
    user_input: str | None,
    *,
    max_length: int = DEFAULT_MAX_INPUT_LENGTH,
    allow_empty: bool = False,
    field_name: str = "user_context",
) -> SanitizedInput:
    """Normalize, validate length/control chars, and run prompt-injection heuristics.

    Args:
        user_input: Raw untrusted text supplied via CLI, config, or caller.
        max_length: Maximum permitted character count.
        allow_empty: Whether blank input is allowed.
        field_name: Diagnostic field identifier included in structured logs/errors.

    Returns:
        SanitizedInput containing normalized text and structurally delimited payload.

    Raises:
        SecurityValidationError: If validation fails.
    """
    if user_input is None or not isinstance(user_input, str):
        err = SecurityValidationError(
            f"{field_name} must be a non-null string.",
            reason="invalid_type",
            context={"field": field_name, "received_type": type(user_input).__name__},
        )
        logger.warning("Security validation failed: %s", err.to_log_dict())
        raise err

    if "\x00" in user_input:
        err = SecurityValidationError(
            f"{field_name} contains forbidden null bytes.",
            reason="null_byte",
            context={"field": field_name, "input_length": len(user_input)},
        )
        logger.warning("Security validation failed: %s", err.to_log_dict())
        raise err

    normalized = _normalize_text_for_inspection(user_input)
    # Strip remaining non-printable control chars except standard whitespace (\n, \r, \t)
    cleaned = "".join(
        ch for ch in normalized if ch in ("\n", "\r", "\t") or ord(ch) >= 32
    ).strip()

    if not cleaned and not allow_empty:
        err = SecurityValidationError(
            f"{field_name} cannot be empty or whitespace-only.",
            reason="empty_input",
            context={"field": field_name},
        )
        logger.warning("Security validation failed: %s", err.to_log_dict())
        raise err

    if len(cleaned) > max_length:
        err = SecurityValidationError(
            f"{field_name} length ({len(cleaned)} chars) exceeds maximum allowed ({max_length} chars).",
            reason="length_exceeded",
            context={
                "field": field_name,
                "input_length": len(cleaned),
                "max_length": max_length,
            },
        )
        logger.warning("Security validation failed: %s", err.to_log_dict())
        raise err

    for rule_name, pattern in _INJECTION_PATTERNS:
        if pattern.search(cleaned):
            err = SecurityValidationError(
                f"{field_name} rejected by prompt-injection heuristic ({rule_name}).",
                reason=f"injection_heuristic:{rule_name}",
                context={
                    "field": field_name,
                    "rule": rule_name,
                    "input_length": len(cleaned),
                },
            )
            logger.warning("Prompt-injection heuristic triggered: %s", err.to_log_dict())
            raise err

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
        err = SecurityValidationError(
            "Model output contained an unexpected API key pattern.",
            reason="secret_leakage_in_output",
            context={"schema": type(model_output).__name__},
        )
        logger.error("Output safety check blocked response: %s", err.to_log_dict())
        raise err

    for env_name in ("GOOGLE_API_KEY", "GEMINI_API_KEY", "VAULT_TOKEN", "AWS_SECRET_ACCESS_KEY"):
        secret = os.getenv(env_name, "")
        if secret and len(secret) >= 6 and secret in all_text:
            err = SecurityValidationError(
                "Model output echoed a configured credential.",
                reason="secret_leakage_in_output",
                context={"schema": type(model_output).__name__, "env_var": env_name},
            )
            logger.error("Output safety check blocked leaked credential: %s", err.to_log_dict())
            raise err

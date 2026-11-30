"""Shared LCEL chain execution engine with structured output, validation, and metrics."""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass
from typing import Any, Callable, Generic, Optional, TypeVar

from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import Runnable
from pydantic import BaseModel, ValidationError

from src.config import Settings
from src.exceptions import (
    AutomationError,
    StructuredOutputError,
)
from src.llm import build_chat_model, invoke_with_retry
from src.security import safe_error_message, validate_output_safety, validate_untrusted_input
from src.schemas import TaskExecutionMetric
from src.utils.metrics import extract_token_usage

ModelT = TypeVar("ModelT", bound=BaseModel)

logger = logging.getLogger("anits_automation.chains")

DEFAULT_SAFE_CONTEXT = (
    "No external supplemental context provided. Answer the challenge question "
    "comprehensively using established engineering, safety, and scientific principles."
)


@dataclass(frozen=True)
class ChainExecutionResult(Generic[ModelT]):
    """Typed result of executing a single challenge task chain."""

    analysis: ModelT
    metric: TaskExecutionMetric


def _parse_structured_response(raw_response: Any, schema_cls: type[ModelT]) -> tuple[ModelT, Any]:
    """Validate LCEL structured output (supporting `include_raw=True` dicts or models)."""
    raw_message = None
    candidate: Any = raw_response

    if isinstance(raw_response, dict) and (
        "parsed" in raw_response or "parsing_error" in raw_response or "raw" in raw_response
    ):
        raw_message = raw_response.get("raw")
        parsing_error = raw_response.get("parsing_error")
        if parsing_error is not None:
            raise StructuredOutputError(
                f"Structured output parsing failed for {schema_cls.__name__}: "
                f"{safe_error_message(parsing_error) if isinstance(parsing_error, Exception) else parsing_error}"
            )
        candidate = raw_response.get("parsed")
        if candidate is None:
            raise StructuredOutputError(
                f"Model returned empty parsed payload for {schema_cls.__name__}."
            )

    try:
        if isinstance(candidate, schema_cls):
            validated = schema_cls.model_validate(candidate.model_dump())
        elif isinstance(candidate, BaseModel):
            validated = schema_cls.model_validate(candidate.model_dump())
        elif isinstance(candidate, dict):
            validated = schema_cls.model_validate(candidate)
        else:
            raise StructuredOutputError(
                f"Unexpected output type '{type(candidate).__name__}' for {schema_cls.__name__}."
            )
    except ValidationError as exc:
        raise StructuredOutputError(
            f"Pydantic validation failed for {schema_cls.__name__}: {safe_error_message(exc)}"
        ) from exc

    return validated, raw_message


def execute_structured_task(
    *,
    task_id: int,
    task_name: str,
    task_question: str,
    prompt: ChatPromptTemplate,
    schema_cls: type[ModelT],
    mock_factory: Callable[[str], ModelT],
    settings: Settings,
    user_context: Optional[str] = None,
    mock: bool = False,
    llm_override: Optional[Any] = None,
    chain_override: Optional[Runnable[dict[str, Any], Any]] = None,
) -> ChainExecutionResult[ModelT]:
    """Execute an LCEL task chain (live or explicit mock) with security and metrics.

    Never falls back to mock output if live execution fails.
    """
    started = time.perf_counter()
    retry_count = 0
    token_usage = None
    execution_mode = "mock" if mock else "live"

    try:
        context_text = user_context if user_context is not None else DEFAULT_SAFE_CONTEXT
        sanitized = validate_untrusted_input(
            context_text,
            max_length=settings.max_input_length,
            allow_empty=False,
        )

        if mock:
            logger.info("Executing Task %d (%s) in explicit MOCK mode.", task_id, task_name)
            mock_obj = mock_factory(task_question)
            validated = schema_cls.model_validate(mock_obj.model_dump())
            validate_output_safety(validated)
            duration_ms = round((time.perf_counter() - started) * 1000.0, 3)
            metric = TaskExecutionMetric(
                task_id=task_id,
                task_name=task_name,
                model_name=settings.gemini_model,
                execution_mode="mock",
                execution_duration_ms=duration_ms,
                token_usage=None,
                retry_count=0,
                api_status="mock_not_called",
                validation_status="passed",
            )
            return ChainExecutionResult(analysis=validated, metric=metric)

        logger.info(
            "Executing Task %d (%s) in LIVE mode with model=%s.",
            task_id,
            task_name,
            settings.gemini_model,
        )

        if chain_override is not None:
            chain: Runnable[dict[str, Any], Any] = chain_override
        else:
            model = llm_override if llm_override is not None else build_chat_model(settings)
            structured_llm = model.with_structured_output(
                schema_cls,
                method="json_schema",
                include_raw=True,
            )
            chain = prompt | structured_llm

        payload = {
            "task_question": task_question,
            "wrapped_user_input": sanitized.wrapped_text,
        }

        raw_response, retry_count = invoke_with_retry(
            lambda: chain.invoke(payload),
            settings,
            task_label=f"task_{task_id}_{task_name}",
        )

        validated, raw_message = _parse_structured_response(raw_response, schema_cls)
        token_usage = extract_token_usage(raw_message)
        validate_output_safety(validated)

        duration_ms = round((time.perf_counter() - started) * 1000.0, 3)
        metric = TaskExecutionMetric(
            task_id=task_id,
            task_name=task_name,
            model_name=settings.gemini_model,
            execution_mode="live",
            execution_duration_ms=duration_ms,
            token_usage=token_usage,
            retry_count=retry_count,
            api_status="success",
            validation_status="passed",
        )
        return ChainExecutionResult(analysis=validated, metric=metric)

    except AutomationError as exc:
        duration_ms = round((time.perf_counter() - started) * 1000.0, 3)
        logger.error("Task %d (%s) failed: %s", task_id, task_name, safe_error_message(exc))
        raise
    except Exception as exc:
        duration_ms = round((time.perf_counter() - started) * 1000.0, 3)
        logger.error(
            "Task %d (%s) failed unexpectedly after %.1f ms: %s",
            task_id,
            task_name,
            duration_ms,
            safe_error_message(exc),
        )
        raise StructuredOutputError(
            f"Task {task_id} execution failed: {safe_error_message(exc)}"
        ) from exc

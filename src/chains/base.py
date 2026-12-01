"""Shared LCEL chain execution engine with structured output, caching, profiling, and metrics."""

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
from src.llm import configure_langchain_cache, get_cached_chat_model, invoke_with_retry
from src.schemas import TaskExecutionMetric, TokenUsage
from src.security import safe_error_message, validate_output_safety, validate_untrusted_input
from src.utils.cache import ResponseCache, configure_response_cache, get_response_cache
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


@dataclass(frozen=True)
class _CachedTaskPayload(Generic[ModelT]):
    """Internal cached execution payload serializable for disk persistence."""

    analysis: ModelT
    token_usage: Optional[TokenUsage]

    def to_cache_dict(self) -> dict[str, Any]:
        return {
            "analysis": self.analysis.model_dump(),
            "token_usage": self.token_usage.model_dump() if self.token_usage else None,
        }

    @classmethod
    def from_cached(
        cls,
        raw: Any,
        schema_cls: type[ModelT],
    ) -> Optional["_CachedTaskPayload[ModelT]"]:
        if isinstance(raw, cls):
            validated = schema_cls.model_validate(raw.analysis.model_dump())
            validate_output_safety(validated)
            return cls(analysis=validated, token_usage=raw.token_usage)
        if isinstance(raw, dict) and "analysis" in raw:
            validated = schema_cls.model_validate(raw["analysis"])
            validate_output_safety(validated)
            raw_usage = raw.get("token_usage")
            usage = TokenUsage.model_validate(raw_usage) if isinstance(raw_usage, dict) else None
            return cls(analysis=validated, token_usage=usage)
        return None


def _parse_structured_response(
    raw_response: Any,
    schema_cls: type[ModelT],
    *,
    task_id: int,
) -> tuple[ModelT, Any]:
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
                f"{safe_error_message(parsing_error) if isinstance(parsing_error, Exception) else parsing_error}",
                context={"task_id": task_id, "schema": schema_cls.__name__, "stage": "parser"},
            )
        candidate = raw_response.get("parsed")
        if candidate is None:
            raise StructuredOutputError(
                f"Model returned empty parsed payload for {schema_cls.__name__}.",
                context={"task_id": task_id, "schema": schema_cls.__name__, "stage": "empty_parsed"},
            )

    try:
        if isinstance(candidate, (schema_cls, BaseModel)):
            validated = schema_cls.model_validate(candidate.model_dump())
        elif isinstance(candidate, dict):
            validated = schema_cls.model_validate(candidate)
        else:
            raise StructuredOutputError(
                f"Unexpected output type '{type(candidate).__name__}' for {schema_cls.__name__}.",
                context={
                    "task_id": task_id,
                    "schema": schema_cls.__name__,
                    "received_type": type(candidate).__name__,
                },
            )
    except ValidationError as exc:
        raise StructuredOutputError(
            f"Pydantic validation failed for {schema_cls.__name__}: {safe_error_message(exc)}",
            context={
                "task_id": task_id,
                "schema": schema_cls.__name__,
                "error_count": exc.error_count(),
            },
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
    cache: Optional[ResponseCache] = None,
) -> ChainExecutionResult[ModelT]:
    """Execute an LCEL task chain (live or explicit mock) with security, caching, and profiling.

    Never falls back to mock output if live execution fails.
    """
    started = time.perf_counter()
    retry_count = 0
    token_usage = None
    execution_mode = "mock" if mock else "live"
    phase_timings: dict[str, float] = {}

    active_cache: Optional[ResponseCache] = None
    if cache is not None:
        active_cache = cache
    elif settings.enable_cache and chain_override is None and llm_override is None:
        configure_response_cache(
            cache_dir=settings.cache_dir,
            ttl_seconds=settings.cache_ttl_seconds,
        )
        active_cache = get_response_cache()

    configure_langchain_cache(settings.enable_cache)

    try:
        sec_t0 = time.perf_counter()
        sanitized_question = validate_untrusted_input(
            task_question,
            max_length=settings.max_input_length,
            allow_empty=False,
            field_name="task_question",
        )
        context_text = user_context if user_context is not None else DEFAULT_SAFE_CONTEXT
        sanitized_context = validate_untrusted_input(
            context_text,
            max_length=settings.max_input_length,
            allow_empty=False,
            field_name="user_context",
        )
        phase_timings["security_validation_ms"] = round((time.perf_counter() - sec_t0) * 1000.0, 3)

        cache_key = None
        if active_cache is not None:
            cache_key = ResponseCache.build_key(
                task_id=task_id,
                model_name=settings.gemini_model,
                execution_mode=execution_mode,
                task_question=sanitized_question.clean_text,
                clean_context=sanitized_context.clean_text,
            )
            cached_raw = active_cache.get(cache_key)
            cached_payload = _CachedTaskPayload.from_cached(cached_raw, schema_cls)
            if cached_payload is not None:
                duration_ms = round((time.perf_counter() - started) * 1000.0, 3)
                logger.info(
                    "Task %d (%s) served from response cache in %.2f ms.",
                    task_id,
                    task_name,
                    duration_ms,
                )
                return ChainExecutionResult(
                    analysis=cached_payload.analysis,
                    metric=TaskExecutionMetric(
                        task_id=task_id,
                        task_name=task_name,
                        model_name=settings.gemini_model,
                        execution_mode=execution_mode,
                        execution_duration_ms=duration_ms,
                        token_usage=cached_payload.token_usage,
                        retry_count=0,
                        cache_hit=True,
                        phase_timings_ms=phase_timings,
                        api_status="mock_not_called" if mock else "success",
                        validation_status="passed",
                    ),
                )

        if mock:
            logger.info("Executing Task %d (%s) in explicit MOCK mode.", task_id, task_name)
            gen_t0 = time.perf_counter()
            mock_obj = mock_factory(sanitized_question.clean_text)
            phase_timings["inference_ms"] = round((time.perf_counter() - gen_t0) * 1000.0, 3)

            val_t0 = time.perf_counter()
            validated = schema_cls.model_validate(mock_obj.model_dump())
            validate_output_safety(validated)
            phase_timings["validation_ms"] = round((time.perf_counter() - val_t0) * 1000.0, 3)

            if active_cache is not None and cache_key is not None:
                active_cache.set(cache_key, _CachedTaskPayload(analysis=validated, token_usage=None))

            duration_ms = round((time.perf_counter() - started) * 1000.0, 3)
            metric = TaskExecutionMetric(
                task_id=task_id,
                task_name=task_name,
                model_name=settings.gemini_model,
                execution_mode="mock",
                execution_duration_ms=duration_ms,
                token_usage=None,
                retry_count=0,
                cache_hit=False,
                phase_timings_ms=phase_timings,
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

        inf_t0 = time.perf_counter()
        if chain_override is not None:
            chain: Runnable[dict[str, Any], Any] = chain_override
        else:
            model = llm_override if llm_override is not None else get_cached_chat_model(settings)
            structured_llm = model.with_structured_output(
                schema_cls,
                method="json_schema",
                include_raw=True,
            )
            chain = prompt | structured_llm

        payload = {
            "task_question": sanitized_question.clean_text,
            "wrapped_user_input": sanitized_context.wrapped_text,
        }

        raw_response, retry_count = invoke_with_retry(
            lambda: chain.invoke(payload),
            settings,
            task_label=f"task_{task_id}_{task_name}",
        )
        phase_timings["inference_ms"] = round((time.perf_counter() - inf_t0) * 1000.0, 3)

        val_t0 = time.perf_counter()
        validated, raw_message = _parse_structured_response(
            raw_response,
            schema_cls,
            task_id=task_id,
        )
        token_usage = extract_token_usage(raw_message)
        validate_output_safety(validated)
        phase_timings["validation_ms"] = round((time.perf_counter() - val_t0) * 1000.0, 3)

        if active_cache is not None and cache_key is not None:
            active_cache.set(cache_key, _CachedTaskPayload(analysis=validated, token_usage=token_usage))

        duration_ms = round((time.perf_counter() - started) * 1000.0, 3)
        metric = TaskExecutionMetric(
            task_id=task_id,
            task_name=task_name,
            model_name=settings.gemini_model,
            execution_mode="live",
            execution_duration_ms=duration_ms,
            token_usage=token_usage,
            retry_count=retry_count,
            cache_hit=False,
            phase_timings_ms=phase_timings,
            api_status="success",
            validation_status="passed",
        )
        return ChainExecutionResult(analysis=validated, metric=metric)

    except AutomationError as exc:
        exc.with_context(task_id=task_id, task_name=task_name, execution_mode=execution_mode)
        logger.error(
            "Task %d (%s) failed [%s]: %s | diagnostics=%s",
            task_id,
            task_name,
            exc.error_code,
            safe_error_message(exc),
            exc.to_log_dict(),
        )
        raise
    except Exception as exc:
        duration_ms = round((time.perf_counter() - started) * 1000.0, 3)
        wrapped = StructuredOutputError(
            f"Task {task_id} execution failed: {safe_error_message(exc)}",
            context={
                "task_id": task_id,
                "task_name": task_name,
                "duration_ms": duration_ms,
            },
        )
        logger.error(
            "Task %d (%s) failed unexpectedly after %.1f ms: %s | diagnostics=%s",
            task_id,
            task_name,
            duration_ms,
            safe_error_message(exc),
            wrapped.to_log_dict(),
        )
        raise wrapped from exc

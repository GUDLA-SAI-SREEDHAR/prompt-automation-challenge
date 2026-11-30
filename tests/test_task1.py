"""Tests for Task 1: Medium-Criticality E-Commerce Automation."""

from __future__ import annotations

from langchain_core.runnables import RunnableLambda

from src.chains.ecommerce import build_mock_ecommerce_analysis, run_ecommerce_chain
from src.config import Settings
from src.exceptions import StructuredOutputError
from src.prompts import DEFAULT_TASK1_QUESTION, build_task1_prompt


def test_task1_prompt_contains_all_nine_engineering_sections() -> None:
    prompt = build_task1_prompt()
    messages = prompt.format_messages(
        task_question=DEFAULT_TASK1_QUESTION,
        wrapped_user_input="<untrusted_user_input>Retail focus</untrusted_user_input>",
    )
    system_text = messages[0].content
    for section in (
        "1. ROLE:",
        "2. CONTEXT:",
        "3. OBJECTIVE:",
        "4. DETAILED TASK REQUIREMENTS:",
        "5. DOMAIN-SPECIFIC CONSTRAINTS:",
        "6. ACCURACY REQUIREMENTS:",
        "7. OUTPUT SCHEMA:",
        "8. VALIDATION REQUIREMENTS:",
        "9. COMPLETENESS CHECKLIST:",
    ):
        assert section in system_text


def test_task1_mock_execution_passes_and_records_metrics() -> None:
    settings = Settings()
    result = run_ecommerce_chain(settings, mock=True)
    assert result.analysis.criticality_level == "medium"
    assert len(result.analysis.use_cases) >= 5
    assert len(result.analysis.risks) >= 5
    assert result.metric.execution_mode == "mock"
    assert result.metric.api_status == "mock_not_called"
    assert result.metric.validation_status == "passed"


def test_task1_rejects_malformed_llm_output() -> None:
    settings = Settings(max_retries=0)
    malformed_chain = RunnableLambda(
        lambda _: {
            "raw": None,
            "parsed": None,
            "parsing_error": ValueError("Invalid JSON from model"),
        }
    )
    try:
        run_ecommerce_chain(settings, mock=False, chain_override=malformed_chain)
        raise AssertionError("Expected StructuredOutputError")
    except StructuredOutputError as exc:
        assert "Structured output parsing failed" in str(exc)


def test_task1_accepts_valid_lcel_include_raw_output() -> None:
    settings = Settings(max_retries=0)
    expected = build_mock_ecommerce_analysis(DEFAULT_TASK1_QUESTION)

    class FakeRaw:
        usage_metadata = {"input_tokens": 120, "output_tokens": 450, "total_tokens": 570}

    valid_chain = RunnableLambda(
        lambda _: {"raw": FakeRaw(), "parsed": expected, "parsing_error": None}
    )
    result = run_ecommerce_chain(settings, mock=False, chain_override=valid_chain)
    assert result.metric.api_status == "success"
    assert result.metric.token_usage is not None
    assert result.metric.token_usage.total_tokens == 570

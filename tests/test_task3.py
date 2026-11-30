"""Tests for Task 3: Quantum Computing vs. AI Across Criticality Levels."""

from __future__ import annotations

from langchain_core.runnables import RunnableLambda

from src.chains.quantum import build_mock_quantum_analysis, run_quantum_chain
from src.config import Settings
from src.exceptions import StructuredOutputError
from src.prompts import DEFAULT_TASK3_QUESTION, build_task3_prompt


def test_task3_prompt_includes_scientific_accuracy_and_five_dimensions() -> None:
    prompt = build_task3_prompt()
    messages = prompt.format_messages(
        task_question=DEFAULT_TASK3_QUESTION,
        wrapped_user_input="<untrusted_user_input>Enterprise optimization</untrusted_user_input>",
    )
    system_text = messages[0].content
    assert "EXACTLY 5 structured comparison dimensions" in system_text
    assert "Never claim quantum computers" in system_text
    assert "sorting" in system_text.lower()


def test_task3_mock_execution_covers_all_required_concepts() -> None:
    settings = Settings()
    result = run_quantum_chain(settings, mock=True)
    analysis = result.analysis

    assert analysis.universally_outperforms_classical is False
    assert len(analysis.comparison_dimensions) == 5
    assert len(analysis.quantum_fundamentals.quantum_algorithms) >= 3
    assert len(analysis.quantum_fundamentals.hardware_limitations) >= 4
    assert len(analysis.low_criticality_applications) >= 2
    assert len(analysis.medium_criticality_applications) >= 2
    assert len(analysis.high_criticality_research_applications) >= 2
    assert all(
        app.research_or_decision_support_only is True
        for app in analysis.high_criticality_research_applications
    )
    ordinary = analysis.why_classical_remains_optimal_for_ordinary_tasks.lower()
    assert "text" in ordinary
    assert "sort" in ordinary


def test_task3_rejects_malformed_llm_output() -> None:
    settings = Settings(max_retries=0)
    bad_chain = RunnableLambda(lambda _: "plain text instead of structured dict")
    try:
        run_quantum_chain(settings, mock=False, chain_override=bad_chain)
        raise AssertionError("Expected StructuredOutputError")
    except StructuredOutputError as exc:
        assert "Unexpected output type" in str(exc)

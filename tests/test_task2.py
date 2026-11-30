"""Tests for Task 2: High-Criticality Medical Automation."""

from __future__ import annotations

from langchain_core.runnables import RunnableLambda

from src.chains.medical import build_mock_medical_analysis, run_medical_chain
from src.config import Settings
from src.exceptions import StructuredOutputError
from src.prompts import DEFAULT_TASK2_QUESTION, build_task2_prompt


def test_task2_prompt_enforces_non_autonomous_doctor_in_the_loop_constraints() -> None:
    prompt = build_task2_prompt()
    messages = prompt.format_messages(
        task_question=DEFAULT_TASK2_QUESTION,
        wrapped_user_input="<untrusted_user_input>Hospital ICU context</untrusted_user_input>",
    )
    system_text = messages[0].content
    assert "EXACTLY 5 advantages" in system_text
    assert "EXACTLY 5 disadvantages" in system_text
    assert "NEVER position AI as an autonomous replacement for doctors" in system_text
    assert "Doctor-in-the-Loop" in system_text


def test_task2_mock_execution_validates_exact_five_points_and_safety_architecture() -> None:
    settings = Settings()
    result = run_medical_chain(settings, mock=True)
    analysis = result.analysis

    assert analysis.criticality_level == "high"
    assert analysis.can_safely_automate_autonomously is False
    assert len(analysis.advantages) == 5
    assert len(analysis.disadvantages) == 5
    assert len(analysis.doctor_in_the_loop_architecture.human_verification_gates) >= 3
    assert "escalation" in analysis.doctor_in_the_loop_architecture.emergency_escalation_protocol.lower()
    assert "validation" in analysis.doctor_in_the_loop_architecture.clinical_validation_requirements.lower() or "trials" in analysis.doctor_in_the_loop_architecture.clinical_validation_requirements.lower()


def test_task2_rejects_malformed_or_non_compliant_llm_output() -> None:
    settings = Settings(max_retries=0)
    bad_payload = build_mock_medical_analysis(DEFAULT_TASK2_QUESTION).model_dump()
    bad_payload["advantages"] = bad_payload["advantages"][:4]  # violates exact 5 rule

    bad_chain = RunnableLambda(
        lambda _: {"raw": None, "parsed": bad_payload, "parsing_error": None}
    )
    try:
        run_medical_chain(settings, mock=False, chain_override=bad_chain)
        raise AssertionError("Expected StructuredOutputError")
    except StructuredOutputError as exc:
        assert "Pydantic validation failed" in str(exc)

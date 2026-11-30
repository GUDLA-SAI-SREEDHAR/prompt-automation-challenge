"""Unit tests for Pydantic v2 schema invariants across Tasks 1, 2, and 3."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from src.chains.ecommerce import build_mock_ecommerce_analysis
from src.chains.medical import build_mock_medical_analysis
from src.chains.quantum import build_mock_quantum_analysis
from src.prompts import DEFAULT_TASK1_QUESTION, DEFAULT_TASK2_QUESTION, DEFAULT_TASK3_QUESTION
from src.schemas import (
    ComparisonDimension,
    EcommerceAutomationAnalysis,
    MedicalAutomationAnalysis,
    MedicalPoint,
    QuantumVsAIAnalysis,
)


def test_task1_schema_valid_and_minimum_counts() -> None:
    model = build_mock_ecommerce_analysis(DEFAULT_TASK1_QUESTION)
    assert model.criticality_level == "medium"
    assert len(model.use_cases) >= 5
    assert len(model.risks) >= 5
    assert len(model.human_approval_mechanisms) >= 2


def test_task1_schema_rejects_fewer_than_five_use_cases_or_risks() -> None:
    payload = build_mock_ecommerce_analysis(DEFAULT_TASK1_QUESTION).model_dump()
    payload["use_cases"] = payload["use_cases"][:4]
    with pytest.raises(ValidationError):
        EcommerceAutomationAnalysis.model_validate(payload)

    payload2 = build_mock_ecommerce_analysis(DEFAULT_TASK1_QUESTION).model_dump()
    payload2["risks"] = payload2["risks"][:3]
    with pytest.raises(ValidationError):
        EcommerceAutomationAnalysis.model_validate(payload2)


def test_task2_schema_requires_exact_five_advantages_and_disadvantages() -> None:
    model = build_mock_medical_analysis(DEFAULT_TASK2_QUESTION)
    assert model.criticality_level == "high"
    assert model.can_safely_automate_autonomously is False
    assert len(model.advantages) == 5
    assert len(model.disadvantages) == 5

    # Fewer than 5 advantages must fail
    too_few_adv = model.model_dump()
    too_few_adv["advantages"] = too_few_adv["advantages"][:4]
    with pytest.raises(ValidationError):
        MedicalAutomationAnalysis.model_validate(too_few_adv)

    # More than 5 advantages must fail
    too_many_adv = model.model_dump()
    too_many_adv["advantages"].append(
        MedicalPoint(
            title="Extra Advantage",
            explanation="Should trigger max_length=5 validation error in Pydantic.",
            clinical_context="Outpatient clinic triage workflow.",
        ).model_dump()
    )
    with pytest.raises(ValidationError):
        MedicalAutomationAnalysis.model_validate(too_many_adv)

    # Fewer than 5 disadvantages must fail
    too_few_dis = model.model_dump()
    too_few_dis["disadvantages"] = too_few_dis["disadvantages"][:4]
    with pytest.raises(ValidationError):
        MedicalAutomationAnalysis.model_validate(too_few_dis)

    # More than 5 disadvantages must fail
    too_many_dis = model.model_dump()
    too_many_dis["disadvantages"].append(
        MedicalPoint(
            title="Extra Disadvantage",
            explanation="Should trigger max_length=5 validation error in Pydantic.",
            clinical_context="Inpatient ICU monitoring workflow.",
        ).model_dump()
    )
    with pytest.raises(ValidationError):
        MedicalAutomationAnalysis.model_validate(too_many_dis)


def test_task2_schema_forbids_autonomous_doctor_replacement() -> None:
    payload = build_mock_medical_analysis(DEFAULT_TASK2_QUESTION).model_dump()
    payload["can_safely_automate_autonomously"] = True
    with pytest.raises(ValidationError):
        MedicalAutomationAnalysis.model_validate(payload)

    payload2 = build_mock_medical_analysis(DEFAULT_TASK2_QUESTION).model_dump()
    payload2["final_conclusion"] = "AI safely replaces doctors completely in emergency care."
    with pytest.raises(ValidationError):
        MedicalAutomationAnalysis.model_validate(payload2)


def test_task3_schema_requires_exact_five_comparison_dimensions_and_caveats() -> None:
    model = build_mock_quantum_analysis(DEFAULT_TASK3_QUESTION)
    assert model.universally_outperforms_classical is False
    assert len(model.comparison_dimensions) == 5
    assert all(
        app.research_or_decision_support_only is True
        for app in model.high_criticality_research_applications
    )

    # Fewer than 5 dimensions must fail
    too_few = model.model_dump()
    too_few["comparison_dimensions"] = too_few["comparison_dimensions"][:4]
    with pytest.raises(ValidationError):
        QuantumVsAIAnalysis.model_validate(too_few)

    # More than 5 dimensions must fail
    too_many = model.model_dump()
    too_many["comparison_dimensions"].append(
        ComparisonDimension(
            dimension="Extra Dimension",
            classical_computing="Deterministic classical logic.",
            classical_ai_ml="Statistical GPU inference.",
            quantum_computing="Probabilistic quantum circuit.",
            verdict="Should exceed 5-dimension limit.",
        ).model_dump()
    )
    with pytest.raises(ValidationError):
        QuantumVsAIAnalysis.model_validate(too_many)

    # Claiming universal quantum superiority must fail
    universal = model.model_dump()
    universal["universally_outperforms_classical"] = True
    with pytest.raises(ValidationError):
        QuantumVsAIAnalysis.model_validate(universal)

    # Omitting sorting/text explanation must fail
    no_sort = model.model_dump()
    no_sort["why_classical_remains_optimal_for_ordinary_tasks"] = (
        "Classical silicon systems remain practical for general everyday workloads."
    )
    with pytest.raises(ValidationError):
        QuantumVsAIAnalysis.model_validate(no_sort)

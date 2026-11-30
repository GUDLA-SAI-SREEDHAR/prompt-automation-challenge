"""Pydantic v2 structured output schemas for all three ANITS challenge tasks and metrics."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Literal, Optional

from pydantic import BaseModel, Field, field_validator, model_validator


def _non_empty(value: str, field_name: str = "field") -> str:
    cleaned = value.strip()
    if not cleaned:
        raise ValueError(f"{field_name} must not be empty or whitespace.")
    return cleaned


# ==============================================================================
# TASK 1: E-COMMERCE AUTOMATION (MEDIUM CRITICALITY)
# ==============================================================================


class FeasibilityAssessment(BaseModel):
    """Feasibility analysis for medium-criticality e-commerce AI automation."""

    verdict: Literal["feasible_with_guardrails", "partially_feasible", "not_feasible"] = Field(
        description="Overall technical and operational feasibility verdict."
    )
    readiness_score: int = Field(
        ge=1,
        le=10,
        description="Operational readiness score from 1 (low) to 10 (high).",
    )
    summary: str = Field(min_length=40, description="Concise feasibility summary.")
    prerequisites: list[str] = Field(
        min_length=3,
        description="Required data, integration, and guardrail prerequisites.",
    )


class EcommerceUseCase(BaseModel):
    """Concrete medium-criticality e-commerce automation use case."""

    name: str = Field(min_length=5, description="Short name of the use case.")
    workflow_area: str = Field(min_length=3, description="Domain area (e.g., Support, Pricing, Catalog).")
    description: str = Field(min_length=30, description="How AI automates the workflow.")
    automation_boundary: str = Field(
        min_length=20,
        description="Boundary separating automated execution from human review.",
    )
    expected_benefit: str = Field(min_length=15, description="Measurable operational benefit.")


class EcommerceRisk(BaseModel):
    """Operational, financial, or security risk of e-commerce AI automation."""

    risk_name: str = Field(min_length=5, description="Short risk title.")
    category: Literal["financial", "security", "customer_trust", "operational", "compliance"] = Field(
        description="Primary risk category."
    )
    impact_severity: Literal["low", "medium", "high"] = Field(
        description="Severity of impact if the risk materializes."
    )
    impact_description: str = Field(min_length=25, description="Concrete impact on business or customers.")
    mitigation_strategy: str = Field(min_length=25, description="Actionable technical or process mitigation.")


class HumanApprovalMechanism(BaseModel):
    """Human-in-the-loop approval gate for medium-criticality actions."""

    mechanism_name: str = Field(min_length=5, description="Name of the approval control.")
    trigger_condition: str = Field(min_length=15, description="Condition that escalates to human approval.")
    approver_role: str = Field(min_length=3, description="Responsible human role.")
    fallback_behavior: str = Field(min_length=15, description="Safe fallback if approval times out or fails.")


class RealWorldExample(BaseModel):
    """Grounded real-world e-commerce automation deployment example."""

    organization_or_platform: str = Field(min_length=3, description="Company or industry platform example.")
    automated_workflow: str = Field(min_length=25, description="Specific medium-criticality workflow automated.")
    human_oversight_model: str = Field(min_length=20, description="How human oversight was integrated.")
    observed_outcome: str = Field(min_length=25, description="Practical outcome and operational lesson.")


class EcommerceAutomationAnalysis(BaseModel):
    """Structured response for Task 1: Medium-criticality E-Commerce Automation."""

    task_question: str = Field(min_length=15, description="Original challenge question for Task 1.")
    criticality_level: Literal["medium"] = Field(default="medium")
    can_automate_with_ai: bool = Field(
        description="Whether medium-criticality e-commerce tasks can be automated with AI."
    )
    executive_summary: str = Field(min_length=60, description="Executive summary of findings.")
    feasibility_assessment: FeasibilityAssessment
    use_cases: list[EcommerceUseCase] = Field(
        min_length=5,
        description="At least five concrete medium-criticality e-commerce AI use cases.",
    )
    risks: list[EcommerceRisk] = Field(
        min_length=5,
        description="At least five distinct risks with impact and mitigation strategies.",
    )
    human_approval_mechanisms: list[HumanApprovalMechanism] = Field(
        min_length=2,
        description="Human approval and escalation mechanisms.",
    )
    real_world_example: RealWorldExample
    final_recommendation: str = Field(min_length=50, description="Actionable final recommendation.")

    @field_validator("task_question", "executive_summary", "final_recommendation")
    @classmethod
    def check_non_empty(cls, value: str) -> str:
        return _non_empty(value)


# ==============================================================================
# TASK 2: MEDICAL AUTOMATION (HIGH CRITICALITY)
# ==============================================================================


class MedicalPoint(BaseModel):
    """Single advantage or disadvantage of AI in high-criticality medical workflows."""

    title: str = Field(min_length=5, description="Concise title of the advantage or disadvantage.")
    explanation: str = Field(min_length=30, description="Detailed clinical/technical explanation.")
    clinical_context: str = Field(min_length=20, description="Specific healthcare workflow illustration.")


class MedicalRisk(BaseModel):
    """High-criticality clinical or patient-safety risk."""

    risk_name: str = Field(min_length=5)
    patient_safety_impact: str = Field(min_length=25)
    mitigation_control: str = Field(min_length=25)


class HallucinationAndBiasAnalysis(BaseModel):
    """Analysis of LLM/ML hallucinations and demographic/clinical bias."""

    hallucination_risks: str = Field(min_length=40, description="How fabricated clinical facts or citations arise.")
    algorithmic_bias_sources: str = Field(min_length=40, description="Dataset skew, underrepresentation, and label bias.")
    clinical_harm_potential: str = Field(min_length=30, description="Diagnostic or triage inequities caused by bias.")
    mitigation_controls: list[str] = Field(min_length=3, description="Grounding, uncertainty scoring, and subgroup audits.")


class DataPrivacyAnalysis(BaseModel):
    """Healthcare data privacy, security, and regulatory governance analysis."""

    sensitive_data_challenges: str = Field(min_length=35, description="PHI/PII exposure and prompt/training leakage risks.")
    regulatory_frameworks: list[str] = Field(
        min_length=2,
        description="Applicable standards (e.g., HIPAA, GDPR, SaMD / FDA guidelines).",
    )
    technical_safeguards: list[str] = Field(
        min_length=3,
        description="De-identification, encryption, RBAC, zero-retention APIs, and audit trails.",
    )


class DoctorInTheLoopArchitecture(BaseModel):
    """Mandatory clinician-supervised architecture for medical AI."""

    architecture_overview: str = Field(min_length=50, description="End-to-end assistive system architecture.")
    human_verification_gates: list[str] = Field(
        min_length=3,
        description="Mandatory physician review checkpoints before any clinical action.",
    )
    emergency_escalation_protocol: str = Field(
        min_length=40,
        description="Immediate escalation rules for critical vitals, uncertainty, or red-flag symptoms.",
    )
    clinical_validation_requirements: str = Field(
        min_length=40,
        description="Retrospective/prospective trials, shadow deployment, and continuous drift monitoring.",
    )


class MedicalAutomationAnalysis(BaseModel):
    """Structured response for Task 2: High-criticality Medical Automation."""

    task_question: str = Field(min_length=15, description="Original challenge question for Task 2.")
    criticality_level: Literal["high"] = Field(default="high")
    can_safely_automate_autonomously: bool = Field(
        default=False,
        description="Must be False: high-criticality medical tasks cannot safely replace clinicians autonomously.",
    )
    safe_role_summary: str = Field(
        min_length=40,
        description="Positioning of AI strictly as clinician-supervised decision support.",
    )
    executive_summary: str = Field(min_length=60, description="Executive summary of medical automation safety.")
    advantages: list[MedicalPoint] = Field(
        min_length=5,
        max_length=5,
        description="Exactly five advantages of assistive AI in healthcare.",
    )
    disadvantages: list[MedicalPoint] = Field(
        min_length=5,
        max_length=5,
        description="Exactly five disadvantages/limitations of AI in healthcare.",
    )
    medical_ai_risks: list[MedicalRisk] = Field(
        min_length=4,
        description="Core patient-safety and clinical operational risks.",
    )
    hallucination_and_bias: HallucinationAndBiasAnalysis
    data_privacy: DataPrivacyAnalysis
    doctor_in_the_loop_architecture: DoctorInTheLoopArchitecture
    final_conclusion: str = Field(min_length=50, description="Clear final safety conclusion.")

    @model_validator(mode="after")
    def enforce_medical_safety_invariants(self) -> "MedicalAutomationAnalysis":
        if self.can_safely_automate_autonomously is not False:
            raise ValueError(
                "Medical AI must NEVER be positioned as safe for autonomous replacement of doctors "
                "(can_safely_automate_autonomously must be False)."
            )
        if len(self.advantages) != 5:
            raise ValueError(f"Exactly 5 medical advantages are required, got {len(self.advantages)}.")
        if len(self.disadvantages) != 5:
            raise ValueError(f"Exactly 5 medical disadvantages are required, got {len(self.disadvantages)}.")

        forbidden_phrases = (
            "replaces doctors",
            "replace doctors completely",
            "fully autonomous diagnosis without physicians",
            "no need for human doctors",
        )
        combined = f"{self.safe_role_summary} {self.final_conclusion}".lower()
        for phrase in forbidden_phrases:
            if phrase in combined:
                raise ValueError(
                    f"Medical conclusion violates clinical safety invariant by stating '{phrase}'."
                )
        return self


# ==============================================================================
# TASK 3: QUANTUM COMPUTING VS AI ACROSS CRITICALITY LEVELS
# ==============================================================================


class QuantumAlgorithmSummary(BaseModel):
    """Summary of a canonical quantum algorithm and its scope."""

    algorithm_name: str = Field(min_length=3, description="Algorithm name (e.g., Shor, Grover, QAOA/VQE).")
    problem_domain: str = Field(min_length=10, description="Problem class targeted.")
    theoretical_speedup: str = Field(min_length=10, description="Quadratic, exponential, or heuristic speedup scope.")
    practical_caveat: str = Field(min_length=20, description="Hardware or input/output bottleneck limiting near-term use.")


class QuantumFundamentals(BaseModel):
    """Core quantum computing principles and physical hardware constraints."""

    classical_bits_vs_qubits: str = Field(min_length=40)
    superposition: str = Field(min_length=40)
    entanglement: str = Field(min_length=40)
    quantum_interference: str = Field(min_length=40)
    quantum_algorithms: list[QuantumAlgorithmSummary] = Field(min_length=3)
    hardware_limitations: list[str] = Field(
        min_length=4,
        description="Physical limits (decoherence, gate noise, error correction overhead, cryogenic scaling).",
    )


class CriticalityApplication(BaseModel):
    """Application assessment at a given criticality tier."""

    application_name: str = Field(min_length=5)
    suitability: str = Field(min_length=20, description="Role of quantum vs classical/AI methods.")
    key_constraint: str = Field(min_length=20, description="Primary limitation or operational guardrail.")


class HighCriticalityResearchApplication(BaseModel):
    """High-criticality quantum application strictly scoped to research/decision-support."""

    application_name: str = Field(min_length=5)
    research_or_decision_support_only: bool = Field(
        default=True,
        description="Must be True: high-criticality quantum apps are research/decision-support only.",
    )
    scientific_value: str = Field(min_length=25)
    why_not_autonomous: str = Field(
        min_length=25,
        description="Why NISQ noise, probabilistic measurement, and verification limits preclude autonomous safety.",
    )

    @model_validator(mode="after")
    def verify_non_autonomous(self) -> "HighCriticalityResearchApplication":
        if self.research_or_decision_support_only is not True:
            raise ValueError(
                "High-criticality quantum applications must be treated as research/decision-support only."
            )
        return self


class ComparisonDimension(BaseModel):
    """Single structured comparison dimension between classical computing, AI/ML, and quantum computing."""

    dimension: str = Field(min_length=4, description="Comparison dimension title.")
    classical_computing: str = Field(min_length=20)
    classical_ai_ml: str = Field(min_length=20)
    quantum_computing: str = Field(min_length=20)
    verdict: str = Field(min_length=15)


class HybridQuantumClassicalAnalysis(BaseModel):
    """Analysis of hybrid quantum-classical workflows and their real-world limits."""

    architecture_pattern: str = Field(min_length=40)
    candidate_workloads: list[str] = Field(min_length=3)
    limitations: list[str] = Field(min_length=3)


class QuantumVsAIAnalysis(BaseModel):
    """Structured response for Task 3: Quantum Computing vs AI across criticality levels."""

    task_question: str = Field(min_length=15, description="Original challenge question for Task 3.")
    executive_summary: str = Field(min_length=60)
    universally_outperforms_classical: bool = Field(
        default=False,
        description="Must be False: quantum computers do not universally outperform classical computers.",
    )
    quantum_fundamentals: QuantumFundamentals
    low_criticality_applications: list[CriticalityApplication] = Field(min_length=2)
    medium_criticality_applications: list[CriticalityApplication] = Field(min_length=2)
    high_criticality_research_applications: list[HighCriticalityResearchApplication] = Field(min_length=2)
    comparison_dimensions: list[ComparisonDimension] = Field(
        min_length=5,
        max_length=5,
        description="Exactly five comparison dimensions across Classical, AI/ML, and Quantum paradigms.",
    )
    why_classical_remains_optimal_for_ordinary_tasks: str = Field(
        min_length=50,
        description="Explains why ordinary text processing, CRUD, and sorting remain on classical computers.",
    )
    hybrid_quantum_classical_approaches: HybridQuantumClassicalAnalysis
    final_conclusion: str = Field(min_length=50)

    @model_validator(mode="after")
    def enforce_quantum_accuracy_invariants(self) -> "QuantumVsAIAnalysis":
        if self.universally_outperforms_classical is not False:
            raise ValueError(
                "universally_outperforms_classical must be False; quantum computers only offer "
                "speedups for specialized mathematical structures."
            )
        if len(self.comparison_dimensions) != 5:
            raise ValueError(
                f"Exactly 5 comparison dimensions are required, got {len(self.comparison_dimensions)}."
            )
        text_lower = self.why_classical_remains_optimal_for_ordinary_tasks.lower()
        if "sort" not in text_lower or ("text" not in text_lower and "string" not in text_lower):
            raise ValueError(
                "why_classical_remains_optimal_for_ordinary_tasks must explicitly address "
                "ordinary text processing and sorting."
            )
        return self


# ==============================================================================
# METRICS & SUBMISSION PACKAGE SCHEMAS
# ==============================================================================


class TokenUsage(BaseModel):
    """Observed token usage metadata from LLM response when available."""

    input_tokens: Optional[int] = Field(default=None, ge=0)
    output_tokens: Optional[int] = Field(default=None, ge=0)
    total_tokens: Optional[int] = Field(default=None, ge=0)


class TaskExecutionMetric(BaseModel):
    """Performance and reliability metrics for one task execution."""

    task_id: int = Field(ge=1, le=3)
    task_name: str
    model_name: str
    execution_mode: Literal["live", "mock"]
    execution_duration_ms: float = Field(ge=0.0)
    token_usage: Optional[TokenUsage] = None
    retry_count: int = Field(ge=0)
    cache_hit: bool = Field(default=False)
    phase_timings_ms: dict[str, float] = Field(default_factory=dict)
    api_status: Literal["success", "failed", "mock_not_called"]
    validation_status: Literal["passed", "failed", "not_run"]
    error_message: Optional[str] = None
    timestamp_utc: str = Field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat()
    )


class ExecutionMetricsReport(BaseModel):
    """Aggregated metrics report persisted to reports/execution_metrics.json."""

    run_id: str
    started_at_utc: str
    completed_at_utc: str
    total_duration_ms: float = Field(ge=0.0)
    execution_strategy: Literal["parallel", "sequential"] = "parallel"
    cache_hits: int = Field(default=0, ge=0)
    tasks: list[TaskExecutionMetric]


class SubmissionPackage(BaseModel):
    """Complete JSON package combining all executed task analyses and metrics."""

    project_name: str = "ANITS Prompt Automation Challenge"
    version: str = "1.0.0"
    generated_at_utc: str = Field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat()
    )
    execution_mode: Literal["live", "mock", "mixed"]
    model_name: str
    tasks_completed: list[int]
    task1_ecommerce: Optional[EcommerceAutomationAnalysis] = None
    task2_medical: Optional[MedicalAutomationAnalysis] = None
    task3_quantum: Optional[QuantumVsAIAnalysis] = None
    metrics: ExecutionMetricsReport

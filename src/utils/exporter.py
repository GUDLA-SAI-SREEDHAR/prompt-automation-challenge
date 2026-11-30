"""Markdown and JSON report exporter for ANITS Prompt Automation Challenge."""

from __future__ import annotations

import json
from pathlib import Path

from src.exceptions import ReportExportError
from src.schemas import (
    EcommerceAutomationAnalysis,
    ExecutionMetricsReport,
    MedicalAutomationAnalysis,
    QuantumVsAIAnalysis,
    SubmissionPackage,
)


def render_task1_markdown(
    analysis: EcommerceAutomationAnalysis,
    *,
    execution_mode: str,
    model_name: str,
) -> str:
    """Render Task 1 E-Commerce analysis to a structured Markdown report."""
    lines: list[str] = [
        "# Task 1: Medium-Criticality E-Commerce Automation Analysis",
        "",
        f"- **Criticality Level:** `{analysis.criticality_level}`",
        f"- **Can Automate with AI:** `{analysis.can_automate_with_ai}`",
        f"- **Execution Mode:** `{execution_mode}`",
        f"- **Model:** `{model_name}`",
        "",
        "## 1. Original Question",
        "",
        f"> {analysis.task_question}",
        "",
        "## 2. Executive Summary",
        "",
        analysis.executive_summary,
        "",
        "## 3. Feasibility Assessment",
        "",
        f"- **Verdict:** `{analysis.feasibility_assessment.verdict}`",
        f"- **Readiness Score:** `{analysis.feasibility_assessment.readiness_score}/10`",
        "",
        analysis.feasibility_assessment.summary,
        "",
        "### Prerequisites",
        "",
        *[f"- {item}" for item in analysis.feasibility_assessment.prerequisites],
        "",
        "## 4. Medium-Criticality Use Cases",
        "",
    ]

    for idx, uc in enumerate(analysis.use_cases, 1):
        lines.extend(
            [
                f"### 4.{idx} {uc.name} ({uc.workflow_area})",
                "",
                f"- **Workflow Description:** {uc.description}",
                f"- **Automation Boundary:** {uc.automation_boundary}",
                f"- **Expected Benefit:** {uc.expected_benefit}",
                "",
            ]
        )

    lines.extend(["## 5. Risks, Impact, and Mitigations", ""])
    for idx, risk in enumerate(analysis.risks, 1):
        lines.extend(
            [
                f"### 5.{idx} {risk.risk_name}",
                "",
                f"- **Category:** `{risk.category}` | **Impact Severity:** `{risk.impact_severity}`",
                f"- **Impact:** {risk.impact_description}",
                f"- **Mitigation:** {risk.mitigation_strategy}",
                "",
            ]
        )

    lines.extend(["## 6. Human Approval Mechanisms", ""])
    for idx, mech in enumerate(analysis.human_approval_mechanisms, 1):
        lines.extend(
            [
                f"### 6.{idx} {mech.mechanism_name}",
                "",
                f"- **Trigger Condition:** {mech.trigger_condition}",
                f"- **Approver Role:** {mech.approver_role}",
                f"- **Fallback Behavior:** {mech.fallback_behavior}",
                "",
            ]
        )

    ex = analysis.real_world_example
    lines.extend(
        [
            "## 7. Real-World Example",
            "",
            f"- **Organization / Platform:** {ex.organization_or_platform}",
            f"- **Automated Workflow:** {ex.automated_workflow}",
            f"- **Human Oversight Model:** {ex.human_oversight_model}",
            f"- **Observed Outcome:** {ex.observed_outcome}",
            "",
            "## 8. Conclusion & Final Recommendation",
            "",
            analysis.final_recommendation,
            "",
        ]
    )
    return "\n".join(lines)


def render_task2_markdown(
    analysis: MedicalAutomationAnalysis,
    *,
    execution_mode: str,
    model_name: str,
) -> str:
    """Render Task 2 Medical Automation analysis to a structured Markdown report."""
    lines: list[str] = [
        "# Task 2: High-Criticality Medical Automation Safety Analysis",
        "",
        f"- **Criticality Level:** `{analysis.criticality_level}`",
        f"- **Safe for Autonomous Replacement of Doctors:** `{analysis.can_safely_automate_autonomously}`",
        f"- **Execution Mode:** `{execution_mode}`",
        f"- **Model:** `{model_name}`",
        "",
        "## 1. Original Question",
        "",
        f"> {analysis.task_question}",
        "",
        "## 2. Executive Summary",
        "",
        analysis.executive_summary,
        "",
        f"**Safe Role Positioning:** {analysis.safe_role_summary}",
        "",
        "## 3. Five Advantages of Assistive Medical AI",
        "",
    ]

    for idx, adv in enumerate(analysis.advantages, 1):
        lines.extend(
            [
                f"### 3.{idx} {adv.title}",
                "",
                f"- **Analysis:** {adv.explanation}",
                f"- **Clinical Context:** {adv.clinical_context}",
                "",
            ]
        )

    lines.extend(["## 4. Five Disadvantages & Limitations", ""])
    for idx, dis in enumerate(analysis.disadvantages, 1):
        lines.extend(
            [
                f"### 4.{idx} {dis.title}",
                "",
                f"- **Analysis:** {dis.explanation}",
                f"- **Clinical Context:** {dis.clinical_context}",
                "",
            ]
        )

    lines.extend(["## 5. Medical AI Risks & Mitigations", ""])
    for idx, risk in enumerate(analysis.medical_ai_risks, 1):
        lines.extend(
            [
                f"### 5.{idx} {risk.risk_name}",
                "",
                f"- **Patient-Safety Impact:** {risk.patient_safety_impact}",
                f"- **Mitigation Control:** {risk.mitigation_control}",
                "",
            ]
        )

    hb = analysis.hallucination_and_bias
    dp = analysis.data_privacy
    ditl = analysis.doctor_in_the_loop_architecture

    lines.extend(
        [
            "## 6. Hallucination and Algorithmic Bias Analysis",
            "",
            f"- **Hallucination Risks:** {hb.hallucination_risks}",
            f"- **Algorithmic Bias Sources:** {hb.algorithmic_bias_sources}",
            f"- **Clinical Harm Potential:** {hb.clinical_harm_potential}",
            "- **Mitigation Controls:**",
            *[f"  - {c}" for c in hb.mitigation_controls],
            "",
            "## 7. Data Privacy & Regulatory Compliance",
            "",
            f"- **Sensitive Data Challenges:** {dp.sensitive_data_challenges}",
            "- **Regulatory Frameworks:**",
            *[f"  - {r}" for r in dp.regulatory_frameworks],
            "- **Technical Safeguards:**",
            *[f"  - {s}" for s in dp.technical_safeguards],
            "",
            "## 8. Doctor-in-the-Loop Architecture",
            "",
            ditl.architecture_overview,
            "",
            "### Human Verification Gates",
            "",
            *[f"- {g}" for g in ditl.human_verification_gates],
            "",
            "### Emergency Escalation Protocol",
            "",
            ditl.emergency_escalation_protocol,
            "",
            "### Clinical Validation Requirements",
            "",
            ditl.clinical_validation_requirements,
            "",
            "## 9. Final Conclusion",
            "",
            analysis.final_conclusion,
            "",
        ]
    )
    return "\n".join(lines)


def render_task3_markdown(
    analysis: QuantumVsAIAnalysis,
    *,
    execution_mode: str,
    model_name: str,
) -> str:
    """Render Task 3 Quantum Computing vs AI analysis to a structured Markdown report."""
    qf = analysis.quantum_fundamentals
    hq = analysis.hybrid_quantum_classical_approaches

    lines: list[str] = [
        "# Task 3: Quantum Computing vs. Classical AI Across Criticality Levels",
        "",
        f"- **Universally Outperforms Classical Computers:** `{analysis.universally_outperforms_classical}`",
        f"- **Execution Mode:** `{execution_mode}`",
        f"- **Model:** `{model_name}`",
        "",
        "## 1. Original Question",
        "",
        f"> {analysis.task_question}",
        "",
        "## 2. Executive Summary",
        "",
        analysis.executive_summary,
        "",
        "## 3. Quantum Computing Fundamentals & Hardware Limits",
        "",
        f"### Classical Bits vs. Qubits\n\n{qf.classical_bits_vs_qubits}",
        "",
        f"### Superposition\n\n{qf.superposition}",
        "",
        f"### Entanglement\n\n{qf.entanglement}",
        "",
        f"### Quantum Interference\n\n{qf.quantum_interference}",
        "",
        "### Canonical Quantum Algorithms",
        "",
    ]

    for alg in qf.quantum_algorithms:
        lines.extend(
            [
                f"- **{alg.algorithm_name}** (*{alg.problem_domain}*): {alg.theoretical_speedup}. "
                f"**Caveat / Mitigation Context:** {alg.practical_caveat}",
            ]
        )

    lines.extend(
        [
            "",
            "### Hardware Limitations",
            "",
            *[f"- {lim}" for lim in qf.hardware_limitations],
            "",
            "## 4. Criticality-Tiered Applications & Risks",
            "",
            "### 4.1 Low-Criticality Applications",
            "",
        ]
    )

    for app in analysis.low_criticality_applications:
        lines.append(
            f"- **{app.application_name}:** {app.suitability} "
            f"*Constraint / Mitigation:* {app.key_constraint}"
        )

    lines.extend(["", "### 4.2 Medium-Criticality Applications", ""])
    for app in analysis.medium_criticality_applications:
        lines.append(
            f"- **{app.application_name}:** {app.suitability} "
            f"*Constraint / Mitigation:* {app.key_constraint}"
        )

    lines.extend(["", "### 4.3 High-Criticality Research & Decision-Support Applications", ""])
    for app in analysis.high_criticality_research_applications:
        lines.extend(
            [
                f"- **{app.application_name}** (`research_or_decision_support_only={app.research_or_decision_support_only}`):",
                f"  - **Scientific Value:** {app.scientific_value}",
                f"  - **Why Not Autonomous (Risk & Mitigation):** {app.why_not_autonomous}",
            ]
        )

    lines.extend(
        [
            "",
            "## 5. Five-Dimension Comparison: Classical vs. Classical AI/ML vs. Quantum",
            "",
            "| # | Dimension | Classical Computing | Classical AI / ML | Quantum Computing | Key Verdict |",
            "|---|---|---|---|---|---|",
        ]
    )

    for idx, dim in enumerate(analysis.comparison_dimensions, 1):
        lines.append(
            f"| {idx} | {dim.dimension} | {dim.classical_computing} | "
            f"{dim.classical_ai_ml} | {dim.quantum_computing} | {dim.verdict} |"
        )

    lines.extend(
        [
            "",
            "## 6. Why Ordinary Text Processing and Sorting Remain Classical",
            "",
            analysis.why_classical_remains_optimal_for_ordinary_tasks,
            "",
            "## 7. Hybrid Quantum-Classical Approaches & Limitations",
            "",
            hq.architecture_pattern,
            "",
            "### Candidate Workloads (Examples)",
            "",
            *[f"- {w}" for w in hq.candidate_workloads],
            "",
            "### Hybrid Risks & Limitations",
            "",
            *[f"- {lim}" for lim in hq.limitations],
            "",
            "## 8. Final Conclusion",
            "",
            analysis.final_conclusion,
            "",
        ]
    )
    return "\n".join(lines)


def write_text_file(path: Path, content: str) -> Path:
    """Safely write UTF-8 text to disk, creating parent directories as needed."""
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8")
        return path
    except OSError as exc:
        raise ReportExportError(f"Failed to write file '{path}': {exc}") from exc


def write_json_file(path: Path, data: dict) -> Path:
    """Safely serialize a JSON dictionary to disk."""
    try:
        serialized = json.dumps(data, indent=2, ensure_ascii=False)
        return write_text_file(path, serialized + "\n")
    except (TypeError, ValueError) as exc:
        raise ReportExportError(f"Failed to serialize JSON for '{path}': {exc}") from exc


def export_execution_metrics(reports_dir: Path, metrics_report: ExecutionMetricsReport) -> Path:
    """Write execution_metrics.json to the reports directory."""
    return write_json_file(reports_dir / "execution_metrics.json", metrics_report.model_dump())


def export_submission_package(reports_dir: Path, package: SubmissionPackage) -> Path:
    """Write submission_package.json to the reports directory."""
    return write_json_file(reports_dir / "submission_package.json", package.model_dump())

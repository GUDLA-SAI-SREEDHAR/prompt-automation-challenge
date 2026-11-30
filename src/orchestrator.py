"""End-to-end orchestration for running ANITS Prompt Automation tasks and exporting artifacts."""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

from src.chains.ecommerce import run_ecommerce_chain
from src.chains.medical import run_medical_chain
from src.chains.quantum import run_quantum_chain
from src.config import Settings
from src.exceptions import AutomationError
from src.security import safe_error_message
from src.schemas import (
    EcommerceAutomationAnalysis,
    ExecutionMetricsReport,
    MedicalAutomationAnalysis,
    QuantumVsAIAnalysis,
    SubmissionPackage,
    TaskExecutionMetric,
)
from src.utils.exporter import (
    export_execution_metrics,
    export_submission_package,
    render_task1_markdown,
    render_task2_markdown,
    render_task3_markdown,
    write_text_file,
)
from src.utils.metrics import MetricsCollector

logger = logging.getLogger("anits_automation.orchestrator")

TASK_METADATA: dict[int, tuple[str, str]] = {
    1: ("ecommerce_automation", "task1_ecommerce.md"),
    2: ("medical_automation", "task2_medical.md"),
    3: ("quantum_vs_ai", "task3_quantum.md"),
}


@dataclass
class OrchestrationResult:
    """Aggregated outcome of running one or more challenge tasks."""

    tasks_requested: list[int]
    tasks_completed: list[int] = field(default_factory=list)
    task1: Optional[EcommerceAutomationAnalysis] = None
    task2: Optional[MedicalAutomationAnalysis] = None
    task3: Optional[QuantumVsAIAnalysis] = None
    generated_files: list[Path] = field(default_factory=list)
    metrics_report: Optional[ExecutionMetricsReport] = None
    failed_task_id: Optional[int] = None
    error: Optional[AutomationError] = None


def run_tasks(
    settings: Settings,
    *,
    task_ids: list[int],
    mock: bool = False,
    user_context: Optional[str] = None,
    llm_override: Optional[Any] = None,
    chain_overrides: Optional[dict[int, Any]] = None,
) -> OrchestrationResult:
    """Execute requested challenge tasks, record metrics, and generate Markdown/JSON reports.

    If a live API call or validation fails, this function records the failure metric,
    writes `execution_metrics.json`, and raises the underlying AutomationError without
    ever falling back to mock output.
    """
    unique_tasks = list(dict.fromkeys(task_ids))
    for tid in unique_tasks:
        if tid not in TASK_METADATA:
            raise ValueError(f"Unsupported task ID: {tid}. Expected 1, 2, or 3.")

    collector = MetricsCollector()
    run_start = time.perf_counter()
    outcome = OrchestrationResult(tasks_requested=unique_tasks)
    reports_dir = settings.reports_dir
    overrides = chain_overrides or {}

    for tid in unique_tasks:
        task_name, report_filename = TASK_METADATA[tid]
        task_start = time.perf_counter()
        try:
            if tid == 1:
                res1 = run_ecommerce_chain(
                    settings,
                    user_context=user_context,
                    mock=mock,
                    llm_override=llm_override,
                    chain_override=overrides.get(1),
                )
                outcome.task1 = res1.analysis
                collector.record(res1.metric)
                md = render_task1_markdown(
                    res1.analysis,
                    execution_mode=res1.metric.execution_mode,
                    model_name=settings.gemini_model,
                )
            elif tid == 2:
                res2 = run_medical_chain(
                    settings,
                    user_context=user_context,
                    mock=mock,
                    llm_override=llm_override,
                    chain_override=overrides.get(2),
                )
                outcome.task2 = res2.analysis
                collector.record(res2.metric)
                md = render_task2_markdown(
                    res2.analysis,
                    execution_mode=res2.metric.execution_mode,
                    model_name=settings.gemini_model,
                )
            else:
                res3 = run_quantum_chain(
                    settings,
                    user_context=user_context,
                    mock=mock,
                    llm_override=llm_override,
                    chain_override=overrides.get(3),
                )
                outcome.task3 = res3.analysis
                collector.record(res3.metric)
                md = render_task3_markdown(
                    res3.analysis,
                    execution_mode=res3.metric.execution_mode,
                    model_name=settings.gemini_model,
                )

            report_path = write_text_file(reports_dir / report_filename, md)
            outcome.generated_files.append(report_path)
            outcome.tasks_completed.append(tid)
            logger.info("Exported Task %d report to %s", tid, report_path)

        except AutomationError as exc:
            elapsed_ms = round((time.perf_counter() - task_start) * 1000.0, 3)
            collector.record(
                TaskExecutionMetric(
                    task_id=tid,
                    task_name=task_name,
                    model_name=settings.gemini_model,
                    execution_mode="mock" if mock else "live",
                    execution_duration_ms=elapsed_ms,
                    token_usage=None,
                    retry_count=getattr(exc, "retry_count", 0),
                    api_status="mock_not_called" if mock else "failed",
                    validation_status="failed",
                    error_message=safe_error_message(exc),
                )
            )
            total_ms = (time.perf_counter() - run_start) * 1000.0
            metrics_report = collector.build_report(total_ms)
            outcome.metrics_report = metrics_report
            outcome.failed_task_id = tid
            outcome.error = exc
            metrics_path = export_execution_metrics(reports_dir, metrics_report)
            outcome.generated_files.append(metrics_path)
            raise

    total_ms = (time.perf_counter() - run_start) * 1000.0
    metrics_report = collector.build_report(total_ms)
    outcome.metrics_report = metrics_report

    metrics_path = export_execution_metrics(reports_dir, metrics_report)
    outcome.generated_files.append(metrics_path)

    package = SubmissionPackage(
        execution_mode="mock" if mock else "live",
        model_name=settings.gemini_model,
        tasks_completed=outcome.tasks_completed,
        task1_ecommerce=outcome.task1,
        task2_medical=outcome.task2,
        task3_quantum=outcome.task3,
        metrics=metrics_report,
    )
    package_path = export_submission_package(reports_dir, package)
    outcome.generated_files.append(package_path)
    return outcome

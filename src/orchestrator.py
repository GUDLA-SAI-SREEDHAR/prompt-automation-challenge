"""End-to-end orchestration with concurrent execution, metrics, and report export."""

from __future__ import annotations

import logging
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

from src.chains.ecommerce import run_ecommerce_chain
from src.chains.medical import run_medical_chain
from src.chains.quantum import run_quantum_chain
from src.config import Settings
from src.exceptions import AutomationError
from src.schemas import (
    EcommerceAutomationAnalysis,
    ExecutionMetricsReport,
    MedicalAutomationAnalysis,
    QuantumVsAIAnalysis,
    SubmissionPackage,
    TaskExecutionMetric,
)
from src.security import safe_error_message, validate_output_directory
from src.utils.cache import ResponseCache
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


def _execute_single_task(
    tid: int,
    *,
    settings: Settings,
    mock: bool,
    user_context: Optional[str],
    llm_override: Optional[Any],
    chain_override: Optional[Any],
    cache: Optional[ResponseCache],
) -> tuple[int, Any, TaskExecutionMetric, str]:
    """Execute one task chain and render its Markdown report."""
    if tid == 1:
        res1 = run_ecommerce_chain(
            settings,
            user_context=user_context,
            mock=mock,
            llm_override=llm_override,
            chain_override=chain_override,
        ) if cache is None else _run_with_cache(
            1, settings=settings, user_context=user_context, mock=mock,
            llm_override=llm_override, chain_override=chain_override, cache=cache,
        )
        md = render_task1_markdown(
            res1.analysis,
            execution_mode=res1.metric.execution_mode,
            model_name=settings.gemini_model,
        )
        return tid, res1.analysis, res1.metric, md

    if tid == 2:
        res2 = run_medical_chain(
            settings,
            user_context=user_context,
            mock=mock,
            llm_override=llm_override,
            chain_override=chain_override,
        ) if cache is None else _run_with_cache(
            2, settings=settings, user_context=user_context, mock=mock,
            llm_override=llm_override, chain_override=chain_override, cache=cache,
        )
        md = render_task2_markdown(
            res2.analysis,
            execution_mode=res2.metric.execution_mode,
            model_name=settings.gemini_model,
        )
        return tid, res2.analysis, res2.metric, md

    res3 = run_quantum_chain(
        settings,
        user_context=user_context,
        mock=mock,
        llm_override=llm_override,
        chain_override=chain_override,
    ) if cache is None else _run_with_cache(
        3, settings=settings, user_context=user_context, mock=mock,
        llm_override=llm_override, chain_override=chain_override, cache=cache,
    )
    md = render_task3_markdown(
        res3.analysis,
        execution_mode=res3.metric.execution_mode,
        model_name=settings.gemini_model,
    )
    return tid, res3.analysis, res3.metric, md


def _run_with_cache(
    tid: int,
    *,
    settings: Settings,
    user_context: Optional[str],
    mock: bool,
    llm_override: Optional[Any],
    chain_override: Optional[Any],
    cache: ResponseCache,
):
    """Invoke shared chain engine directly when an explicit cache object is supplied."""
    from src.chains.base import execute_structured_task
    from src.chains.ecommerce import build_mock_ecommerce_analysis
    from src.chains.medical import build_mock_medical_analysis
    from src.chains.quantum import build_mock_quantum_analysis
    from src.prompts import (
        DEFAULT_TASK1_QUESTION,
        DEFAULT_TASK2_QUESTION,
        DEFAULT_TASK3_QUESTION,
        build_task1_prompt,
        build_task2_prompt,
        build_task3_prompt,
    )
    from src.schemas import (
        EcommerceAutomationAnalysis,
        MedicalAutomationAnalysis,
        QuantumVsAIAnalysis,
    )

    dispatch = {
        1: (
            "ecommerce_automation",
            DEFAULT_TASK1_QUESTION,
            build_task1_prompt,
            EcommerceAutomationAnalysis,
            build_mock_ecommerce_analysis,
        ),
        2: (
            "medical_automation",
            DEFAULT_TASK2_QUESTION,
            build_task2_prompt,
            MedicalAutomationAnalysis,
            build_mock_medical_analysis,
        ),
        3: (
            "quantum_vs_ai",
            DEFAULT_TASK3_QUESTION,
            build_task3_prompt,
            QuantumVsAIAnalysis,
            build_mock_quantum_analysis,
        ),
    }
    task_name, question, prompt_fn, schema_cls, mock_fn = dispatch[tid]
    return execute_structured_task(
        task_id=tid,
        task_name=task_name,
        task_question=question,
        prompt=prompt_fn(),
        schema_cls=schema_cls,
        mock_factory=mock_fn,
        settings=settings,
        user_context=user_context,
        mock=mock,
        llm_override=llm_override,
        chain_override=chain_override,
        cache=cache,
    )


def run_tasks(
    settings: Settings,
    *,
    task_ids: list[int],
    mock: bool = False,
    user_context: Optional[str] = None,
    llm_override: Optional[Any] = None,
    chain_overrides: Optional[dict[int, Any]] = None,
    parallel: Optional[bool] = None,
    cache: Optional[ResponseCache] = None,
) -> OrchestrationResult:
    """Execute requested challenge tasks (concurrently by default), record metrics, and export reports.

    If a live API call or validation fails, this function records the failure metric,
    writes `execution_metrics.json`, and raises the underlying AutomationError without
    ever falling back to mock output.
    """
    unique_tasks = list(dict.fromkeys(task_ids))
    for tid in unique_tasks:
        if tid not in TASK_METADATA:
            raise ValueError(f"Unsupported task ID: {tid}. Expected 1, 2, or 3.")

    reports_dir = validate_output_directory(settings.reports_dir)
    use_parallel = settings.parallel_execution if parallel is None else parallel
    run_concurrently = use_parallel and len(unique_tasks) > 1
    strategy = "parallel" if run_concurrently else "sequential"

    collector = MetricsCollector(execution_strategy=strategy)
    run_start = time.perf_counter()
    outcome = OrchestrationResult(tasks_requested=unique_tasks)
    overrides = chain_overrides or {}

    results_by_id: dict[int, tuple[Any, TaskExecutionMetric, str]] = {}
    first_error: Optional[tuple[int, AutomationError]] = None

    if run_concurrently:
        workers = min(settings.max_workers, len(unique_tasks))
        logger.info("Executing tasks %s concurrently using %d workers.", unique_tasks, workers)
        with ThreadPoolExecutor(max_workers=workers) as executor:
            future_to_tid = {
                executor.submit(
                    _execute_single_task,
                    tid,
                    settings=settings,
                    mock=mock,
                    user_context=user_context,
                    llm_override=llm_override,
                    chain_override=overrides.get(tid),
                    cache=cache,
                ): tid
                for tid in unique_tasks
            }
            for future in as_completed(future_to_tid):
                tid = future_to_tid[future]
                task_name, _ = TASK_METADATA[tid]
                try:
                    _, analysis, metric, md = future.result()
                    results_by_id[tid] = (analysis, metric, md)
                    collector.record(metric)
                except AutomationError as exc:
                    collector.record(
                        TaskExecutionMetric(
                            task_id=tid,
                            task_name=task_name,
                            model_name=settings.gemini_model,
                            execution_mode="mock" if mock else "live",
                            execution_duration_ms=round((time.perf_counter() - run_start) * 1000.0, 3),
                            token_usage=None,
                            retry_count=getattr(exc, "retry_count", 0),
                            api_status="mock_not_called" if mock else "failed",
                            validation_status="failed",
                            error_message=safe_error_message(exc),
                        )
                    )
                    if first_error is None:
                        first_error = (tid, exc)
    else:
        for tid in unique_tasks:
            task_name, _ = TASK_METADATA[tid]
            task_start = time.perf_counter()
            try:
                _, analysis, metric, md = _execute_single_task(
                    tid,
                    settings=settings,
                    mock=mock,
                    user_context=user_context,
                    llm_override=llm_override,
                    chain_override=overrides.get(tid),
                    cache=cache,
                )
                results_by_id[tid] = (analysis, metric, md)
                collector.record(metric)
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
                first_error = (tid, exc)
                break

    if first_error is not None:
        failed_tid, err = first_error
        total_ms = (time.perf_counter() - run_start) * 1000.0
        metrics_report = collector.build_report(total_ms)
        outcome.metrics_report = metrics_report
        outcome.failed_task_id = failed_tid
        outcome.error = err
        metrics_path = export_execution_metrics(reports_dir, metrics_report)
        outcome.generated_files.append(metrics_path)
        raise err

    for tid in unique_tasks:
        _, report_filename = TASK_METADATA[tid]
        analysis, _, md = results_by_id[tid]
        if tid == 1:
            outcome.task1 = analysis
        elif tid == 2:
            outcome.task2 = analysis
        else:
            outcome.task3 = analysis
        report_path = write_text_file(reports_dir / report_filename, md)
        outcome.generated_files.append(report_path)
        outcome.tasks_completed.append(tid)
        logger.info("Exported Task %d report to %s", tid, report_path)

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

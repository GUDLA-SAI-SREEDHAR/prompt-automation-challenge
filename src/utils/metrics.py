"""Performance and execution metrics tracking."""

from __future__ import annotations

import uuid
from datetime import datetime, timezone
from typing import Any, Optional

from src.schemas import (
    ExecutionMetricsReport,
    TaskExecutionMetric,
    TokenUsage,
)


def extract_token_usage(raw_message: Any) -> Optional[TokenUsage]:
    """Extract token usage from a LangChain AIMessage if present."""
    if raw_message is None:
        return None
    usage = getattr(raw_message, "usage_metadata", None)
    if isinstance(usage, dict) and usage:
        return TokenUsage(
            input_tokens=usage.get("input_tokens"),
            output_tokens=usage.get("output_tokens"),
            total_tokens=usage.get("total_tokens"),
        )
    response_meta = getattr(raw_message, "response_metadata", None)
    if isinstance(response_meta, dict):
        token_info = response_meta.get("token_usage") or response_meta.get("usage_metadata")
        if isinstance(token_info, dict):
            return TokenUsage(
                input_tokens=token_info.get("input_tokens") or token_info.get("prompt_token_count"),
                output_tokens=token_info.get("output_tokens") or token_info.get("candidates_token_count"),
                total_tokens=token_info.get("total_tokens") or token_info.get("total_token_count"),
            )
    return None


class MetricsCollector:
    """Collects per-task execution timings, token usage, retries, and statuses."""

    def __init__(self) -> None:
        self.run_id: str = str(uuid.uuid4())
        self.started_at_utc: str = datetime.now(timezone.utc).isoformat()
        self._records: list[TaskExecutionMetric] = []

    def record(self, metric: TaskExecutionMetric) -> None:
        """Append a completed or failed task metric."""
        self._records.append(metric)

    @property
    def records(self) -> list[TaskExecutionMetric]:
        """Return recorded metrics in execution order."""
        return list(self._records)

    def build_report(self, total_duration_ms: float) -> ExecutionMetricsReport:
        """Finalize and return an ExecutionMetricsReport."""
        return ExecutionMetricsReport(
            run_id=self.run_id,
            started_at_utc=self.started_at_utc,
            completed_at_utc=datetime.now(timezone.utc).isoformat(),
            total_duration_ms=round(total_duration_ms, 3),
            tasks=list(self._records),
        )

"""Command-line entrypoint for the ANITS Prompt Automation Challenge."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Sequence

from src.config import load_settings
from src.exceptions import AutomationError
from src.llm import verify_model_access
from src.orchestrator import run_tasks
from src.security import safe_error_message
from src.utils.logger import configure_logging


def build_parser() -> argparse.ArgumentParser:
    """Create the CLI argument parser."""
    parser = argparse.ArgumentParser(
        prog="anits-prompt-automation",
        description=(
            "ANITS Prompt Automation Challenge runner using LangChain LCEL, "
            "Google Gemini, Pydantic v2, and defense-in-depth security controls."
        ),
    )
    target_group = parser.add_mutually_exclusive_group(required=True)
    target_group.add_argument(
        "--all",
        action="store_true",
        help="Execute all three tasks (1: E-Commerce, 2: Medical, 3: Quantum vs AI).",
    )
    target_group.add_argument(
        "--task",
        type=int,
        choices=[1, 2, 3],
        help="Execute a single task by ID (1, 2, or 3).",
    )
    target_group.add_argument(
        "--check-model",
        action="store_true",
        help="Verify live API access to the configured GEMINI_MODEL.",
    )

    parser.add_argument(
        "--mock",
        action="store_true",
        help="Run in explicit deterministic offline mock mode (never used silently on API errors).",
    )
    parser.add_argument(
        "--context",
        type=str,
        default=None,
        help="Optional supplemental user context (subject to security validation).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Directory for generated Markdown and JSON reports (default: reports/).",
    )
    return parser


def _print_summary(outcome) -> None:
    """Print human-readable execution status and validation summary."""
    print("\n=== ANITS Prompt Automation Execution Summary ===")
    if outcome.metrics_report:
        print(f"Run ID        : {outcome.metrics_report.run_id}")
        print(f"Total Duration: {outcome.metrics_report.total_duration_ms:.2f} ms")
        print("-" * 86)
        print(
            f"{'Task':<24} {'Mode':<6} {'API Status':<16} {'Validation':<11} "
            f"{'Retries':<8} {'Duration(ms)':<12}"
        )
        print("-" * 86)
        for m in outcome.metrics_report.tasks:
            print(
                f"{f'{m.task_id}: {m.task_name}':<24} {m.execution_mode:<6} "
                f"{m.api_status:<16} {m.validation_status:<11} "
                f"{m.retry_count:<8} {m.execution_duration_ms:<12.2f}"
            )
        print("-" * 86)

    if outcome.generated_files:
        print("Generated Artifacts:")
        for p in outcome.generated_files:
            print(f"  - {p}")


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint returning POSIX exit code (0 on success, non-zero on failure)."""
    parser = build_parser()
    args = parser.parse_args(argv)

    try:
        settings = load_settings(reports_dir_override=args.output_dir)
    except AutomationError as exc:
        print(f"[CONFIGURATION ERROR] {safe_error_message(exc)}", file=sys.stderr)
        return 2

    configure_logging(settings.log_level)

    if args.check_model:
        try:
            available, models = verify_model_access(settings)
            print(f"Configured GEMINI_MODEL: {settings.gemini_model}")
            print(f"Accessible to account  : {available}")
            print(f"Total models returned  : {len(models)}")
            if not available:
                sample = ", ".join(models[:10])
                print(
                    f"Model '{settings.gemini_model}' was not found in account models. "
                    f"Sample available models: {sample}",
                    file=sys.stderr,
                )
                return 3
            return 0
        except AutomationError as exc:
            print(f"[MODEL CHECK FAILED] {safe_error_message(exc)}", file=sys.stderr)
            return 1

    task_ids = [1, 2, 3] if args.all else [args.task]

    try:
        outcome = run_tasks(
            settings,
            task_ids=task_ids,
            mock=args.mock,
            user_context=args.context,
        )
    except AutomationError as exc:
        print(f"\n[EXECUTION FAILED] {safe_error_message(exc)}", file=sys.stderr)
        return 1

    _print_summary(outcome)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

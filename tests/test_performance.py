"""Performance optimization tests: concurrency speedup, response caching, client reuse, and profiling."""

from __future__ import annotations

import time
from pathlib import Path

from langchain_core.globals import get_llm_cache
from langchain_core.runnables import RunnableLambda
from pydantic import SecretStr

import main as cli
from src.chains.base import execute_structured_task
from src.chains.ecommerce import build_mock_ecommerce_analysis
from src.chains.medical import build_mock_medical_analysis
from src.chains.quantum import build_mock_quantum_analysis
from src.config import Settings
from src.llm import configure_langchain_cache, get_cached_chat_model
from src.orchestrator import run_tasks
from src.prompts import (
    DEFAULT_TASK1_QUESTION,
    DEFAULT_TASK2_QUESTION,
    DEFAULT_TASK3_QUESTION,
    build_task1_prompt,
    build_task2_prompt,
    build_task3_prompt,
)
from src.schemas import EcommerceAutomationAnalysis
from src.utils.cache import ResponseCache


def test_prompt_builders_are_cached() -> None:
    p1_a = build_task1_prompt()
    p1_b = build_task1_prompt()
    assert p1_a is p1_b
    assert build_task2_prompt() is build_task2_prompt()
    assert build_task3_prompt() is build_task3_prompt()


def test_chat_model_client_is_reused_for_identical_settings() -> None:
    settings = Settings(google_api_key=SecretStr("dummy-cache-test-key"))
    m1 = get_cached_chat_model(settings)
    m2 = get_cached_chat_model(settings)
    assert m1 is m2


def test_response_cache_lru_ttl_and_hit_avoidance() -> None:
    cache: ResponseCache = ResponseCache(max_size=2, ttl_seconds=60.0)
    calls = {"count": 0}
    expected = build_mock_ecommerce_analysis(DEFAULT_TASK1_QUESTION)

    def fake_invoke(_):
        calls["count"] += 1
        return {"raw": None, "parsed": expected, "parsing_error": None}

    settings = Settings(enable_cache=True, max_retries=0)
    chain = RunnableLambda(fake_invoke)

    r1 = execute_structured_task(
        task_id=1,
        task_name="ecommerce_automation",
        task_question=DEFAULT_TASK1_QUESTION,
        prompt=build_task1_prompt(),
        schema_cls=EcommerceAutomationAnalysis,
        mock_factory=build_mock_ecommerce_analysis,
        settings=settings,
        mock=False,
        chain_override=chain,
        cache=cache,
    )
    assert r1.metric.cache_hit is False
    assert calls["count"] == 1
    assert "security_validation_ms" in r1.metric.phase_timings_ms
    assert "inference_ms" in r1.metric.phase_timings_ms

    r2 = execute_structured_task(
        task_id=1,
        task_name="ecommerce_automation",
        task_question=DEFAULT_TASK1_QUESTION,
        prompt=build_task1_prompt(),
        schema_cls=EcommerceAutomationAnalysis,
        mock_factory=build_mock_ecommerce_analysis,
        settings=settings,
        mock=False,
        chain_override=chain,
        cache=cache,
    )
    assert r2.metric.cache_hit is True
    assert calls["count"] == 1
    assert cache.stats().hits == 1
    assert cache.stats().misses == 1


def test_response_cache_eviction_and_ttl_expiry() -> None:
    cache: ResponseCache[str] = ResponseCache(max_size=2, ttl_seconds=0.05)
    cache.set("k1", "v1")
    cache.set("k2", "v2")
    cache.set("k3", "v3")
    assert cache.get("k1") is None  # evicted by LRU
    assert cache.get("k2") == "v2"
    time.sleep(0.07)
    assert cache.get("k2") is None  # expired by TTL


def test_parallel_orchestration_faster_than_sequential(tmp_path: Path) -> None:
    delay_seconds = 0.15

    def delayed(model_obj):
        def _fn(_):
            time.sleep(delay_seconds)
            return {"raw": None, "parsed": model_obj, "parsing_error": None}
        return RunnableLambda(_fn)

    overrides = {
        1: delayed(build_mock_ecommerce_analysis(DEFAULT_TASK1_QUESTION)),
        2: delayed(build_mock_medical_analysis(DEFAULT_TASK2_QUESTION)),
        3: delayed(build_mock_quantum_analysis(DEFAULT_TASK3_QUESTION)),
    }

    settings_par = Settings(reports_dir=tmp_path / "par", parallel_execution=True, enable_cache=False)
    t_par0 = time.perf_counter()
    res_par = run_tasks(
        settings_par,
        task_ids=[1, 2, 3],
        mock=False,
        chain_overrides=overrides,
        parallel=True,
    )
    par_elapsed = time.perf_counter() - t_par0

    assert res_par.metrics_report is not None
    assert res_par.metrics_report.execution_strategy == "parallel"
    assert res_par.tasks_completed == [1, 2, 3]
    # Parallel execution of three 150ms tasks should stay well below 3 * 150ms = 450ms
    assert par_elapsed < 0.35


def test_cli_profile_and_sequential_flags(tmp_path: Path, capsys) -> None:
    exit_code = cli.main(
        ["--all", "--mock", "--sequential", "--no-cache", "--profile", "--output-dir", str(tmp_path)]
    )
    assert exit_code == 0
    captured = capsys.readouterr()
    assert "Strategy      : sequential" in captured.out
    assert "Profiler Top Hotspots" in captured.out


def test_persistent_disk_cache_across_instances_and_cli_runs(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys,
) -> None:
    disk_dir = tmp_path / "disk_cache"
    expected = build_mock_ecommerce_analysis(DEFAULT_TASK1_QUESTION)
    calls = {"count": 0}

    def fake_invoke(_):
        calls["count"] += 1
        return {"raw": None, "parsed": expected, "parsing_error": None}

    settings = Settings(enable_cache=True, cache_dir=disk_dir, max_retries=0)
    chain = RunnableLambda(fake_invoke)

    cache_proc_1: ResponseCache = ResponseCache(max_size=16, ttl_seconds=60.0, cache_dir=disk_dir)
    res1 = execute_structured_task(
        task_id=1,
        task_name="ecommerce_automation",
        task_question=DEFAULT_TASK1_QUESTION,
        prompt=build_task1_prompt(),
        schema_cls=EcommerceAutomationAnalysis,
        mock_factory=build_mock_ecommerce_analysis,
        settings=settings,
        mock=False,
        chain_override=chain,
        cache=cache_proc_1,
    )
    assert res1.metric.cache_hit is False
    assert calls["count"] == 1

    # Simulate a brand-new process with empty in-memory cache pointing to the same disk dir
    cache_proc_2: ResponseCache = ResponseCache(max_size=16, ttl_seconds=60.0, cache_dir=disk_dir)
    res2 = execute_structured_task(
        task_id=1,
        task_name="ecommerce_automation",
        task_question=DEFAULT_TASK1_QUESTION,
        prompt=build_task1_prompt(),
        schema_cls=EcommerceAutomationAnalysis,
        mock_factory=build_mock_ecommerce_analysis,
        settings=settings,
        mock=False,
        chain_override=chain,
        cache=cache_proc_2,
    )
    assert res2.metric.cache_hit is True
    assert calls["count"] == 1
    assert cache_proc_2.stats().persistent_enabled is True

    # Verify CLI persists cache across invocations and supports --clear-cache
    monkeypatch.setenv("CACHE_DIR", str(tmp_path / "cli_cache"))
    out_dir = tmp_path / "cli_reports"
    assert cli.main(["--all", "--mock", "--output-dir", str(out_dir)]) == 0
    first_out = capsys.readouterr().out
    assert "Cache Hits    : 0" in first_out

    assert cli.main(["--all", "--mock", "--output-dir", str(out_dir)]) == 0
    second_out = capsys.readouterr().out
    assert "Cache Hits    : 3" in second_out

    assert cli.main(["--all", "--mock", "--clear-cache", "--output-dir", str(out_dir)]) == 0
    cleared_out = capsys.readouterr().out
    assert "Cache Hits    : 0" in cleared_out


def test_langchain_global_llm_cache_toggle() -> None:
    configure_langchain_cache(True)
    assert get_llm_cache() is not None
    configure_langchain_cache(False)
    assert get_llm_cache() is None

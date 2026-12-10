"""Shared pytest fixtures for benchmark artifact tests."""

from __future__ import annotations

import pytest

from qwen4_bench.runner import DEFAULT_MODES
from qwen4_bench.schema import (
    SCHEMA_VERSION,
    BenchmarkArtifact,
    EvaluationResult,
    QuantSeries,
    SeriesSnapshot,
    TaskRun,
    Telemetry,
)


def make_task_run(
    quant: str,
    task_id: str,
    mode: str,
    passed: bool,
    *,
    is_repeat: bool = False,
) -> TaskRun:
    return TaskRun(
        task_id=task_id,
        category="logic",
        quant=quant,
        mode=mode,
        run_index=2 if is_repeat else 1,
        is_repeat=is_repeat,
        timestamp_utc="2026-12-10T19:00:00Z",
        served_model_id=f"lavendercomputing/Qwen4-35B-A3B-abliterated-GGUF:{quant}",
        content="ANSWER: 16" if passed else "ANSWER: 2",
        reasoning_content="step",
        error=None,
        telemetry=Telemetry(
            wall_ms=250.0,
            ttft_ms=80.0,
            decode_tok_s=70.0,
            prefill_tok_s=410.0,
            prompt_tokens=40,
            completion_tokens=20,
            reasoning_tokens=10,
            answer_tokens=10,
            cached_tokens=0,
            cache_status="miss",
            drafted_tokens=20,
            accepted_draft_tokens=15,
            draft_acceptance_rate=0.75,
            finish_reason="stop",
        ),
        evaluation=EvaluationResult(
            passed=passed,
            score=1.0 if passed else 0.0,
            checks={"final_line_match": passed},
            notes=[] if passed else ["wrong"],
        ),
    )


@pytest.fixture
def sample_artifact() -> BenchmarkArtifact:
    snap = SeriesSnapshot(
        ready=True,
        memory_pressure="normal",
        thermal_state="nominal",
        growth_allowed=True,
        denied_reservations=0,
        host_available_mib=2200.0,
        phys_footprint_mib=10200.0,
        streamed_experts_active=False,
        kv_spill_active=False,
        requests_completed=2,
        host_swap_used_mib=600.0,
    )
    s_m = QuantSeries(
        quant="UD-IQ1_M",
        model_id="lavendercomputing/Qwen4-35B-A3B-abliterated-GGUF:UD-IQ1_M",
        engine_build_id="src-e0f8c208",
        engine_flags=["--max-cache-disk", "0"],
        started_utc="2026-12-10T19:00:00Z",
        finished_utc="2026-12-10T19:05:00Z",
        status_before=snap,
        status_after=snap,
        runs=(
            make_task_run("UD-IQ1_M", "logic_02_culture_tripling", "think_low", True),
            make_task_run("UD-IQ1_M", "logic_02_culture_tripling", "think_off", True),
            make_task_run(
                "UD-IQ1_M", "logic_02_culture_tripling", "think_low", True, is_repeat=True
            ),
        ),
    )
    s_s = QuantSeries(
        quant="UD-IQ1_S",
        model_id="lavendercomputing/Qwen4-35B-A3B-abliterated-GGUF:UD-IQ1_S",
        engine_build_id="src-e0f8c208",
        engine_flags=["--max-cache-disk", "0"],
        started_utc="2026-12-10T19:06:00Z",
        finished_utc="2026-12-10T19:11:00Z",
        status_before=snap,
        status_after=snap,
        runs=(
            make_task_run("UD-IQ1_S", "logic_02_culture_tripling", "think_low", True),
            make_task_run("UD-IQ1_S", "logic_02_culture_tripling", "think_off", False),
            make_task_run(
                "UD-IQ1_S", "logic_02_culture_tripling", "think_low", True, is_repeat=True
            ),
        ),
    )
    return BenchmarkArtifact(
        schema_version=SCHEMA_VERSION,
        created_utc="2026-12-10T19:12:00Z",
        suite_name="qwen4_core_v1",
        suite_version="1.0.0",
        hardware={"device": "Apple M4", "ram_gib": 16, "os": "macOS 27.2.1"},
        checkpoint_repo="lavendercomputing/Qwen4-35B-A3B-abliterated-GGUF",
        drafter_repo="incoai/Qwen4-35B-A3B-DFlash2",
        modes=DEFAULT_MODES,
        series=(s_m, s_s),
    )

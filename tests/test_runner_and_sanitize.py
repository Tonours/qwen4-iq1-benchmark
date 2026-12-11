"""Unit tests for Splash runner, telemetry parsing, error handling, and sanitization."""

from __future__ import annotations

import http.client
import urllib.error
import urllib.request
from dataclasses import dataclass, replace
from typing import Any

import pytest

from qwen4_bench.runner import (
    DEFAULT_MODES,
    _SameOriginRedirectHandler,
    build_chat_payload,
    execute_task_call,
    parse_response_telemetry,
    run_quant_series,
    verify_active_quant,
)
from qwen4_bench.sanitize import extract_status_snapshot, find_sensitive_leaks, validate_artifact
from qwen4_bench.schema import (
    SCHEMA_VERSION,
    BenchmarkArtifact,
    SuiteSpec,
    TaskSpec,
)


@dataclass
class FakeTransport:
    models_resp: dict[str, Any]
    status_resp: dict[str, Any]
    completion_fn: Any

    def get_json(self, path: str, *, timeout_s: float) -> dict[str, Any]:
        if path == "/v1/models":
            return self.models_resp
        if path == "/status":
            return self.status_resp
        raise AssertionError(f"Unexpected GET {path}")

    def post_json(self, path: str, payload: dict[str, Any], *, timeout_s: float) -> dict[str, Any]:
        assert path == "/v1/chat/completions"
        return self.completion_fn(payload)


def _sample_status(pressure: str = "normal") -> dict[str, Any]:
    return {
        "ready": True,
        "memory_pressure": pressure,
        "thermal_state": "nominal",
        "identity": {"cache": {"build_id": "src-abc123"}},
        "memory_plan": {
            "model": {"model_name": "/Users/secretuser/.local/share/weights/UD-IQ1_M"},
            "budget": {"kv_spill": None},
        },
        "memory_governor": {
            "growth_allowed": True,
            "denied_reservations": 0,
            "host_available_bytes": 2 * 1024 * 1024 * 1024,
            "host_telemetry": {"phys_footprint_bytes": 10 * 1024 * 1024 * 1024},
        },
        "streamed_experts": None,
        "requests": {"completed": 4},
    }


def _sample_completion(
    model_id: str, content: str, *, cached: int = 0, finish: str = "stop"
) -> dict[str, Any]:
    return {
        "model": model_id,
        "choices": [
            {
                "finish_reason": finish,
                "message": {"role": "assistant", "content": content, "reasoning_content": "step 1"},
            }
        ],
        "usage": {
            "prompt_tokens": 40,
            "completion_tokens": 20,
            "prompt_tokens_details": {"cached_tokens": cached},
            "completion_tokens_details": {"reasoning_tokens": 12},
        },
        "metrics": {
            "request_latency": {
                "ttft_ms": 110.5,
                "wall_ms": 320.2,
                "stream_tokens_per_second": 74.5,
            },
            "cache": {"status": "hit" if cached else "miss", "deduplicated_tokens": 0},
            "speculation": {"drafted_tokens": 20, "accepted_draft_tokens": 14},
        },
        "timings": {"prompt_per_second": 420.0},
    }


def test_build_chat_payload_sets_explicit_thinking_and_penalty() -> None:
    p_low = build_chat_payload(served_model_alias="qwen4", prompt="hi", mode=DEFAULT_MODES[0])
    assert p_low["temperature"] == 0.0
    assert p_low["presence_penalty"] == 0.0
    assert p_low["thinking_token_budget"] == 2048
    assert "thinking_budget_tokens" not in p_low
    zero = build_chat_payload(
        served_model_alias="qwen4",
        prompt="hi",
        mode=replace(DEFAULT_MODES[0], thinking_budget_tokens=0),
    )
    assert zero["thinking_token_budget"] == 0
    assert p_low["max_tokens"] == 4096
    assert p_low["chat_template_kwargs"] == {"enable_thinking": True, "reasoning_effort": "low"}

    p_off = build_chat_payload(served_model_alias="qwen4", prompt="hi", mode=DEFAULT_MODES[1])
    assert "thinking_token_budget" not in p_off
    assert "thinking_budget_tokens" not in p_off
    repeat = build_chat_payload(served_model_alias="qwen4", prompt="hi", mode=DEFAULT_MODES[0])
    salts = [p["cache_salt"] for p in (p_low, zero, p_off, repeat)]
    assert all(isinstance(salt, str) and salt for salt in salts)
    assert len(set(salts)) == 4
    assert p_off["chat_template_kwargs"] == {"enable_thinking": False}


def test_parse_response_telemetry_splits_reasoning_and_draft_rate() -> None:
    body = _sample_completion("repo:UD-IQ1_M", "ANSWER: 16")
    model_id, content, reasoning, tel = parse_response_telemetry(body, wall_ms=999.0)
    assert model_id == "repo:UD-IQ1_M"
    assert content == "ANSWER: 16"
    assert reasoning == "step 1"
    assert tel.reasoning_tokens == 12
    assert tel.answer_tokens == 8
    assert tel.draft_acceptance_rate == 0.7
    assert tel.ttft_ms == 110.5
    assert tel.decode_tok_s == 74.5

    # Empty reasoning_content must still fall back to reasoning field
    fallback_body = _sample_completion("repo:UD-IQ1_M", "ANSWER: 16")
    fallback_body["choices"][0]["message"]["reasoning_content"] = ""
    fallback_body["choices"][0]["message"]["reasoning"] = "stored trace"
    _, _, fb_reasoning, _ = parse_response_telemetry(fallback_body, wall_ms=10.0)
    assert fb_reasoning == "stored trace"


def test_verify_active_quant_rejects_mismatch_and_suffix_variant() -> None:
    tr = FakeTransport(
        models_resp={"data": [{"id": "repo:UD-IQ1_S"}, {"id": "repo:UD-IQ1_M-variant"}]},
        status_resp=_sample_status(),
        completion_fn=lambda _: {},
    )
    assert verify_active_quant(tr, expected_quant="UD-IQ1_S") == "repo:UD-IQ1_S"
    with pytest.raises(RuntimeError, match="do not match expected quant"):
        verify_active_quant(tr, expected_quant="UD-IQ1_M")


def test_redirect_handler_blocks_cross_origin_and_scheme_change() -> None:
    handler = _SameOriginRedirectHandler("https://api.example.test:443")
    req = urllib.request.Request("https://api.example.test:443/v1/models")
    with pytest.raises(urllib.error.HTTPError, match="cross-origin"):
        handler.redirect_request(req, None, 302, "Found", {}, "https://evil.example.test/steal")
    with pytest.raises(urllib.error.HTTPError, match="cross-origin"):
        handler.redirect_request(
            req, None, 302, "Found", {}, "http://api.example.test:443/v1/models"
        )
    http_handler = _SameOriginRedirectHandler("http://api.example.test")
    with pytest.raises(urllib.error.HTTPError, match="cross-origin"):
        http_handler.redirect_request(
            req, None, 301, "Moved", {}, "https://api.example.test/v1/models"
        )


def test_malformed_json_shapes_become_run_errors_and_preserve_series() -> None:
    suite = SuiteSpec(
        name="mini",
        version="1.0.0",
        description="",
        tasks=(
            TaskSpec(
                id="t1",
                category="logic",
                title="t1",
                evaluator="logic_exact",
                prompt="q1",
                params={"final_line_regex": "^ANSWER: 16$"},
            ),
        ),
    )
    status_calls = {"n": 0}

    class MalformedTransport(FakeTransport):
        def get_json(self, path: str, *, timeout_s: float) -> Any:
            if path == "/status":
                status_calls["n"] += 1
                if status_calls["n"] == 2:
                    return []  # malformed final status shape
            return super().get_json(path, timeout_s=timeout_s)

    tr = MalformedTransport(
        models_resp={"data": [{"id": "repo:UD-IQ1_M"}]},
        status_resp=_sample_status(),
        completion_fn=lambda _: {"choices": [None]},
    )
    series = run_quant_series(transport=tr, suite=suite, quant="UD-IQ1_M")
    assert len(series.runs) == 2
    assert all(r.error is not None for r in series.runs)
    assert series.status_after is None

    # IncompleteRead and malformed content object must also become per-run errors
    tr_short = FakeTransport(
        models_resp={"data": [{"id": "repo:UD-IQ1_M"}]},
        status_resp=_sample_status(),
        completion_fn=lambda _: (_ for _ in ()).throw(http.client.IncompleteRead(b"partial")),
    )
    s_short = run_quant_series(transport=tr_short, suite=suite, quant="UD-IQ1_M")
    assert all(r.error is not None and "IncompleteRead" in r.error for r in s_short.runs)

    tr_bad_content = FakeTransport(
        models_resp={"data": [{"id": "repo:UD-IQ1_M"}]},
        status_resp=_sample_status(),
        completion_fn=lambda _: {
            "model": "repo:UD-IQ1_M",
            "choices": [{"finish_reason": "stop", "message": {"role": "assistant", "content": {}}}],
        },
    )
    s_bad = run_quant_series(transport=tr_bad_content, suite=suite, quant="UD-IQ1_M")
    assert all(r.error is not None for r in s_bad.runs)


def test_execute_task_call_handles_timeout_and_truncation() -> None:
    task = TaskSpec(
        id="t_logic",
        category="logic",
        title="t",
        evaluator="logic_exact",
        prompt="q",
        params={"final_line_regex": "^ANSWER: 16$"},
    )

    def _raise_timeout(_payload: dict[str, Any]) -> dict[str, Any]:
        raise TimeoutError("read timed out")

    tr_timeout = FakeTransport({}, {}, _raise_timeout)
    run_err = execute_task_call(
        transport=tr_timeout,
        task=task,
        quant="UD-IQ1_M",
        served_model_alias="qwen4",
        mode=DEFAULT_MODES[0],
        run_index=1,
        is_repeat=False,
    )
    assert run_err.error is not None
    assert run_err.evaluation.passed is False
    assert run_err.telemetry.finish_reason == "error"

    tr_trunc = FakeTransport(
        {}, {}, lambda _: _sample_completion("repo:UD-IQ1_M", "", finish="length")
    )
    run_trunc = execute_task_call(
        transport=tr_trunc,
        task=task,
        quant="UD-IQ1_M",
        served_model_alias="qwen4",
        mode=DEFAULT_MODES[0],
        run_index=1,
        is_repeat=False,
    )
    assert run_trunc.evaluation.passed is False
    assert any("finish_reason=length" in n for n in run_trunc.evaluation.notes)


def test_extract_status_snapshot_allowlist_strips_user_paths() -> None:
    snap = extract_status_snapshot(_sample_status("warning"), host_swap_used_mib=640.5)
    assert snap.memory_pressure == "warning"
    assert snap.host_swap_used_mib == 640.5
    assert snap.host_available_mib == 2048.0
    assert find_sensitive_leaks(str(snap.to_dict())) == []


def test_sanitizer_catches_leaks_modes_schema_and_allows_error_runs() -> None:
    leaks = find_sensitive_leaks(
        "Bearer abcdef123456 at 100.65.6.19, 192.168.1.143, 10.2.3.4, 172.16.0.5, "
        "mac.tail089aea.ts.net /Users/alice/x"
    )
    assert len(leaks) == 7
    # Leak diagnostics must never echo secret values back into logs
    assert all("abcdef123456" not in msg and "100.65.6.19" not in msg for msg in leaks)

    suite = SuiteSpec(
        name="mini",
        version="1.0.0",
        description="",
        tasks=(
            TaskSpec(
                id="t1",
                category="logic",
                title="t1",
                evaluator="logic_exact",
                prompt="q1",
                smoke_repeat=True,
                params={"final_line_regex": "^ANSWER: 16$"},
            ),
        ),
    )

    tr_m = FakeTransport(
        models_resp={"data": [{"id": "repo:UD-IQ1_M"}]},
        status_resp=_sample_status(),
        completion_fn=lambda _: _sample_completion("repo:UD-IQ1_M", "ANSWER: 16", cached=0),
    )
    s_m = run_quant_series(transport=tr_m, suite=suite, quant="UD-IQ1_M")
    assert len(s_m.runs) == 3
    assert s_m.to_dict()["request_protocol"] == "splash-cold-v2"

    tr_s = FakeTransport(
        models_resp={"data": [{"id": "repo:UD-IQ1_S"}]},
        status_resp=_sample_status(),
        completion_fn=lambda _: _sample_completion("repo:UD-IQ1_S", "ANSWER: 16"),
    )
    clean_s = run_quant_series(transport=tr_s, suite=suite, quant="UD-IQ1_S")
    first = clean_s.runs[0]
    polluted = replace(
        first, telemetry=replace(first.telemetry, cached_tokens=32, cache_status="hit")
    )
    s_s = replace(clean_s, runs=(polluted, *clean_s.runs[1:]))

    artifact = BenchmarkArtifact(
        schema_version=SCHEMA_VERSION,
        created_utc="2026-12-10T19:00:00Z",
        suite_name="mini",
        suite_version="1.0.0",
        hardware={"device": "Apple M4"},
        checkpoint_repo="lavendercomputing/Qwen4-35B-A3B-abliterated-GGUF",
        drafter_repo="incoai/Qwen4-35B-A3B-DFlash2",
        modes=DEFAULT_MODES,
        series=(s_m, s_s),
    )
    errs = validate_artifact(artifact)
    assert any("cache_status='hit'" in e or "prefix cache hit" in e for e in errs)
    assert validate_artifact(artifact, require_cold_non_repeats=False) == []

    bad_ver = BenchmarkArtifact(
        schema_version="99.0.0",
        created_utc=artifact.created_utc,
        suite_name=artifact.suite_name,
        suite_version=artifact.suite_version,
        hardware=artifact.hardware,
        checkpoint_repo=artifact.checkpoint_repo,
        drafter_repo=artifact.drafter_repo,
        modes=artifact.modes,
        series=(s_m,),
    )
    assert any("unsupported schema_version" in e for e in validate_artifact(bad_ver))

    # Transport timeout error records must still validate cleanly
    tr_err = FakeTransport(
        models_resp={"data": [{"id": "repo:UD-IQ1_S"}]},
        status_resp=_sample_status(),
        completion_fn=lambda _: (_ for _ in ()).throw(TimeoutError("timed out")),
    )
    s_err = run_quant_series(transport=tr_err, suite=suite, quant="UD-IQ1_S")
    art_with_err = BenchmarkArtifact(
        schema_version=SCHEMA_VERSION,
        created_utc="2026-12-10T19:00:00Z",
        suite_name="mini",
        suite_version="1.0.0",
        hardware={"device": "Apple M4"},
        checkpoint_repo="lavendercomputing/Qwen4-35B-A3B-abliterated-GGUF",
        drafter_repo="incoai/Qwen4-35B-A3B-DFlash2",
        modes=DEFAULT_MODES,
        series=(s_m, s_err),
    )
    assert validate_artifact(art_with_err) == []


@pytest.mark.parametrize(
    "field,value",
    [
        ("cached_tokens", 32),
        ("cached_tokens", None),
        ("cached_tokens", False),
        ("deduplicated_tokens", 32),
        ("deduplicated_tokens", None),
        ("deduplicated_tokens", 0.1),
        ("status", "hit"),
        ("status", None),
    ],
)
def test_repeat_rejects_unproven_cold_response(field: str, value: object) -> None:
    body = _sample_completion("repo:UD-IQ1_M", "ANSWER: 16")
    counters = (
        body["usage"]["prompt_tokens_details"]
        if field == "cached_tokens"
        else body["metrics"]["cache"]
    )
    if value is None:
        del counters[field]
    else:
        counters[field] = value
    task = TaskSpec(
        id="t",
        category="logic",
        title="t",
        evaluator="logic_exact",
        prompt="q",
        params={"final_line_regex": "^ANSWER: 16$"},
    )
    with pytest.raises(RuntimeError, match="cold"):
        execute_task_call(
            transport=FakeTransport({}, {}, lambda _: body),
            task=task,
            quant="UD-IQ1_M",
            served_model_alias="qwen4",
            mode=DEFAULT_MODES[0],
            run_index=2,
            is_repeat=True,
        )

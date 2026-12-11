"""Controlled OpenAI-compatible Splash runner with strict quant & origin verification."""

from __future__ import annotations

import http.client
import json
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any, Protocol

from qwen4_bench.evaluators import evaluate_task
from qwen4_bench.sanitize import extract_status_snapshot, matches_quant_tag
from qwen4_bench.schema import (
    EvaluationResult,
    QuantSeries,
    SeriesSnapshot,
    SuiteSpec,
    TaskRun,
    TaskSpec,
    Telemetry,
    ThinkingMode,
)


class HttpTransport(Protocol):
    """Injectable HTTP transport so runner behavior is fully unit-testable."""

    def get_json(self, path: str, *, timeout_s: float) -> dict[str, Any]: ...
    def post_json(
        self, path: str, payload: dict[str, Any], *, timeout_s: float
    ) -> dict[str, Any]: ...


def _normalize_origin(url: str) -> tuple[str, str, int]:
    parsed = urllib.parse.urlparse(url)
    scheme = parsed.scheme.lower()
    host = (parsed.hostname or "").lower()
    if parsed.port is not None:
        port = parsed.port
    elif scheme == "https":
        port = 443
    elif scheme == "http":
        port = 80
    else:
        port = -1
    return scheme, host, port


class _SameOriginRedirectHandler(urllib.request.HTTPRedirectHandler):
    """Reject any cross-origin redirect (scheme, host, or port change) to protect Bearer tokens."""

    def __init__(self, allowed_url: str) -> None:
        self._allowed_origin = _normalize_origin(allowed_url)

    def redirect_request(self, req, fp, code, msg, headers, newurl):  # type: ignore[override]
        target_origin = _normalize_origin(newurl)
        if target_origin != self._allowed_origin:
            raise urllib.error.HTTPError(
                newurl,
                code,
                f"Refused cross-origin authenticated redirect from {self._allowed_origin} to {target_origin}",
                headers,
                fp,
            )
        return super().redirect_request(req, fp, code, msg, headers, newurl)


@dataclass(frozen=True)
class UrllibTransport:
    """Zero-dependency HTTP JSON client using Python stdlib with origin-locked redirects."""

    base_url: str
    api_key: str

    def _opener(self) -> urllib.request.OpenerDirector:
        return urllib.request.build_opener(_SameOriginRedirectHandler(self.base_url))

    def _headers(self) -> dict[str, str]:
        return {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
            "Accept": "application/json",
        }

    def get_json(self, path: str, *, timeout_s: float) -> dict[str, Any]:
        url = f"{self.base_url.rstrip('/')}/{path.lstrip('/')}"
        req = urllib.request.Request(url, headers=self._headers(), method="GET")
        with self._opener().open(req, timeout=timeout_s) as resp:
            return json.loads(resp.read().decode("utf-8"))

    def post_json(self, path: str, payload: dict[str, Any], *, timeout_s: float) -> dict[str, Any]:
        url = f"{self.base_url.rstrip('/')}/{path.lstrip('/')}"
        body = json.dumps(payload).encode("utf-8")
        req = urllib.request.Request(url, data=body, headers=self._headers(), method="POST")
        with self._opener().open(req, timeout=timeout_s) as resp:
            return json.loads(resp.read().decode("utf-8"))


DEFAULT_MODES: tuple[ThinkingMode, ...] = (
    ThinkingMode(
        name="think_low",
        enable_thinking=True,
        reasoning_effort="low",
        thinking_budget_tokens=2048,
        max_tokens=4096,
        temperature=0.0,
        presence_penalty=0.0,
    ),
    ThinkingMode(
        name="think_off",
        enable_thinking=False,
        reasoning_effort=None,
        thinking_budget_tokens=None,
        max_tokens=2048,
        temperature=0.0,
        presence_penalty=0.0,
    ),
)


def _utc_now() -> str:
    return datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def build_chat_payload(
    *,
    served_model_alias: str,
    prompt: str,
    mode: ThinkingMode,
) -> dict[str, Any]:
    """Build deterministic OpenAI/Splash chat completion request payload."""
    chat_kwargs: dict[str, Any] = {"enable_thinking": mode.enable_thinking}
    if mode.enable_thinking and mode.reasoning_effort is not None:
        chat_kwargs["reasoning_effort"] = mode.reasoning_effort

    payload: dict[str, Any] = {
        "model": served_model_alias,
        "cache_salt": uuid.uuid4().hex,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": mode.temperature,
        "presence_penalty": mode.presence_penalty,
        "max_tokens": mode.max_tokens,
        "chat_template_kwargs": chat_kwargs,
    }
    if mode.enable_thinking and mode.thinking_budget_tokens is not None:
        payload["thinking_token_budget"] = mode.thinking_budget_tokens
    return payload


def parse_response_telemetry(
    body: dict[str, Any], *, wall_ms: float
) -> tuple[str, str, str, Telemetry]:
    """Parse Splash/OpenAI completion response into content, reasoning, model ID, and telemetry."""
    if not isinstance(body, dict):
        raise ValueError(f"completion response must be JSON object, got {type(body).__name__}")
    choices = body.get("choices")
    if not isinstance(choices, list) or not choices or not isinstance(choices[0], dict):
        raise ValueError("completion response missing valid choice object")
    choice = choices[0]
    message = choice.get("message")
    if not isinstance(message, dict):
        raise ValueError("completion choice missing valid message object")

    raw_content = message.get("content")
    if raw_content is not None and not isinstance(raw_content, str):
        raise ValueError(f"message.content must be str or null, got {type(raw_content).__name__}")
    raw_rc = message.get("reasoning_content")
    raw_r = message.get("reasoning")
    if raw_rc is not None and not isinstance(raw_rc, str):
        raise ValueError(
            f"message.reasoning_content must be str or null, got {type(raw_rc).__name__}"
        )
    if raw_r is not None and not isinstance(raw_r, str):
        raise ValueError(f"message.reasoning must be str or null, got {type(raw_r).__name__}")
    content = raw_content or ""
    reasoning = raw_rc if raw_rc else (raw_r or "")
    finish_reason = choice.get("finish_reason")
    served_model_id = str(body.get("model") or "")

    usage = body.get("usage") or {}
    prompt_details = usage.get("prompt_tokens_details") or {}
    completion_details = usage.get("completion_tokens_details") or {}

    prompt_tokens = int(usage.get("prompt_tokens") or 0)
    completion_tokens = int(usage.get("completion_tokens") or 0)
    reasoning_tokens = int(completion_details.get("reasoning_tokens") or 0)
    answer_tokens = max(0, completion_tokens - reasoning_tokens)

    metrics = body.get("metrics") or {}
    latency = metrics.get("request_latency") or {}
    cache_info = metrics.get("cache") or {}
    spec = metrics.get("speculation") or {}
    timings = body.get("timings") or {}

    raw_cached = prompt_details.get("cached_tokens")
    if raw_cached is None:
        raw_cached = timings.get("cache_n")
    cached_tokens = int(raw_cached) if raw_cached is not None else None

    ttft_ms = latency.get("ttft_ms")
    if ttft_ms is None and timings.get("prompt_ms") is not None:
        ttft_ms = timings["prompt_ms"]

    decode_tok_s = latency.get("stream_tokens_per_second")
    if decode_tok_s is None and timings.get("predicted_per_second") is not None:
        decode_tok_s = timings["predicted_per_second"]

    prefill_tok_s = timings.get("prompt_per_second")
    cache_status = cache_info.get("status")

    drafted = spec.get("drafted_tokens")
    if drafted is None:
        drafted = timings.get("draft_n")
    accepted = spec.get("accepted_draft_tokens")
    if accepted is None:
        accepted = timings.get("draft_n_accepted")

    draft_rate: float | None = None
    if drafted is not None and accepted is not None and int(drafted) > 0:
        draft_rate = round(int(accepted) / int(drafted), 4)

    telemetry = Telemetry(
        wall_ms=round(float(latency.get("wall_ms") or wall_ms), 2),
        ttft_ms=round(float(ttft_ms), 2) if ttft_ms is not None else None,
        decode_tok_s=round(float(decode_tok_s), 2) if decode_tok_s is not None else None,
        prefill_tok_s=round(float(prefill_tok_s), 2) if prefill_tok_s is not None else None,
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
        reasoning_tokens=reasoning_tokens,
        answer_tokens=answer_tokens,
        cached_tokens=cached_tokens,
        cache_status=str(cache_status) if cache_status is not None else None,
        drafted_tokens=int(drafted) if drafted is not None else None,
        accepted_draft_tokens=int(accepted) if accepted is not None else None,
        draft_acceptance_rate=draft_rate,
        finish_reason=str(finish_reason) if finish_reason is not None else None,
    )
    return served_model_id, content, reasoning, telemetry


def verify_active_quant(
    transport: HttpTransport, *, expected_quant: str, timeout_s: float = 10.0
) -> str:
    """Assert that /v1/models reports a complete model ID ending in expected_quant."""
    models_resp = transport.get_json("/v1/models", timeout_s=timeout_s)
    data = models_resp.get("data") or []
    ids = [str(item.get("id", "")) for item in data]
    for model_id in ids:
        if matches_quant_tag(model_id, expected_quant):
            return model_id
    raise RuntimeError(
        f"Active server models {ids!r} do not match expected quant {expected_quant!r}"
    )


def _error_run(
    *,
    task: TaskSpec,
    quant: str,
    mode: ThinkingMode,
    run_index: int,
    is_repeat: bool,
    timestamp: str,
    wall_ms: float,
    err_msg: str,
) -> TaskRun:
    empty_tel = Telemetry(
        wall_ms=round(wall_ms, 2),
        ttft_ms=None,
        decode_tok_s=None,
        prefill_tok_s=None,
        prompt_tokens=0,
        completion_tokens=0,
        reasoning_tokens=0,
        answer_tokens=0,
        cached_tokens=None,
        cache_status=None,
        drafted_tokens=None,
        accepted_draft_tokens=None,
        draft_acceptance_rate=None,
        finish_reason="error",
    )
    return TaskRun(
        task_id=task.id,
        category=task.category,
        quant=quant,
        mode=mode.name,
        run_index=run_index,
        is_repeat=is_repeat,
        timestamp_utc=timestamp,
        served_model_id="",
        content="",
        reasoning_content="",
        error=err_msg,
        telemetry=empty_tel,
        evaluation=EvaluationResult(
            passed=False,
            score=0.0,
            checks={"request_succeeded": False},
            notes=[err_msg],
        ),
    )


def execute_task_call(
    *,
    transport: HttpTransport,
    task: TaskSpec,
    quant: str,
    served_model_alias: str,
    mode: ThinkingMode,
    run_index: int,
    is_repeat: bool,
    expected_model_id: str | None = None,
    timeout_s: float = 180.0,
) -> TaskRun:
    """Execute one task call, turning transport/parse/identity errors into per-run error records."""
    payload = build_chat_payload(
        served_model_alias=served_model_alias,
        prompt=task.prompt,
        mode=mode,
    )
    started = time.monotonic()
    timestamp = _utc_now()

    try:
        body = transport.post_json("/v1/chat/completions", payload, timeout_s=timeout_s)
        wall_ms = (time.monotonic() - started) * 1000.0
        served_model_id, content, reasoning, telemetry = parse_response_telemetry(
            body, wall_ms=wall_ms
        )
        if not served_model_id:
            raise ValueError("completion response missing model identifier")
    except (
        urllib.error.URLError,
        http.client.HTTPException,
        TimeoutError,
        json.JSONDecodeError,
        OSError,
        KeyError,
        ValueError,
        TypeError,
        AttributeError,
    ) as exc:
        wall_ms = (time.monotonic() - started) * 1000.0
        return _error_run(
            task=task,
            quant=quant,
            mode=mode,
            run_index=run_index,
            is_repeat=is_repeat,
            timestamp=timestamp,
            wall_ms=wall_ms,
            err_msg=f"{type(exc).__name__}: {exc}",
        )

    if expected_model_id is not None and served_model_id != expected_model_id:
        raise RuntimeError(
            f"Server returned model_id '{served_model_id}' for task '{task.id}', "
            f"expected '{expected_model_id}'"
        )

    # A zero resume count alone does not exclude KV page reuse on Splash.
    cached = ((body.get("usage") or {}).get("prompt_tokens_details") or {}).get("cached_tokens")
    cache = (body.get("metrics") or {}).get("cache") or {}
    for field, value in (
        ("cached_tokens", cached),
        ("deduplicated_tokens", cache.get("deduplicated_tokens")),
    ):
        if type(value) is not int or value != 0:
            raise RuntimeError(f"Cannot verify cold run for {task.id}: expected {field} = 0")
    if cache.get("status") != "miss":
        raise RuntimeError(f"Cannot verify cold run for {task.id}: expected cache miss")

    evaluation = evaluate_task(task, content)
    if telemetry.finish_reason == "length" and not evaluation.passed:
        evaluation = EvaluationResult(
            passed=evaluation.passed,
            score=evaluation.score,
            checks=evaluation.checks,
            notes=[*evaluation.notes, "truncated: finish_reason=length"],
        )

    return TaskRun(
        task_id=task.id,
        category=task.category,
        quant=quant,
        mode=mode.name,
        run_index=run_index,
        is_repeat=is_repeat,
        timestamp_utc=timestamp,
        served_model_id=served_model_id,
        content=content,
        reasoning_content=reasoning,
        error=None,
        telemetry=telemetry,
        evaluation=evaluation,
    )


def run_quant_series(
    *,
    transport: HttpTransport,
    suite: SuiteSpec,
    quant: str,
    served_model_alias: str | None = None,
    modes: tuple[ThinkingMode, ...] = DEFAULT_MODES,
    engine_flags: list[str] | None = None,
    timeout_s: float = 180.0,
    host_swap_before_mib: float | None = None,
    host_swap_after_fn: Any | None = None,
    progress_cb: Any | None = None,
) -> QuantSeries:
    """Run all tasks across all modes (plus determinism repeats on smoke tasks) for one quant."""
    verified_model_id = verify_active_quant(transport, expected_quant=quant)
    request_model = served_model_alias if served_model_alias is not None else verified_model_id

    status_before_raw = transport.get_json("/status", timeout_s=10.0)
    engine_build_id = ((status_before_raw.get("identity") or {}).get("cache") or {}).get("build_id")
    status_before: SeriesSnapshot = extract_status_snapshot(
        status_before_raw, host_swap_used_mib=host_swap_before_mib
    )

    started_utc = _utc_now()
    runs: list[TaskRun] = []

    for mode in modes:
        for task in suite.tasks:
            run = execute_task_call(
                transport=transport,
                task=task,
                quant=quant,
                served_model_alias=request_model,
                mode=mode,
                run_index=1,
                is_repeat=False,
                expected_model_id=verified_model_id,
                timeout_s=timeout_s,
            )
            runs.append(run)
            if progress_cb is not None:
                progress_cb(run)

        if mode.name == modes[0].name:
            for task in suite.tasks:
                if task.smoke_repeat:
                    rep = execute_task_call(
                        transport=transport,
                        task=task,
                        quant=quant,
                        served_model_alias=request_model,
                        mode=mode,
                        run_index=2,
                        is_repeat=True,
                        expected_model_id=verified_model_id,
                        timeout_s=timeout_s,
                    )
                    runs.append(rep)
                    if progress_cb is not None:
                        progress_cb(rep)

    finished_utc = _utc_now()
    status_after: SeriesSnapshot | None = None
    try:
        status_after_raw = transport.get_json("/status", timeout_s=10.0)
        if not isinstance(status_after_raw, dict):
            raise ValueError(f"/status returned {type(status_after_raw).__name__}")
        swap_after = host_swap_after_fn() if host_swap_after_fn is not None else None
        status_after = extract_status_snapshot(status_after_raw, host_swap_used_mib=swap_after)
    except (
        urllib.error.URLError,
        http.client.HTTPException,
        TimeoutError,
        json.JSONDecodeError,
        OSError,
        KeyError,
        ValueError,
        TypeError,
        AttributeError,
    ):
        status_after = None

    return QuantSeries(
        request_protocol="splash-cold-v2",
        quant=quant,
        model_id=verified_model_id,
        engine_build_id=str(engine_build_id) if engine_build_id is not None else None,
        engine_flags=list(engine_flags or []),
        started_utc=started_utc,
        finished_utc=finished_utc,
        suite_name=suite.name,
        suite_version=suite.version,
        suite_sha256=suite.sha256,
        modes=modes,
        status_before=status_before,
        status_after=status_after,
        runs=tuple(runs),
    )

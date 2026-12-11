"""Versioned data schema for Qwen4 IQ1 benchmark runs and artifacts."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any

SCHEMA_VERSION = "1.0.0"


@dataclass(frozen=True)
class TaskSpec:
    """Definition of a single deterministic benchmark task."""

    id: str
    category: str
    title: str
    evaluator: str
    prompt: str
    params: dict[str, Any] = field(default_factory=dict)
    smoke_repeat: bool = False
    context_template: dict[str, Any] | None = None

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> TaskSpec:
        return cls(
            id=str(data["id"]),
            category=str(data["category"]),
            title=str(data["title"]),
            evaluator=str(data["evaluator"]),
            prompt=str(data["prompt"]),
            params=dict(data.get("params", {})),
            smoke_repeat=bool(data.get("smoke_repeat", False)),
            context_template=(
                dict(data["context_template"]) if data.get("context_template") is not None else None
            ),
        )


@dataclass(frozen=True)
class SuiteSpec:
    """Loaded benchmark suite with content fingerprint."""

    name: str
    version: str
    description: str
    tasks: tuple[TaskSpec, ...]
    sha256: str = ""

    @classmethod
    def from_dict(cls, data: dict[str, Any], *, sha256: str = "") -> SuiteSpec:
        return cls(
            name=str(data["name"]),
            version=str(data["version"]),
            description=str(data.get("description", "")),
            tasks=tuple(TaskSpec.from_dict(item) for item in data["tasks"]),
            sha256=sha256,
        )


@dataclass(frozen=True)
class ThinkingMode:
    """Explicit per-request thinking configuration."""

    name: str
    enable_thinking: bool
    reasoning_effort: str | None
    thinking_budget_tokens: int | None
    max_tokens: int
    temperature: float = 0.0
    presence_penalty: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ThinkingMode:
        return cls(
            name=str(data["name"]),
            enable_thinking=bool(data["enable_thinking"]),
            reasoning_effort=(
                str(data["reasoning_effort"]) if data.get("reasoning_effort") is not None else None
            ),
            thinking_budget_tokens=(
                int(data["thinking_budget_tokens"])
                if data.get("thinking_budget_tokens") is not None
                else None
            ),
            max_tokens=int(data["max_tokens"]),
            temperature=float(data.get("temperature", 0.0)),
            presence_penalty=float(data.get("presence_penalty", 0.0)),
        )


@dataclass(frozen=True)
class Telemetry:
    """Normalized per-call latency, token, cache, and speculation telemetry."""

    wall_ms: float
    ttft_ms: float | None
    decode_tok_s: float | None
    prefill_tok_s: float | None
    prompt_tokens: int
    completion_tokens: int
    reasoning_tokens: int
    answer_tokens: int
    cached_tokens: int | None
    cache_status: str | None
    drafted_tokens: int | None
    accepted_draft_tokens: int | None
    draft_acceptance_rate: float | None
    finish_reason: str | None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Telemetry:
        raw_cached = data.get("cached_tokens")
        return cls(
            wall_ms=float(data["wall_ms"]),
            ttft_ms=float(data["ttft_ms"]) if data.get("ttft_ms") is not None else None,
            decode_tok_s=(
                float(data["decode_tok_s"]) if data.get("decode_tok_s") is not None else None
            ),
            prefill_tok_s=(
                float(data["prefill_tok_s"]) if data.get("prefill_tok_s") is not None else None
            ),
            prompt_tokens=int(data["prompt_tokens"]),
            completion_tokens=int(data["completion_tokens"]),
            reasoning_tokens=int(data["reasoning_tokens"]),
            answer_tokens=int(data["answer_tokens"]),
            cached_tokens=int(raw_cached) if raw_cached is not None else None,
            cache_status=(
                str(data["cache_status"]) if data.get("cache_status") is not None else None
            ),
            drafted_tokens=(
                int(data["drafted_tokens"]) if data.get("drafted_tokens") is not None else None
            ),
            accepted_draft_tokens=(
                int(data["accepted_draft_tokens"])
                if data.get("accepted_draft_tokens") is not None
                else None
            ),
            draft_acceptance_rate=(
                float(data["draft_acceptance_rate"])
                if data.get("draft_acceptance_rate") is not None
                else None
            ),
            finish_reason=(
                str(data["finish_reason"]) if data.get("finish_reason") is not None else None
            ),
        )


@dataclass(frozen=True)
class EvaluationResult:
    """Granular deterministic grading result for one model output."""

    passed: bool
    score: float
    checks: dict[str, bool]
    notes: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> EvaluationResult:
        return cls(
            passed=bool(data["passed"]),
            score=float(data["score"]),
            checks={str(k): bool(v) for k, v in data["checks"].items()},
            notes=[str(n) for n in data.get("notes", [])],
        )


@dataclass(frozen=True)
class TaskRun:
    """One executed benchmark call with raw sanitized output and grading."""

    task_id: str
    category: str
    quant: str
    mode: str
    run_index: int
    is_repeat: bool
    timestamp_utc: str
    served_model_id: str
    content: str
    reasoning_content: str
    error: str | None
    telemetry: Telemetry
    evaluation: EvaluationResult

    def to_dict(self) -> dict[str, Any]:
        return {
            "task_id": self.task_id,
            "category": self.category,
            "quant": self.quant,
            "mode": self.mode,
            "run_index": self.run_index,
            "is_repeat": self.is_repeat,
            "timestamp_utc": self.timestamp_utc,
            "served_model_id": self.served_model_id,
            "content": self.content,
            "reasoning_content": self.reasoning_content,
            "error": self.error,
            "telemetry": self.telemetry.to_dict(),
            "evaluation": self.evaluation.to_dict(),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> TaskRun:
        return cls(
            task_id=str(data["task_id"]),
            category=str(data["category"]),
            quant=str(data["quant"]),
            mode=str(data["mode"]),
            run_index=int(data["run_index"]),
            is_repeat=bool(data.get("is_repeat", False)),
            timestamp_utc=str(data["timestamp_utc"]),
            served_model_id=str(data["served_model_id"]),
            content=str(data.get("content", "")),
            reasoning_content=str(data.get("reasoning_content", "")),
            error=str(data["error"]) if data.get("error") is not None else None,
            telemetry=Telemetry.from_dict(data["telemetry"]),
            evaluation=EvaluationResult.from_dict(data["evaluation"]),
        )


@dataclass(frozen=True)
class SeriesSnapshot:
    """Allowlisted server & host telemetry captured before/after a quant series."""

    ready: bool
    memory_pressure: str | None
    thermal_state: str | None
    growth_allowed: bool | None
    denied_reservations: int | None
    host_available_mib: float | None
    phys_footprint_mib: float | None
    streamed_experts_active: bool
    kv_spill_active: bool
    requests_completed: int | None
    host_swap_used_mib: float | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> SeriesSnapshot:
        return cls(
            ready=bool(data["ready"]),
            memory_pressure=(
                str(data["memory_pressure"]) if data.get("memory_pressure") is not None else None
            ),
            thermal_state=(
                str(data["thermal_state"]) if data.get("thermal_state") is not None else None
            ),
            growth_allowed=(
                bool(data["growth_allowed"]) if data.get("growth_allowed") is not None else None
            ),
            denied_reservations=(
                int(data["denied_reservations"])
                if data.get("denied_reservations") is not None
                else None
            ),
            host_available_mib=(
                float(data["host_available_mib"])
                if data.get("host_available_mib") is not None
                else None
            ),
            phys_footprint_mib=(
                float(data["phys_footprint_mib"])
                if data.get("phys_footprint_mib") is not None
                else None
            ),
            streamed_experts_active=bool(data.get("streamed_experts_active", False)),
            kv_spill_active=bool(data.get("kv_spill_active", False)),
            requests_completed=(
                int(data["requests_completed"])
                if data.get("requests_completed") is not None
                else None
            ),
            host_swap_used_mib=(
                float(data["host_swap_used_mib"])
                if data.get("host_swap_used_mib") is not None
                else None
            ),
        )


@dataclass(frozen=True)
class QuantSeries:
    """All runs, suite provenance, and server metadata for a single quant variant."""

    quant: str
    model_id: str
    engine_build_id: str | None
    engine_flags: list[str]
    started_utc: str
    finished_utc: str
    status_before: SeriesSnapshot | None
    status_after: SeriesSnapshot | None
    runs: tuple[TaskRun, ...]
    suite_name: str = ""
    suite_version: str = ""
    suite_sha256: str = ""
    modes: tuple[ThinkingMode, ...] = ()
    request_protocol: str = "legacy"

    def to_dict(self) -> dict[str, Any]:
        return {
            "quant": self.quant,
            "request_protocol": self.request_protocol,
            "model_id": self.model_id,
            "engine_build_id": self.engine_build_id,
            "engine_flags": list(self.engine_flags),
            "started_utc": self.started_utc,
            "finished_utc": self.finished_utc,
            "suite_name": self.suite_name,
            "suite_version": self.suite_version,
            "suite_sha256": self.suite_sha256,
            "modes": [m.to_dict() for m in self.modes],
            "status_before": self.status_before.to_dict() if self.status_before else None,
            "status_after": self.status_after.to_dict() if self.status_after else None,
            "runs": [run.to_dict() for run in self.runs],
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> QuantSeries:
        return cls(
            quant=str(data["quant"]),
            request_protocol=str(data.get("request_protocol", "legacy")),
            model_id=str(data["model_id"]),
            engine_build_id=(
                str(data["engine_build_id"]) if data.get("engine_build_id") is not None else None
            ),
            engine_flags=[str(f) for f in data.get("engine_flags", [])],
            started_utc=str(data["started_utc"]),
            finished_utc=str(data["finished_utc"]),
            suite_name=str(data.get("suite_name", "")),
            suite_version=str(data.get("suite_version", "")),
            suite_sha256=str(data.get("suite_sha256", "")),
            modes=tuple(ThinkingMode.from_dict(m) for m in data.get("modes", [])),
            status_before=(
                SeriesSnapshot.from_dict(data["status_before"])
                if data.get("status_before") is not None
                else None
            ),
            status_after=(
                SeriesSnapshot.from_dict(data["status_after"])
                if data.get("status_after") is not None
                else None
            ),
            runs=tuple(TaskRun.from_dict(r) for r in data["runs"]),
        )


@dataclass(frozen=True)
class BenchmarkArtifact:
    """Top-level versioned JSON artifact shared by CLI, report generator, and Gradio Space."""

    schema_version: str
    created_utc: str
    suite_name: str
    suite_version: str
    hardware: dict[str, Any]
    checkpoint_repo: str
    drafter_repo: str
    modes: tuple[ThinkingMode, ...]
    series: tuple[QuantSeries, ...]
    suite_sha256: str = ""
    grading_suite_sha256: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "created_utc": self.created_utc,
            "suite_name": self.suite_name,
            "suite_version": self.suite_version,
            "suite_sha256": self.suite_sha256,
            "grading_suite_sha256": self.grading_suite_sha256,
            "hardware": dict(self.hardware),
            "checkpoint_repo": self.checkpoint_repo,
            "drafter_repo": self.drafter_repo,
            "modes": [m.to_dict() for m in self.modes],
            "series": [s.to_dict() for s in self.series],
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> BenchmarkArtifact:
        return cls(
            schema_version=str(data["schema_version"]),
            created_utc=str(data["created_utc"]),
            suite_name=str(data["suite_name"]),
            suite_version=str(data["suite_version"]),
            suite_sha256=str(data.get("suite_sha256", "")),
            grading_suite_sha256=(
                str(data["grading_suite_sha256"])
                if data.get("grading_suite_sha256") is not None
                else None
            ),
            hardware=dict(data.get("hardware", {})),
            checkpoint_repo=str(data["checkpoint_repo"]),
            drafter_repo=str(data["drafter_repo"]),
            modes=tuple(ThinkingMode.from_dict(m) for m in data["modes"]),
            series=tuple(QuantSeries.from_dict(s) for s in data["series"]),
        )

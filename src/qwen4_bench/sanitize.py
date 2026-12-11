"""Allowlist sanitization and leak detection for published benchmark artifacts."""

from __future__ import annotations

import ipaddress
import json
import re
from typing import Any

from qwen4_bench.schema import SCHEMA_VERSION, BenchmarkArtifact, SeriesSnapshot

_FORBIDDEN_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("bearer_token", re.compile(r"Bearer\s+[A-Za-z0-9._\-]{8,}", re.IGNORECASE)),
    ("hf_token", re.compile(r"\bhf_[A-Za-z0-9]{20,}\b")),
    ("tailscale_domain", re.compile(r"[A-Za-z0-9\-]+\.ts\.net\b", re.IGNORECASE)),
    ("user_home_path", re.compile(r"/(?:Users|home)/[A-Za-z0-9._\-]+/")),
)

_IPV4_CANDIDATE_RE = re.compile(r"\b(?:\d{1,3}\.){3}\d{1,3}\b")
_CGNAT_NET = ipaddress.ip_network("100.64.0.0/10")
_RFC1918_NETS = (
    ipaddress.ip_network("10.0.0.0/8"),
    ipaddress.ip_network("172.16.0.0/12"),
    ipaddress.ip_network("192.168.0.0/16"),
    ipaddress.ip_network("169.254.0.0/16"),
)


def matches_quant_tag(model_id: str, quant: str) -> bool:
    """Match a complete quant tag at a delimiter boundary (never a prefix like UD-IQ1_M-v2)."""
    return bool(re.search(rf"(?:^|[:/\-]){re.escape(quant)}$", model_id))


def extract_status_snapshot(
    status_payload: dict[str, Any],
    *,
    host_swap_used_mib: float | None = None,
) -> SeriesSnapshot:
    """Extract only allowlisted, non-sensitive operational fields from Splash /status."""
    gov = status_payload.get("memory_governor") or {}
    host_tel = gov.get("host_telemetry") or {}
    budget = (status_payload.get("memory_plan") or {}).get("budget") or {}
    reqs = status_payload.get("requests") or {}

    def _to_mib(val: Any) -> float | None:
        if val is None:
            return None
        return round(float(val) / (1024.0 * 1024.0), 2)

    return SeriesSnapshot(
        ready=bool(status_payload.get("ready", False)),
        memory_pressure=(
            str(status_payload["memory_pressure"])
            if status_payload.get("memory_pressure") is not None
            else None
        ),
        thermal_state=(
            str(status_payload["thermal_state"])
            if status_payload.get("thermal_state") is not None
            else None
        ),
        growth_allowed=(
            bool(gov["growth_allowed"]) if gov.get("growth_allowed") is not None else None
        ),
        denied_reservations=(
            int(gov["denied_reservations"]) if gov.get("denied_reservations") is not None else None
        ),
        host_available_mib=_to_mib(gov.get("host_available_bytes")),
        phys_footprint_mib=_to_mib(host_tel.get("phys_footprint_bytes")),
        streamed_experts_active=status_payload.get("streamed_experts") is not None,
        kv_spill_active=budget.get("kv_spill") is not None,
        requests_completed=(int(reqs["completed"]) if reqs.get("completed") is not None else None),
        host_swap_used_mib=(
            round(float(host_swap_used_mib), 2) if host_swap_used_mib is not None else None
        ),
    )


def find_sensitive_leaks(text: str) -> list[str]:
    """Return redacted descriptions of any forbidden secrets, paths, or private/overlay IPs."""
    findings: list[str] = []
    for name, pattern in _FORBIDDEN_PATTERNS:
        match = pattern.search(text)
        if match:
            findings.append(
                f"{name}: redacted ({len(match.group(0))} chars at offset {match.start()})"
            )

    seen_ips: set[str] = set()
    for match in _IPV4_CANDIDATE_RE.finditer(text):
        candidate = match.group(0)
        if candidate in seen_ips:
            continue
        seen_ips.add(candidate)
        try:
            ip = ipaddress.ip_address(candidate)
        except ValueError:
            continue
        if ip in _CGNAT_NET:
            findings.append(f"cgnat_tailscale_ip: redacted (offset {match.start()})")
        elif any(ip in net for net in _RFC1918_NETS):
            findings.append(f"private_ip: redacted (offset {match.start()})")
    return findings


def validate_artifact(
    artifact: BenchmarkArtifact,
    *,
    require_cold_non_repeats: bool = True,
) -> list[str]:
    """Validate schema version, mode integrity, quant isolation, cache hygiene, and leaks."""
    errors: list[str] = []

    if artifact.schema_version != SCHEMA_VERSION:
        errors.append(
            f"unsupported schema_version '{artifact.schema_version}' (expected '{SCHEMA_VERSION}')"
        )
    if len(artifact.series) < 1:
        errors.append("artifact contains no quant series")

    if len({s.request_protocol for s in artifact.series}) > 1:
        errors.append("series were executed with different request protocols")

    declared_modes = {m.name for m in artifact.modes}
    if not declared_modes:
        errors.append("artifact declares no thinking modes")

    serialized = json.dumps(artifact.to_dict(), ensure_ascii=False)
    for leak in find_sensitive_leaks(serialized):
        errors.append(f"sensitive_leak: {leak}")

    seen_quants: set[str] = set()
    seen_model_ids: set[str] = set()
    for series in artifact.series:
        if series.quant in seen_quants:
            errors.append(f"duplicate quant series: {series.quant}")
        seen_quants.add(series.quant)

        if not matches_quant_tag(series.model_id, series.quant):
            errors.append(
                f"series model_id '{series.model_id}' does not end with quant tag '{series.quant}'"
            )
        if series.model_id in seen_model_ids:
            errors.append(f"confounded model_id reused across series: {series.model_id}")
        seen_model_ids.add(series.model_id)

        if (
            artifact.suite_sha256
            and series.suite_sha256
            and series.suite_sha256 != artifact.suite_sha256
        ):
            errors.append(
                f"series {series.quant} suite_sha256 mismatch: {series.suite_sha256} != {artifact.suite_sha256}"
            )
        if series.modes and series.modes != artifact.modes:
            errors.append(f"series {series.quant} mode configuration differs from artifact modes")

        if not series.runs:
            errors.append(f"series {series.quant} has 0 runs")

        seen_run_keys: set[tuple[str, str, bool]] = set()
        for idx, run in enumerate(series.runs):
            run_key = (run.task_id, run.mode, run.is_repeat)
            if run_key in seen_run_keys:
                errors.append(f"duplicate run entry at index {idx} in series {series.quant}")
            seen_run_keys.add(run_key)
            if run.quant != series.quant:
                errors.append(f"run {run.task_id} quant mismatch: {run.quant} != {series.quant}")
            if run.mode not in declared_modes:
                errors.append(
                    f"run {run.task_id} ({series.quant}) references undeclared mode '{run.mode}'"
                )

            is_transport_error = run.error is not None and run.telemetry.finish_reason == "error"
            if not is_transport_error and run.served_model_id != series.model_id:
                errors.append(
                    f"run {run.task_id} ({series.quant}) served_model_id '{run.served_model_id}' "
                    f"!= series model_id '{series.model_id}'"
                )

            if require_cold_non_repeats and not run.is_repeat and run.error is None:
                if run.telemetry.cache_status == "hit":
                    errors.append(
                        f"cold run {run.task_id} ({series.quant}/{run.mode}) reported cache_status='hit'"
                    )
                elif run.telemetry.cached_tokens is None:
                    errors.append(
                        f"cold run {run.task_id} ({series.quant}/{run.mode}) missing cached_tokens telemetry"
                    )
                elif run.telemetry.cached_tokens > 0:
                    errors.append(
                        f"cold run {run.task_id} ({series.quant}/{run.mode}) had prefix cache hit "
                        f"({run.telemetry.cached_tokens} cached_tokens)"
                    )

    return errors

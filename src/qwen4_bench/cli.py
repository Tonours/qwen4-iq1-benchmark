"""Command-line interface for running, rescoring, validating, and reporting benchmarks."""

from __future__ import annotations

import argparse
import dataclasses
import json
import math
import os
import sys
from datetime import UTC, datetime
from pathlib import Path

from qwen4_bench.evaluators import (
    SandboxUnavailableError,
    evaluate_task,
    preflight_python_sandbox,
)
from qwen4_bench.report import generate_report
from qwen4_bench.runner import DEFAULT_MODES, UrllibTransport, run_quant_series
from qwen4_bench.sanitize import validate_artifact
from qwen4_bench.schema import (
    SCHEMA_VERSION,
    BenchmarkArtifact,
    EvaluationResult,
    QuantSeries,
    TaskRun,
)
from qwen4_bench.suite import load_suite


def _resolve_api_key(args: argparse.Namespace) -> str:
    if args.api_key_file:
        return Path(args.api_key_file).read_text(encoding="utf-8").strip()
    env_key = os.environ.get("SPLASH_API_KEY", "").strip()
    if env_key:
        return env_key
    raise SystemExit("Error: provide --api-key-file or set SPLASH_API_KEY")


def _cmd_run_series(args: argparse.Namespace) -> int:
    suite = load_suite(Path(args.suite))
    if any(t.evaluator == "python_code" for t in suite.tasks):
        try:
            preflight_python_sandbox()
        except SandboxUnavailableError as exc:
            print(f"ERROR: {exc}", file=sys.stderr)
            return 1
    api_key = _resolve_api_key(args)
    transport = UrllibTransport(base_url=args.base_url, api_key=api_key)

    def _on_progress(run: TaskRun) -> None:
        status = "PASS" if run.evaluation.passed else "FAIL"
        rep = " [repeat]" if run.is_repeat else ""
        tps = f"{run.telemetry.decode_tok_s:.1f} tok/s" if run.telemetry.decode_tok_s else "n/a"
        print(
            f"[{run.quant}/{run.mode}] {run.task_id}{rep}: {status} "
            f"(score={run.evaluation.score:.2f}, {tps}, "
            f"reason={run.telemetry.reasoning_tokens}, ans={run.telemetry.answer_tokens}, "
            f"cached={run.telemetry.cached_tokens}, finish={run.telemetry.finish_reason})",
            flush=True,
        )

    series = run_quant_series(
        transport=transport,
        suite=suite,
        quant=args.quant,
        served_model_alias=args.served_model_name,
        modes=DEFAULT_MODES,
        engine_flags=list(args.engine_flag or []),
        timeout_s=args.timeout,
        host_swap_before_mib=args.swap_before_mib,
        progress_cb=_on_progress,
    )

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(
        json.dumps(series.to_dict(), indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(f"Saved series {series.quant} ({len(series.runs)} runs) -> {out_path}")
    return 0


def _parse_series_swaps(entries: list[str]) -> dict[str, tuple[float, float]]:
    parsed: dict[str, tuple[float, float]] = {}
    for raw in entries:
        parts = raw.split(":")
        if len(parts) != 3:
            raise SystemExit(f"Invalid --series-swap '{raw}'; expected QUANT:BEFORE_MIB:AFTER_MIB")
        quant = parts[0].strip()
        if not quant or quant in parsed:
            raise SystemExit(f"Invalid or duplicate --series-swap quant '{quant}'")
        before_val = float(parts[1])
        after_val = float(parts[2])
        if not (
            math.isfinite(before_val)
            and math.isfinite(after_val)
            and before_val >= 0.0
            and after_val >= 0.0
        ):
            raise SystemExit(f"Invalid --series-swap values for '{quant}': must be finite and >= 0")
        parsed[quant] = (before_val, after_val)
    return parsed


def _expected_run_keys(suite, modes) -> set[tuple[str, str, bool]]:
    expected: set[tuple[str, str, bool]] = set()
    for mode in modes:
        for task in suite.tasks:
            expected.add((task.id, mode.name, False))
        if modes and mode.name == modes[0].name:
            for task in suite.tasks:
                if task.smoke_repeat:
                    expected.add((task.id, mode.name, True))
    return expected


def _cmd_merge(args: argparse.Namespace) -> int:
    suite = load_suite(Path(args.suite))
    swaps = _parse_series_swaps(list(args.series_swap or []))
    loaded: list[QuantSeries] = []
    for p in args.series:
        s = QuantSeries.from_dict(json.loads(Path(p).read_text(encoding="utf-8")))
        if not s.suite_sha256:
            if not args.allow_legacy_provenance:
                print(
                    f"ERROR: series '{s.quant}' is missing suite_sha256 provenance "
                    "(pass --allow-legacy-provenance to accept legacy series files)",
                    file=sys.stderr,
                )
                return 1
        elif s.suite_sha256 != suite.sha256:
            print(
                f"ERROR: series '{s.quant}' suite_sha256 ({s.suite_sha256}) "
                f"does not match suite '{suite.name}' ({suite.sha256})",
                file=sys.stderr,
            )
            return 1
        if s.quant in swaps:
            before_mib, after_mib = swaps[s.quant]
            if s.status_before is None or s.status_after is None:
                print(
                    f"ERROR: --series-swap for '{s.quant}' requires both status_before and status_after snapshots",
                    file=sys.stderr,
                )
                return 1
            sb = dataclasses.replace(s.status_before, host_swap_used_mib=before_mib)
            sa = dataclasses.replace(s.status_after, host_swap_used_mib=after_mib)
            s = dataclasses.replace(s, status_before=sb, status_after=sa)
        loaded.append(s)

    modes_candidates = [s.modes for s in loaded if s.modes]
    if len(modes_candidates) < len(loaded) and not args.allow_legacy_provenance:
        print(
            "ERROR: one or more series omit thinking modes metadata "
            "(pass --allow-legacy-provenance to fall back to defaults)",
            file=sys.stderr,
        )
        return 1
    if modes_candidates:
        if any(m != modes_candidates[0] for m in modes_candidates[1:]):
            print("ERROR: series were executed with different thinking modes", file=sys.stderr)
            return 1
        artifact_modes = modes_candidates[0]
    else:
        artifact_modes = DEFAULT_MODES

    unmatched_swaps = sorted(set(swaps.keys()) - {s.quant for s in loaded})
    if unmatched_swaps:
        print(
            f"ERROR: --series-swap references unknown quant(s): {unmatched_swaps}",
            file=sys.stderr,
        )
        return 1

    expected_keys = _expected_run_keys(suite, artifact_modes)
    for s in loaded:
        actual_list = [(r.task_id, r.mode, r.is_repeat) for r in s.runs]
        actual_keys = set(actual_list)
        if len(actual_list) != len(actual_keys):
            print(
                f"ERROR: series '{s.quant}' contains duplicate (task_id, mode, is_repeat) runs",
                file=sys.stderr,
            )
            return 1
        missing = sorted(expected_keys - actual_keys)
        extra = sorted(actual_keys - expected_keys)
        if missing or extra:
            print(
                f"ERROR: series '{s.quant}' run matrix mismatch: "
                f"missing={len(missing)}, extra={len(extra)}",
                file=sys.stderr,
            )
            return 1

    artifact = BenchmarkArtifact(
        schema_version=SCHEMA_VERSION,
        created_utc=datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        suite_name=suite.name,
        suite_version=suite.version,
        suite_sha256=suite.sha256,
        hardware={
            "device": args.device,
            "ram_gib": args.ram_gib,
            "os": args.os_version,
            "engine": args.engine_label,
        },
        checkpoint_repo=args.checkpoint_repo,
        drafter_repo=args.drafter_repo,
        modes=artifact_modes,
        series=tuple(loaded),
    )
    errors = validate_artifact(artifact, require_cold_non_repeats=not args.allow_cache_hits)
    if errors:
        print("Artifact validation failed:", file=sys.stderr)
        for err in errors:
            print(f"  - {err}", file=sys.stderr)
        return 1

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(
        json.dumps(artifact.to_dict(), indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    print(f"Merged {len(loaded)} series -> {out_path}")
    return 0


def _cmd_rescore(args: argparse.Namespace) -> int:
    suite = load_suite(Path(args.suite))
    tasks_by_id = {t.id: t for t in suite.tasks}
    artifact_path = Path(args.artifact)
    artifact = BenchmarkArtifact.from_dict(json.loads(artifact_path.read_text(encoding="utf-8")))

    needs_python_sandbox = any(
        run.error is None
        and run.task_id in tasks_by_id
        and tasks_by_id[run.task_id].evaluator == "python_code"
        for series in artifact.series
        for run in series.runs
    )
    if needs_python_sandbox:
        try:
            preflight_python_sandbox()
        except SandboxUnavailableError as exc:
            print(f"ERROR: {exc}", file=sys.stderr)
            return 1

    if not args.allow_suite_update:
        if artifact.suite_sha256 and artifact.suite_sha256 != suite.sha256:
            print(
                f"ERROR: suite SHA-256 ({suite.sha256}) differs from artifact ({artifact.suite_sha256}); "
                "pass --allow-suite-update if evaluator/suite rules were intentionally refined.",
                file=sys.stderr,
            )
            return 1
        for series in artifact.series:
            if series.suite_sha256 and series.suite_sha256 != suite.sha256:
                print(
                    f"ERROR: series '{series.quant}' suite SHA-256 ({series.suite_sha256}) "
                    f"differs from suite ({suite.sha256}); pass --allow-suite-update to override.",
                    file=sys.stderr,
                )
                return 1

    new_series: list[QuantSeries] = []
    for series in artifact.series:
        rescored_runs: list[TaskRun] = []
        for run in series.runs:
            task = tasks_by_id[run.task_id]
            if run.error is None:
                new_eval = evaluate_task(task, run.content)
                if run.telemetry.finish_reason == "length" and not new_eval.passed:
                    new_eval = EvaluationResult(
                        passed=new_eval.passed,
                        score=new_eval.score,
                        checks=new_eval.checks,
                        notes=[*new_eval.notes, "truncated: finish_reason=length"],
                    )
            else:
                new_eval = run.evaluation
            rescored_runs.append(dataclasses.replace(run, evaluation=new_eval))
        # Preserve original execution suite_sha256; do not overwrite with refined grading suite hash
        new_series.append(
            dataclasses.replace(
                series,
                suite_name=series.suite_name or suite.name,
                suite_version=series.suite_version or suite.version,
                modes=series.modes or artifact.modes,
                runs=tuple(rescored_runs),
            )
        )

    updated = dataclasses.replace(
        artifact,
        grading_suite_sha256=suite.sha256,
        series=tuple(new_series),
    )
    out = Path(args.output) if args.output else artifact_path
    out.write_text(
        json.dumps(updated.to_dict(), indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(f"Rescored -> {out}")
    return 0


def _cmd_validate(args: argparse.Namespace) -> int:
    artifact = BenchmarkArtifact.from_dict(
        json.loads(Path(args.artifact).read_text(encoding="utf-8"))
    )
    errors = validate_artifact(artifact, require_cold_non_repeats=not args.allow_cache_hits)
    if errors:
        for err in errors:
            print(f"ERROR: {err}", file=sys.stderr)
        return 1
    total_runs = sum(len(s.runs) for s in artifact.series)
    print(f"OK: {len(artifact.series)} series, {total_runs} runs, 0 leaks, 0 schema errors.")
    return 0


def _cmd_report(args: argparse.Namespace) -> int:
    artifact = BenchmarkArtifact.from_dict(
        json.loads(Path(args.artifact).read_text(encoding="utf-8"))
    )
    md = generate_report(artifact)
    out_path = Path(args.output)
    if args.check:
        if not out_path.exists():
            print(f"ERROR: {out_path} does not exist", file=sys.stderr)
            return 1
        existing = out_path.read_text(encoding="utf-8")
        if existing != md:
            print(f"ERROR: {out_path} is out of sync with {args.artifact}", file=sys.stderr)
            return 1
        print(f"OK: {out_path} matches {args.artifact}")
        return 0
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(md, encoding="utf-8")
    print(f"Generated report -> {out_path}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="qwen4-bench",
        description="Controlled A/B benchmark runner & reporter for Qwen4-35B-A3B IQ1 quants",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_run = sub.add_parser("run-series", help="Run benchmark suite against active Splash server")
    p_run.add_argument("--suite", required=True, help="Path to suite JSON file")
    p_run.add_argument("--quant", required=True, help="Expected quant tag (e.g. UD-IQ1_M)")
    p_run.add_argument(
        "--base-url", required=True, help="Server base URL (e.g. http://127.0.0.1:18084)"
    )
    p_run.add_argument("--api-key-file", help="Path to file containing Bearer API key")
    p_run.add_argument(
        "--served-model-name",
        default=None,
        help="Optional model alias; defaults to verified /v1/models ID",
    )
    p_run.add_argument("--timeout", type=float, default=180.0)
    p_run.add_argument("--swap-before-mib", type=float, default=None)
    p_run.add_argument("--engine-flag", action="append", default=[])
    p_run.add_argument("--output", required=True, help="Output path for single-series JSON")
    p_run.set_defaults(func=_cmd_run_series)

    p_merge = sub.add_parser(
        "merge", help="Merge per-quant series JSON files into versioned artifact"
    )
    p_merge.add_argument("--suite", required=True)
    p_merge.add_argument("--series", nargs="+", required=True)
    p_merge.add_argument("--output", required=True)
    p_merge.add_argument("--device", default="Apple M4 (Mac mini)")
    p_merge.add_argument("--ram-gib", type=int, default=16)
    p_merge.add_argument("--os-version", default="macOS 27.2.1")
    p_merge.add_argument(
        "--engine-label",
        default="Splash 1.8.0 (patched, --cached-states int8, --max-cache-disk 0)",
    )
    p_merge.add_argument(
        "--checkpoint-repo",
        default="lavendercomputing/Qwen4-35B-A3B-abliterated-GGUF",
    )
    p_merge.add_argument("--drafter-repo", default="incoai/Qwen4-35B-A3B-DFlash2")
    p_merge.add_argument(
        "--series-swap",
        action="append",
        default=[],
        help="Optional host swap override in QUANT:BEFORE_MIB:AFTER_MIB format",
    )
    p_merge.add_argument("--allow-cache-hits", action="store_true")
    p_merge.add_argument("--allow-legacy-provenance", action="store_true")
    p_merge.set_defaults(func=_cmd_merge)

    p_rescore = sub.add_parser("rescore", help="Re-evaluate raw outputs against suite evaluators")
    p_rescore.add_argument("--suite", required=True)
    p_rescore.add_argument("--artifact", required=True)
    p_rescore.add_argument("--output")
    p_rescore.add_argument("--allow-suite-update", action="store_true")
    p_rescore.set_defaults(func=_cmd_rescore)

    p_val = sub.add_parser(
        "validate", help="Validate artifact schema, cache hygiene, and secret leaks"
    )
    p_val.add_argument("artifact")
    p_val.add_argument("--allow-cache-hits", action="store_true")
    p_val.set_defaults(func=_cmd_validate)

    p_rep = sub.add_parser("report", help="Generate or verify Markdown report from artifact")
    p_rep.add_argument("artifact")
    p_rep.add_argument("--output", default="REPORT.md")
    p_rep.add_argument("--check", action="store_true")
    p_rep.set_defaults(func=_cmd_report)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())

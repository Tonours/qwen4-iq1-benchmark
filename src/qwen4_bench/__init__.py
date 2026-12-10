"""Controlled A/B quality & telemetry benchmark toolkit for Qwen4-35B-A3B IQ1 quants."""

from qwen4_bench.evaluators import evaluate_task
from qwen4_bench.report import generate_report
from qwen4_bench.runner import DEFAULT_MODES, run_quant_series
from qwen4_bench.sanitize import find_sensitive_leaks, validate_artifact
from qwen4_bench.schema import (
    SCHEMA_VERSION,
    BenchmarkArtifact,
    EvaluationResult,
    QuantSeries,
    SeriesSnapshot,
    SuiteSpec,
    TaskRun,
    TaskSpec,
    Telemetry,
    ThinkingMode,
)
from qwen4_bench.suite import load_suite

__version__ = "0.1.0"

__all__ = [
    "__version__",
    "SCHEMA_VERSION",
    "DEFAULT_MODES",
    "BenchmarkArtifact",
    "EvaluationResult",
    "QuantSeries",
    "SeriesSnapshot",
    "SuiteSpec",
    "TaskRun",
    "TaskSpec",
    "Telemetry",
    "ThinkingMode",
    "evaluate_task",
    "find_sensitive_leaks",
    "generate_report",
    "load_suite",
    "run_quant_series",
    "validate_artifact",
]

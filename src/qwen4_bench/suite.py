"""Suite loader with deterministic seeded synthetic long-context generation."""

from __future__ import annotations

import hashlib
import json
import random
from pathlib import Path
from typing import Any

from qwen4_bench.schema import SuiteSpec, TaskSpec

_FILLER_MODULES = (
    "scheduler",
    "router",
    "telemetry",
    "cache_index",
    "tokenizer_pool",
    "metrics_sink",
    "health_probe",
    "batch_planner",
    "kv_allocator",
    "stream_codec",
)

_FILLER_EVENTS = (
    "completed periodic checkpoint sweep with zero page faults",
    "validated tensor alignment and updated ring buffer cursor",
    "flushed staging queue after confirming downstream ack",
    "refreshed worker lease and verified checksum digest",
    "rebalanced partition table without interrupting active slots",
    "recorded nominal thermal envelope and stable clock frequency",
    "compacted metadata segments and pruned expired tombstones",
    "verified schema compatibility across internal RPC boundaries",
)


def _hash_suite_dict(raw: dict[str, Any]) -> str:
    canonical = json.dumps(raw, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def compute_suite_sha256(path: Path) -> str:
    """Compute canonical SHA-256 fingerprint of a suite JSON file."""
    return _hash_suite_dict(json.loads(path.read_text(encoding="utf-8")))


def generate_synthetic_haystack(template: dict[str, Any]) -> str:
    """Build a deterministic synthetic technical document with planted facts."""
    seed = int(template["seed"])
    num_sections = int(template["sections"])
    lines_per_section = int(template.get("lines_per_section", 14))
    insertions: dict[int, str] = {int(k): str(v) for k, v in template.get("insertions", {}).items()}
    rng = random.Random(seed)
    doc_id = str(template.get("doc_id", f"doc-{seed}"))

    blocks: list[str] = [f"# Synthetic Technical Log — {doc_id} (seed={seed})"]
    for sec in range(1, num_sections + 1):
        mod = _FILLER_MODULES[(sec - 1) % len(_FILLER_MODULES)]
        lines = [f"## Section {sec:02d} — {mod} operational log"]
        for line_idx in range(1, lines_per_section + 1):
            ev = rng.choice(_FILLER_EVENTS)
            latency = rng.randint(12, 480)
            seq = sec * 1000 + line_idx
            lines.append(
                f"- [entry-{seq}] subsystem={mod} latency_ms={latency} "
                f"batch={rng.randint(1, 8)} status=ok: {ev}."
            )
        if sec in insertions:
            lines.append(f"- [AUTHORITATIVE NOTE] {insertions[sec]}")
        blocks.append("\n".join(lines))
    return "\n\n".join(blocks)


def expand_task_prompt(task: TaskSpec) -> TaskSpec:
    """Return a TaskSpec with any synthetic long-context placeholder expanded."""
    if task.context_template is None:
        return task
    haystack = generate_synthetic_haystack(task.context_template)
    expanded = task.prompt.replace("{{CONTEXT}}", haystack)
    return TaskSpec(
        id=task.id,
        category=task.category,
        title=task.title,
        evaluator=task.evaluator,
        prompt=expanded,
        params=task.params,
        smoke_repeat=task.smoke_repeat,
        context_template=task.context_template,
    )


def load_suite(path: Path) -> SuiteSpec:
    """Load, fingerprint, and expand a JSON benchmark suite from disk (single read)."""
    raw = json.loads(path.read_text(encoding="utf-8"))
    digest = _hash_suite_dict(raw)
    suite = SuiteSpec.from_dict(raw, sha256=digest)
    expanded_tasks = tuple(expand_task_prompt(t) for t in suite.tasks)
    return SuiteSpec(
        name=suite.name,
        version=suite.version,
        description=suite.description,
        tasks=expanded_tasks,
        sha256=digest,
    )

"""Deterministic Markdown report generator from a versioned BenchmarkArtifact."""

from __future__ import annotations

from collections import defaultdict
from statistics import median
from typing import Any

from qwen4_bench.schema import BenchmarkArtifact, QuantSeries, TaskRun


def _avg(values: list[float]) -> float | None:
    return sum(values) / len(values) if values else None


def _fmt(val: float | None, suffix: str = "", digits: int = 1) -> str:
    if val is None:
        return "—"
    return f"{val:.{digits}f}{suffix}"


def _is_cache_hit(run: TaskRun) -> bool:
    return run.telemetry.cache_status == "hit" or (
        run.telemetry.cached_tokens is not None and run.telemetry.cached_tokens > 0
    )


def compute_summary_stats(series: QuantSeries, *, mode: str | None = None) -> dict[str, Any]:
    """Compute aggregate quality and latency metrics over non-repeat runs."""
    runs = [r for r in series.runs if not r.is_repeat and (mode is None or r.mode == mode)]
    total = len(runs)
    passed = sum(1 for r in runs if r.evaluation.passed)
    mean_score = _avg([r.evaluation.score for r in runs]) or 0.0
    ttfts = [r.telemetry.ttft_ms for r in runs if r.telemetry.ttft_ms is not None]
    decodes = [r.telemetry.decode_tok_s for r in runs if r.telemetry.decode_tok_s is not None]
    draft_rates = [
        r.telemetry.draft_acceptance_rate
        for r in runs
        if r.telemetry.draft_acceptance_rate is not None
    ]
    reasoning_toks = [float(r.telemetry.reasoning_tokens) for r in runs]
    answer_toks = [float(r.telemetry.answer_tokens) for r in runs]
    truncated = sum(1 for r in runs if r.telemetry.finish_reason == "length")
    errors = sum(1 for r in runs if r.error is not None)
    cached_hits = sum(1 for r in runs if r.error is None and _is_cache_hit(r))

    return {
        "total": total,
        "passed": passed,
        "pass_rate_pct": (passed / total * 100.0) if total else 0.0,
        "mean_score_pct": mean_score * 100.0,
        "median_ttft_ms": median(ttfts) if ttfts else None,
        "mean_decode_tok_s": _avg(decodes),
        "mean_draft_accept_pct": (_avg(draft_rates) * 100.0) if draft_rates else None,
        "mean_reasoning_tokens": _avg(reasoning_toks),
        "mean_answer_tokens": _avg(answer_toks),
        "truncated": truncated,
        "errors": errors,
        "cached_hits": cached_hits,
    }


def find_paired_disagreements(artifact: BenchmarkArtifact) -> list[dict[str, Any]]:
    """Find (task_id, mode) pairs where quants disagreed on pass/fail."""
    if len(artifact.series) < 2:
        return []
    by_key: dict[tuple[str, str], dict[str, TaskRun]] = defaultdict(dict)
    for series in artifact.series:
        for run in series.runs:
            if not run.is_repeat:
                by_key[(run.task_id, run.mode)][series.quant] = run

    disagreements: list[dict[str, Any]] = []
    quants = [s.quant for s in artifact.series]
    for (task_id, mode), mapping in sorted(by_key.items()):
        if len(mapping) < len(quants):
            continue
        statuses = {mapping[q].evaluation.passed for q in quants}
        if len(statuses) > 1:
            disagreements.append(
                {
                    "task_id": task_id,
                    "category": mapping[quants[0]].category,
                    "mode": mode,
                    "runs": {q: mapping[q] for q in quants},
                }
            )
    return disagreements


def compute_determinism(series: QuantSeries) -> tuple[int, int, int]:
    """Return (exact_matches, valid_pairs, errored_pairs) for smoke repeat comparisons."""
    first: dict[tuple[str, str], TaskRun] = {}
    repeats: list[TaskRun] = []
    for run in series.runs:
        if run.is_repeat:
            repeats.append(run)
        else:
            first[(run.task_id, run.mode)] = run
    matches = 0
    valid_pairs = 0
    errored_pairs = 0
    for rep in repeats:
        orig = first.get((rep.task_id, rep.mode))
        if orig is None:
            continue
        if orig.error is not None or rep.error is not None:
            errored_pairs += 1
            continue
        valid_pairs += 1
        if orig.content == rep.content and orig.reasoning_content == rep.reasoning_content:
            matches += 1
    return matches, valid_pairs, errored_pairs


def check_engine_parity(artifact: BenchmarkArtifact) -> tuple[bool, str]:
    """Derive engine parity statement strictly from >=2 series with matching builds and ordered flags."""
    if len(artifact.series) < 2:
        return (
            False,
            "Engine parity NOT verified (fewer than 2 quant series recorded).",
        )
    if len({s.request_protocol for s in artifact.series}) > 1:
        return False, "Engine parity NOT verified (different request protocols)."
    builds = {
        "" if s.engine_build_id is None else str(s.engine_build_id).strip() for s in artifact.series
    }
    flag_lists = {tuple(s.engine_flags) for s in artifact.series}
    all_have_flags = all(len(s.engine_flags) > 0 for s in artifact.series)
    same_build = len(builds) == 1 and "" not in builds
    same_flags = all_have_flags and len(flag_lists) == 1
    if same_build and same_flags:
        build_id = next(iter(builds))
        return (
            True,
            f"Verified engine parity: all {len(artifact.series)} series share build `{str(build_id)[:16]}` and identical ordered flags.",
        )
    return (
        False,
        f"Engine parity NOT verified (builds={sorted(str(b) for b in builds)}, "
        f"all_flags_recorded={all_have_flags}, distinct_flag_configs={len(flag_lists)}): "
        "treat comparison as full-profile rather than pure quant isolation.",
    )


def generate_report(artifact: BenchmarkArtifact) -> str:
    """Render a reproducible Markdown benchmark report from a BenchmarkArtifact."""
    lines: list[str] = []
    quants = [s.quant for s in artifact.series]
    mode_names = [m.name for m in artifact.modes]
    _, parity_note = check_engine_parity(artifact)

    lines.append("# Qwen4-35B-A3B Abliterated — UD-IQ1_S vs UD-IQ1_M Controlled Benchmark")
    lines.append("")
    lines.append(
        f"- **Schema version**: `{artifact.schema_version}` · **Suite**: `{artifact.suite_name}` v`{artifact.suite_version}`"
    )
    if artifact.suite_sha256:
        lines.append(f"- **Suite SHA-256**: `{artifact.suite_sha256[:16]}...`")
    lines.append(f"- **Checkpoint repo**: `{artifact.checkpoint_repo}`")
    lines.append(f"- **Drafter**: `{artifact.drafter_repo}`")
    hw = artifact.hardware
    lines.append(
        f"- **Hardware**: {hw.get('device', 'Apple M4')} ({hw.get('ram_gib', 16)} GiB unified, {hw.get('os', 'macOS')})"
    )
    lines.append(f"- **Generated (UTC)**: `{artifact.created_utc}`")
    lines.append("")
    lines.append(
        f"> Scope note: Results compare `{'` vs `'.join(quants)}` on this specific abliterated GGUF checkpoint. "
        f"{parity_note} No unmeasured BF16 baseline delta is claimed."
    )
    lines.append("")

    # Overall summary
    lines.append("## 1. Overall Summary (Non-Repeat Cold Runs)")
    lines.append("")
    lines.append(
        "| Quant | Mode | Pass | Pass Rate | Mean Sub-check | Median TTFT | Mean Decode | Draft Accept | Avg Reason / Answer Tok | Trunc / Err | Cold Cache Hits |"
    )
    lines.append("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for series in artifact.series:
        for mode_label in [*mode_names, "ALL"]:
            m_filter = None if mode_label == "ALL" else mode_label
            st = compute_summary_stats(series, mode=m_filter)
            toks = f"{_fmt(st['mean_reasoning_tokens'], digits=0)} / {_fmt(st['mean_answer_tokens'], digits=0)}"
            lines.append(
                f"| `{series.quant}` | `{mode_label}` | {st['passed']}/{st['total']} | "
                f"{st['pass_rate_pct']:.1f}% | {st['mean_score_pct']:.1f}% | "
                f"{_fmt(st['median_ttft_ms'], ' ms', 0)} | {_fmt(st['mean_decode_tok_s'], ' tok/s', 1)} | "
                f"{_fmt(st['mean_draft_accept_pct'], '%', 1)} | {toks} | "
                f"{st['truncated']}/{st['errors']} | {st['cached_hits']} |"
            )
    lines.append("")

    # Category breakdown
    categories = sorted({r.category for s in artifact.series for r in s.runs if not r.is_repeat})
    lines.append("## 2. Pass Rate by Category & Mode")
    lines.append("")
    header = "| Category | Mode | " + " | ".join(f"`{q}`" for q in quants) + " |"
    sep = "|---|---|" + "|".join("---:" for _ in quants) + "|"
    lines.append(header)
    lines.append(sep)
    for cat in categories:
        for mode in mode_names:
            cells: list[str] = []
            for series in artifact.series:
                subset = [
                    r
                    for r in series.runs
                    if not r.is_repeat and r.category == cat and r.mode == mode
                ]
                ok = sum(1 for r in subset if r.evaluation.passed)
                pass_pct = (ok / len(subset) * 100.0) if subset else 0.0
                cells.append(f"{ok}/{len(subset)} ({pass_pct:.0f}%)")
            lines.append(f"| `{cat}` | `{mode}` | " + " | ".join(cells) + " |")
    lines.append("")

    # Paired disagreements
    disagreements = find_paired_disagreements(artifact)
    lines.append("## 3. Paired Disagreements (S vs M)")
    lines.append("")
    if not disagreements:
        lines.append("No paired pass/fail disagreements observed across all `(task, mode)` pairs.")
    else:
        lines.append("| Task | Category | Mode | " + " | ".join(f"`{q}`" for q in quants) + " |")
        lines.append("|---|---|---|" + "|".join("---" for _ in quants) + "|")
        for item in disagreements:
            row_cells: list[str] = []
            for q in quants:
                run: TaskRun = item["runs"][q]
                tag = "PASS" if run.evaluation.passed else "FAIL"
                note = f" ({run.evaluation.notes[0][:60]})" if run.evaluation.notes else ""
                row_cells.append(f"**{tag}**{note}")
            lines.append(
                f"| `{item['task_id']}` | `{item['category']}` | `{item['mode']}` | "
                + " | ".join(row_cells)
                + " |"
            )
    lines.append("")

    # Shared failures
    lines.append("## 4. Shared Failures (Both Quants Failed)")
    lines.append("")
    by_pair: dict[tuple[str, str], list[TaskRun]] = defaultdict(list)
    for s in artifact.series:
        for r in s.runs:
            if not r.is_repeat:
                by_pair[(r.task_id, r.mode)].append(r)
    shared_fails = [
        (pair, rlist)
        for pair, rlist in sorted(by_pair.items())
        if len(rlist) == len(quants) and all(not r.evaluation.passed for r in rlist)
    ]
    if not shared_fails:
        lines.append("None — no task failed on every tested quant.")
    else:
        for (task_id, mode), rlist in shared_fails:
            notes = "; ".join(
                f"`{r.quant}`: {r.evaluation.notes[0] if r.evaluation.notes else 'failed'}"
                for r in rlist
            )
            lines.append(f"- `{task_id}` (`{mode}`): {notes}")
    lines.append("")

    # Engine & Host Health
    lines.append("## 5. Engine Parity, Memory Governor & Determinism")
    lines.append("")
    lines.append(
        "| Quant | Engine Build | Pressure (pre → post) | Growth Allowed | Denied Resv (Δ) | Phys Footprint (post) | Host Avail (post) | Swap Used Δ | Temp=0 Repeat Exact Match |"
    )
    lines.append("|---|---|---|---|---:|---:|---:|---:|---:|")
    for s in artifact.series:
        b = s.status_before
        a = s.status_after
        build_short = (s.engine_build_id or "unknown")[:16]
        pressure = f"{b.memory_pressure if b else '—'} → {a.memory_pressure if a else '—'}"
        growth = f"{b.growth_allowed if b else '—'} → {a.growth_allowed if a else '—'}"
        denied_delta = (
            str(a.denied_reservations - b.denied_reservations)
            if (a and b and a.denied_reservations is not None and b.denied_reservations is not None)
            else "—"
        )
        swap_delta = (
            f"{a.host_swap_used_mib - b.host_swap_used_mib:+.1f} MiB"
            if (a and b and a.host_swap_used_mib is not None and b.host_swap_used_mib is not None)
            else "—"
        )
        matches, valid_rep, err_rep = compute_determinism(s)
        det_str = (
            f"{matches}/{valid_rep}" if err_rep == 0 else f"{matches}/{valid_rep} ({err_rep} err)"
        )
        lines.append(
            f"| `{s.quant}` | `{build_short}` | {pressure} | {growth} | {denied_delta} | "
            f"{_fmt(a.phys_footprint_mib if a else None, ' MiB', 0)} | "
            f"{_fmt(a.host_available_mib if a else None, ' MiB', 0)} | "
            f"{swap_delta} | {det_str} |"
        )
    lines.append("")

    # Full per-task matrix
    lines.append("## 6. Per-Task Matrix")
    lines.append("")
    lines.append(
        "| Task | Category | Mode | "
        + " | ".join(f"`{q}` Score / Tok/s / Finish" for q in quants)
        + " |"
    )
    lines.append("|---|---|---|" + "|".join("---" for _ in quants) + "|")
    task_order = list(
        dict.fromkeys(r.task_id for s in artifact.series for r in s.runs if not r.is_repeat)
    )
    lookup: dict[tuple[str, str, str], TaskRun] = {
        (s.quant, r.task_id, r.mode): r for s in artifact.series for r in s.runs if not r.is_repeat
    }
    for tid in task_order:
        for mode in mode_names:
            first_run = next(
                (lookup[(q, tid, mode)] for q in quants if (q, tid, mode) in lookup), None
            )
            if first_run is None:
                continue
            row = []
            for q in quants:
                r = lookup.get((q, tid, mode))
                if r is None:
                    row.append("—")
                else:
                    icon = "PASS" if r.evaluation.passed else "FAIL"
                    row.append(
                        f"{icon} ({r.evaluation.score * 100:.0f}%) · "
                        f"{_fmt(r.telemetry.decode_tok_s, ' tok/s', 1)} · "
                        f"`{r.telemetry.finish_reason}`"
                    )
            lines.append(
                f"| `{tid}` | `{first_run.category}` | `{mode}` | " + " | ".join(row) + " |"
            )
    lines.append("")

    return "\n".join(lines)

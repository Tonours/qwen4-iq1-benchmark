"""Hugging Face Space (Gradio 5) for Qwen4-35B-A3B UD-IQ1_S vs UD-IQ1_M benchmark."""

from __future__ import annotations

import hashlib
import json
import os
import random
from pathlib import Path
from statistics import median
from typing import Any

import gradio as gr

DEFAULT_ARTIFACT_CANDIDATES = (
    Path(__file__).resolve().parent / "benchmark_v1.json",
    Path(__file__).resolve().parent.parent / "results" / "benchmark_v1.json",
)
DEFAULT_SUITE_CANDIDATES = (
    Path(__file__).resolve().parent / "qwen4_core_v1.json",
    Path(__file__).resolve().parent.parent / "suites" / "qwen4_core_v1.json",
)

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


def resolve_artifact_path(explicit: str | Path | None = None) -> Path:
    if explicit is not None:
        return Path(explicit)
    env_path = os.environ.get("BENCHMARK_ARTIFACT_PATH")
    if env_path:
        return Path(env_path)
    for candidate in DEFAULT_ARTIFACT_CANDIDATES:
        if candidate.exists():
            return candidate
    raise FileNotFoundError(
        "Benchmark artifact not found. Run the benchmark or set BENCHMARK_ARTIFACT_PATH."
    )


def load_artifact_raw(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _expand_context_prompt(task: dict[str, Any]) -> str:
    prompt = str(task.get("prompt", ""))
    tpl = task.get("context_template")
    if not tpl or "{{CONTEXT}}" not in prompt:
        return prompt
    rng = random.Random(int(tpl["seed"]))
    doc_id = str(tpl.get("doc_id", f"doc-{tpl['seed']}"))
    insertions = {int(k): str(v) for k, v in (tpl.get("insertions") or {}).items()}
    lines_per_section = int(tpl.get("lines_per_section", 14))
    blocks = [f"# Synthetic Technical Log — {doc_id} (seed={tpl['seed']})"]
    for sec in range(1, int(tpl["sections"]) + 1):
        mod = _FILLER_MODULES[(sec - 1) % len(_FILLER_MODULES)]
        sec_lines = [f"## Section {sec:02d} — {mod} operational log"]
        for idx in range(1, lines_per_section + 1):
            ev = rng.choice(_FILLER_EVENTS)
            latency = rng.randint(12, 480)
            sec_lines.append(
                f"- [entry-{sec * 1000 + idx}] subsystem={mod} latency_ms={latency} "
                f"batch={rng.randint(1, 8)} status=ok: {ev}."
            )
        if sec in insertions:
            sec_lines.append(f"- [AUTHORITATIVE NOTE] {insertions[sec]}")
        blocks.append("\n".join(sec_lines))
    return prompt.replace("{{CONTEXT}}", "\n\n".join(blocks))


def load_task_titles(suite_path: Path | None = None) -> tuple[dict[str, dict[str, str]], str]:
    candidates = [suite_path] if suite_path else list(DEFAULT_SUITE_CANDIDATES)
    for path in candidates:
        if path and path.exists():
            data = json.loads(path.read_text(encoding="utf-8"))
            canonical = json.dumps(data, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
            suite_sha = hashlib.sha256(canonical.encode("utf-8")).hexdigest()
            return (
                {
                    t["id"]: {
                        "title": t.get("title", t["id"]),
                        "prompt": _expand_context_prompt(t),
                    }
                    for t in data.get("tasks", [])
                },
                suite_sha,
            )
    return {}, ""


def _avg(vals: list[float]) -> float | None:
    return sum(vals) / len(vals) if vals else None


def _fmt(val: float | None, suffix: str = "", digits: int = 1) -> str:
    return "—" if val is None else f"{val:.{digits}f}{suffix}"


def build_summary_rows(artifact: dict[str, Any]) -> list[list[Any]]:
    rows: list[list[Any]] = []
    mode_names = [m["name"] for m in artifact.get("modes", [])]
    for series in artifact.get("series", []):
        quant = series["quant"]
        all_runs = [r for r in series["runs"] if not r.get("is_repeat", False)]
        for label in [*mode_names, "ALL"]:
            subset = all_runs if label == "ALL" else [r for r in all_runs if r["mode"] == label]
            total = len(subset)
            passed = sum(1 for r in subset if r["evaluation"]["passed"])
            mean_score = (_avg([r["evaluation"]["score"] for r in subset]) or 0.0) * 100.0
            ttfts = [
                r["telemetry"]["ttft_ms"]
                for r in subset
                if r["telemetry"].get("ttft_ms") is not None
            ]
            decodes = [
                r["telemetry"]["decode_tok_s"]
                for r in subset
                if r["telemetry"].get("decode_tok_s") is not None
            ]
            drafts = [
                r["telemetry"]["draft_acceptance_rate"]
                for r in subset
                if r["telemetry"].get("draft_acceptance_rate") is not None
            ]
            r_toks = [float(r["telemetry"].get("reasoning_tokens", 0)) for r in subset]
            a_toks = [float(r["telemetry"].get("answer_tokens", 0)) for r in subset]
            trunc = sum(1 for r in subset if r["telemetry"].get("finish_reason") == "length")
            errs = sum(1 for r in subset if r.get("error") is not None)
            rows.append(
                [
                    quant,
                    label,
                    f"{passed}/{total}",
                    f"{(passed / total * 100.0) if total else 0.0:.1f}%",
                    f"{mean_score:.1f}%",
                    _fmt(median(ttfts) if ttfts else None, " ms", 0),
                    _fmt(_avg(decodes), " tok/s", 1),
                    _fmt((_avg(drafts) * 100.0) if drafts else None, "%", 1),
                    f"{_fmt(_avg(r_toks), '', 0)} / {_fmt(_avg(a_toks), '', 0)}",
                    f"{trunc} / {errs}",
                ]
            )
    return rows


def build_category_rows(artifact: dict[str, Any]) -> list[list[Any]]:
    series_list = artifact.get("series", [])
    mode_names = [m["name"] for m in artifact.get("modes", [])]
    categories = sorted(
        {r["category"] for s in series_list for r in s["runs"] if not r.get("is_repeat", False)}
    )
    rows: list[list[Any]] = []
    for cat in categories:
        for mode in mode_names:
            row: list[Any] = [cat, mode]
            for s in series_list:
                sub = [
                    r
                    for r in s["runs"]
                    if not r.get("is_repeat", False) and r["category"] == cat and r["mode"] == mode
                ]
                ok = sum(1 for r in sub if r["evaluation"]["passed"])
                pass_pct = (ok / len(sub) * 100.0) if sub else 0.0
                row.append(f"{ok}/{len(sub)} ({pass_pct:.0f}%)")
            rows.append(row)
    return rows


def build_health_rows(artifact: dict[str, Any]) -> list[list[Any]]:
    rows: list[list[Any]] = []
    for s in artifact.get("series", []):
        b = s.get("status_before") or {}
        a = s.get("status_after") or {}
        denied_delta = (
            a["denied_reservations"] - b["denied_reservations"]
            if a.get("denied_reservations") is not None and b.get("denied_reservations") is not None
            else "—"
        )
        swap_delta = (
            f"{a['host_swap_used_mib'] - b['host_swap_used_mib']:+.1f} MiB"
            if a.get("host_swap_used_mib") is not None and b.get("host_swap_used_mib") is not None
            else "—"
        )
        rows.append(
            [
                s["quant"],
                (s.get("engine_build_id") or "—")[:16],
                f"{b.get('memory_pressure', '—')} → {a.get('memory_pressure', '—')}",
                f"{b.get('growth_allowed', '—')} → {a.get('growth_allowed', '—')}",
                str(denied_delta),
                _fmt(a.get("phys_footprint_mib"), " MiB", 0),
                _fmt(a.get("host_available_mib"), " MiB", 0),
                swap_delta,
            ]
        )
    return rows


def index_runs(artifact: dict[str, Any]) -> dict[tuple[str, str, str], dict[str, Any]]:
    idx: dict[tuple[str, str, str], dict[str, Any]] = {}
    for s in artifact.get("series", []):
        for r in s["runs"]:
            if not r.get("is_repeat", False):
                idx[(s["quant"], r["task_id"], r["mode"])] = r
    return idx


def filter_task_ids(
    artifact: dict[str, Any],
    *,
    category: str,
    mode: str,
    disagreements_only: bool,
    compared_quants: list[str] | None = None,
) -> list[str]:
    quants = (
        list(compared_quants)
        if compared_quants is not None
        else [s["quant"] for s in artifact.get("series", [])]
    )
    idx = index_runs(artifact)
    ordered_tasks: list[str] = []
    seen: set[str] = set()
    for s in artifact.get("series", []):
        for r in s["runs"]:
            if not r.get("is_repeat", False) and r["task_id"] not in seen:
                seen.add(r["task_id"])
                ordered_tasks.append(r["task_id"])

    out: list[str] = []
    for tid in ordered_tasks:
        runs_for_task = [idx[(q, tid, mode)] for q in quants if (q, tid, mode) in idx]
        if not runs_for_task:
            continue
        if category != "ALL" and runs_for_task[0]["category"] != category:
            continue
        if disagreements_only:
            verdicts = {r["evaluation"]["passed"] for r in runs_for_task}
            if len(verdicts) <= 1:
                continue
        out.append(tid)
    return out


def format_run_card(run: dict[str, Any] | None) -> tuple[str, str, str]:
    """Return (status_markdown, plain_content, plain_reasoning) for safe display."""
    if run is None:
        return "_No run recorded for this selection._", "", ""
    ev = run["evaluation"]
    tel = run["telemetry"]
    verdict = "PASS" if ev["passed"] else "FAIL"
    checks_str = ", ".join(f"`{k}`={'ok' if v else 'FAIL'}" for k, v in ev["checks"].items())
    notes_str = "\n".join(f"- {n}" for n in ev.get("notes", [])) or "_None_"
    draft_pct = (
        f"{tel['draft_acceptance_rate'] * 100:.1f}%"
        if tel.get("draft_acceptance_rate") is not None
        else "—"
    )
    meta = (
        f"### `{run['quant']}` — **{verdict}** (`{ev['score'] * 100:.0f}%`)\n"
        f"- **TTFT**: {_fmt(tel.get('ttft_ms'), ' ms', 0)} · "
        f"**Decode**: {_fmt(tel.get('decode_tok_s'), ' tok/s', 1)} · "
        f"**Draft accept**: {draft_pct}\n"
        f"- **Tokens**: prompt `{tel.get('prompt_tokens', 0)}`, "
        f"cached `{tel.get('cached_tokens', '—')}`, "
        f"reasoning `{tel.get('reasoning_tokens', 0)}`, "
        f"answer `{tel.get('answer_tokens', 0)}` · "
        f"**Finish**: `{tel.get('finish_reason')}`\n"
        f"- **Checks**: {checks_str}\n"
        f"- **Notes**:\n{notes_str}"
    )
    return meta, str(run.get("content", "")), str(run.get("reasoning_content", ""))


def build_demo(
    artifact_path: Path | None = None,
    suite_path: Path | None = None,
) -> gr.Blocks:
    path = resolve_artifact_path(artifact_path)
    artifact = load_artifact_raw(path)
    titles, loaded_suite_sha = load_task_titles(suite_path)
    art_suite_sha = str(artifact.get("suite_sha256") or "")
    art_grading_sha = str(artifact.get("grading_suite_sha256") or "")
    exec_prompt_verified = bool(loaded_suite_sha and loaded_suite_sha == art_suite_sha)
    grading_prompt_only = bool(
        not exec_prompt_verified and loaded_suite_sha and loaded_suite_sha == art_grading_sha
    )
    idx = index_runs(artifact)
    quants = [s["quant"] for s in artifact.get("series", [])]
    modes = [m["name"] for m in artifact.get("modes", [])]

    q_left = quants[0] if len(quants) >= 1 else "UD-IQ1_M"
    q_right = quants[1] if len(quants) >= 2 else q_left
    compared_pair = [q_left, q_right]
    categories = ["ALL"] + sorted(
        {
            r["category"]
            for s in artifact.get("series", [])
            if s["quant"] in compared_pair
            for r in s["runs"]
            if not r.get("is_repeat", False)
        }
    )
    default_mode = modes[0] if modes else "think_low"
    initial_tasks = filter_task_ids(
        artifact,
        category="ALL",
        mode=default_mode,
        disagreements_only=False,
        compared_quants=compared_pair,
    )
    initial_task = initial_tasks[0] if initial_tasks else None

    def _inspect(task_id: str | None, mode: str):
        if not task_id:
            return (
                "_No task matches the current filter._",
                "",
                "_No data_",
                "",
                "",
                "_No data_",
                "",
                "",
            )
        info = titles.get(task_id, {})
        full_prompt = info.get("prompt", "")
        prompt_preview = (
            full_prompt[:1800] + "\n... [see expandable full prompt below]"
            if len(full_prompt) > 1800
            else full_prompt
        )
        if exec_prompt_verified:
            prov_note = ""
        elif grading_prompt_only:
            prov_note = (
                "\n_Reference prompt from refined grading suite (execution suite SHA differs)._\n"
            )
        else:
            prov_note = (
                "\n_Reference prompt from loaded suite (execution fingerprint unmatched)._\n"
            )
        header = (
            f"### `{task_id}` — {info.get('title', task_id)}{prov_note}\n\n"
            f"```text\n{prompt_preview}\n```"
        )
        l_meta, l_out, l_reason = format_run_card(idx.get((q_left, task_id, mode)))
        r_meta, r_out, r_reason = format_run_card(idx.get((q_right, task_id, mode)))
        return header, full_prompt, l_meta, l_out, l_reason, r_meta, r_out, r_reason

    def _update_tasks(category: str, mode: str, disagreements_only: bool):
        tids = filter_task_ids(
            artifact,
            category=category,
            mode=mode,
            disagreements_only=disagreements_only,
            compared_quants=compared_pair,
        )
        selected = tids[0] if tids else None
        return (gr.update(choices=tids, value=selected), *_inspect(selected, mode))

    series_list = artifact.get("series", [])
    builds = {
        "" if s.get("engine_build_id") is None else str(s.get("engine_build_id")).strip()
        for s in series_list
    }
    flag_lists = {tuple(s.get("engine_flags") or []) for s in series_list}
    all_have_flags = all(bool(s.get("engine_flags")) for s in series_list)
    parity_verified = (
        len(series_list) >= 2
        and len(builds) == 1
        and "" not in builds
        and all_have_flags
        and len(flag_lists) == 1
    )
    if parity_verified:
        parity_summary = (
            f"Verified engine parity: all {len(series_list)} series share build "
            f"`{str(next(iter(builds)))[:16]}` and identical ordered flags."
        )
    else:
        parity_summary = (
            "Engine parity NOT verified from recorded build IDs and flags; "
            "treat results as a profile comparison."
        )

    modes_summary = ", ".join(
        f"`{m['name']}` (`enable_thinking={m['enable_thinking']}`, "
        f"`effort={m.get('reasoning_effort')}`, `max_tokens={m['max_tokens']}`, "
        f"`temp={m.get('temperature', 0.0)}`, `presence_penalty={m.get('presence_penalty', 0.0)}`)"
        for m in artifact.get("modes", [])
    )

    hw = artifact.get("hardware", {})
    with gr.Blocks(title="Qwen4-35B-A3B UD-IQ1_S vs UD-IQ1_M Benchmark") as demo:
        gr.Markdown(
            f"# Qwen4-35B-A3B Abliterated — `{q_left}` vs `{q_right}` Controlled Benchmark\n"
            f"**Checkpoint**: `{artifact['checkpoint_repo']}` · "
            f"**Drafter**: `{artifact['drafter_repo']}` · "
            f"**Hardware**: {hw.get('device', 'Apple M4')} ({hw.get('ram_gib', 16)} GiB, {hw.get('os', 'macOS')})\n\n"
            f"> Static artifact explorer (`schema v{artifact['schema_version']}`, suite `{artifact['suite_name']}` v`{artifact['suite_version']}`). "
            f"{parity_summary} This Space never connects to private hardware."
        )

        with gr.Tab("Overview & Telemetry"):
            gr.Markdown("## Overall Summary (Cold Non-Repeat Runs)")
            gr.Dataframe(
                value=build_summary_rows(artifact),
                headers=[
                    "Quant",
                    "Mode",
                    "Pass",
                    "Pass Rate",
                    "Mean Sub-check",
                    "Median TTFT",
                    "Mean Decode",
                    "Draft Accept",
                    "Avg Reason / Ans Tok",
                    "Trunc / Err",
                ],
                interactive=False,
            )
            gr.Markdown("## Category Pass Rate")
            gr.Dataframe(
                value=build_category_rows(artifact),
                headers=["Category", "Mode", *quants],
                interactive=False,
            )
            gr.Markdown("## Engine Parity & Memory Governor Health")
            gr.Dataframe(
                value=build_health_rows(artifact),
                headers=[
                    "Quant",
                    "Build ID",
                    "Pressure (pre → post)",
                    "Growth Allowed",
                    "Denied Resv Δ",
                    "Phys Footprint",
                    "Host Avail",
                    "Swap Δ",
                ],
                interactive=False,
            )

        with gr.Tab("Side-by-Side Output Inspector"):
            with gr.Row():
                cat_dd = gr.Dropdown(choices=categories, value="ALL", label="Category")
                mode_dd = gr.Dropdown(choices=modes, value=default_mode, label="Thinking Mode")
                disagree_cb = gr.Checkbox(value=False, label="Show pass/fail disagreements only")
                task_dd = gr.Dropdown(choices=initial_tasks, value=initial_task, label="Task")

            init_vals = _inspect(initial_task, default_mode)
            prompt_md = gr.Markdown(value=init_vals[0])
            with gr.Accordion(
                "Full expanded prompt (including synthetic long-context logs)", open=False
            ):
                full_prompt_code = gr.Code(value=init_vals[1], label="Full prompt", language=None)

            with gr.Row():
                with gr.Column():
                    left_meta = gr.Markdown(value=init_vals[2])
                    left_out = gr.Code(
                        value=init_vals[3], label=f"{q_left} — Output", language=None
                    )
                    with gr.Accordion(f"{q_left} — Reasoning trace", open=False):
                        left_reason = gr.Code(value=init_vals[4], label="Reasoning", language=None)
                with gr.Column():
                    right_meta = gr.Markdown(value=init_vals[5])
                    right_out = gr.Code(
                        value=init_vals[6], label=f"{q_right} — Output", language=None
                    )
                    with gr.Accordion(f"{q_right} — Reasoning trace", open=False):
                        right_reason = gr.Code(value=init_vals[7], label="Reasoning", language=None)

            gr.on(
                triggers=[cat_dd.change, mode_dd.change, disagree_cb.change],
                fn=_update_tasks,
                inputs=[cat_dd, mode_dd, disagree_cb],
                outputs=[
                    task_dd,
                    prompt_md,
                    full_prompt_code,
                    left_meta,
                    left_out,
                    left_reason,
                    right_meta,
                    right_out,
                    right_reason,
                ],
            )
            task_dd.input(
                fn=_inspect,
                inputs=[task_dd, mode_dd],
                outputs=[
                    prompt_md,
                    full_prompt_code,
                    left_meta,
                    left_out,
                    left_reason,
                    right_meta,
                    right_out,
                    right_reason,
                ],
            )

        with gr.Tab("Methodology & Artifact"):
            gr.Markdown(
                "### Recorded Artifact Protocol\n"
                f"- **Engine parity**: {parity_summary}\n"
                f"- **Recorded modes**: {modes_summary or '_None_'}\n"
                "- **Deterministic auto-grading**: Python code tasks executed in an OS-isolated sandbox (AST import/builtin policy + Linux `bwrap` / macOS `sandbox-exec` + POSIX rlimits + harness sentinel); logic, strict constraints, JSON tool calls, and synthetic long-context tasks graded programmatically.\n"
                "- **Sanitization**: All inputs are synthetic; published JSON artifacts are validated against an allowlist and leak scanner (zero keys, zero RFC 1918 / CGNAT private IPs, zero host paths).\n"
            )
            gr.DownloadButton(label="Download benchmark_v1.json", value=str(path))

    return demo


if __name__ == "__main__":
    build_demo().launch()

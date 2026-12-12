# Implemented: measure a smaller Qwen4 prefill workspace on M4

## Metadata
- Archived: 2026-12-12
- Source plan: `PLAN.md` - measure resident IQ1_M prefill and generation at unchanged reasoning settings
- Source plan SHA-256: `6cf03d0faccf01e800c22d40dc3a3fb55bff29143c1fb6782f15600338b4a73e`
- Status: IMPLEMENTED
- Tier: standard; review: single
- Commit / branch: 82f7464760a526736d5298dae063eb9d80415661 on perf/iq1m-runtime
- Workflow initiative: iq1m-runtime

## Outcome

The [portable study](../../experiments/iq1m/README.md) includes the optional Splash 1.8.0 patch, a native bounds check and 35 paired measurements. The patch reduced the shared prefill reservation from 847.03 to 623.02 MiB. Both builds passed 20 of 20 scored tasks. The 35 pairs matched on response and reasoning digests, token counts, grades and finish reasons. Two context responses on each side gave the correct number with unwanted formatting. We kept the existing installation.

## Context

Qwen4-35B uses a native window of 1,048,576 tokens. At a 114,688-token serving limit, the stock score allocation still reserves 256 rows at the native width. Both study arms used the same local resident memory policy and unchanged Metal libraries.

## Decisions

- Reserve space for 32 native-width rows in this model family. Pack full tiles at the width required by the last row of each sparse sequence. Preserve the mask stride, decode layout and attention selection.
- Compare total new input tokens per second of prefill separately from generated tokens per second of decode. A control rerun varied more than the prefill difference. The eight fixed outputs measured 82.86 and 82.59 tokens/s. The memory saving did not establish a speedup.
- Keep the experiment opt-in. The patch lives outside the benchmark runtime. No installer, server binary, worker configuration or historical result changed in this repository.

## Accepted Drift

This record covers the standard portable study. A separate high-risk private cache experiment failed quality and memory checks. It has no final code review or approval for deployment. An optional exact-state proposal remains unimplemented. These experiments contribute no code or measurements to this change.

## Validation Evidence

- `uv sync --frozen --offline`, `.venv/bin/pytest -q` and `.venv/bin/ruff check src tests space` passed. Pytest reported 28 passes and seven dependency warnings.
- `.venv/bin/qwen4-bench validate results/benchmark_v1.json` verified two series and 86 runs. The report check matched. `node --test examples/pi/qwen-prefix.test.mjs` passed four tests.
- The [C++20 check](../../experiments/iq1m/check_scores.cpp) passed on Linux and M4. The Linux address and undefined behavior sanitizers passed. All ten targeted arithmetic mutations failed the probes. The clean 1.8.0 source matched after patch reversal. The CSV totals were recalculated from the measurements.
- Both cumulative reviews used base `c277f6c25781437ea0f474557d4c778ee635eea5`, an independent `claude-opus-5-5` reviewer and a parent spec check. T1 blocked patch `da08c339b0e2b49d2898f2629698ac300673e6d18c05be2bd014d7bfa1dfe06e` on incomplete convention coverage and flagged a rounding error. D1 cleared `878d67ce79bcfca8098605b75e5989cf15e1afecab2e3958e5514646c9463945` after correcting 82.71 to 82.70. All deciding-code rows and review lenses were complete. The final patch hash matched. The simplification and quality checks passed. No code adversary or threat review applied to the portable study.

## Follow-up State

The bounds test covers every block count through 262,176 and 18,432 partial sequences. The on-device comparison is limited to one M4 and one active lane. Native-window and multi-lane GPU behavior remain unverified. A future deployment needs new evidence at the intended context, with usage under load and per-task quality checks.

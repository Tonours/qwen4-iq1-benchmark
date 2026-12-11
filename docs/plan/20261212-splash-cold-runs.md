# Implemented: isolate cold Splash measurements and enforce reasoning budgets

## Metadata
- Archived: 2026-12-12
- Source plan: `PLAN.md` — measure Qwen4 speed at fixed reasoning quality
- Source plan SHA-256: `ddf720dd5e31dd94c4d25686d53446faf4545a37a5ba043aa4e09baf450105bc`
- Status: IMPLEMENTED
- Tier: standard; review: single
- Commit / branch: 593a1decad44d0339ad7e967ee2e15df12b3b7c5 on fix/splash-cold-runs
- Workflow initiative: splash-cold-runs

## Outcome
The client applies the configured reasoning budget, verifies cold calls and separates new series from historical measurements. The published v1 data and report remain unchanged.

## Context
- Splash 1.8 reads `thinking_token_budget`. The client used its internal field name on the wire, leaving the server default in effect.
- A zero resumed-token count can coexist with deduplicated KV pages. Repeat requests need the same isolation as first calls.
- Higher generation speed alone does not establish faster correct answers.

## Decisions
### Isolate and verify each call
- Context: repeats and prior requests can share cache state.
- Choice: generate a fresh salt in the payload builder. Require a miss and integer zeros for both cached and deduplicated tokens before grading a successful response.
- Rejected options: rely on server-wide cache settings or infer a miss from absent metrics.
- Rationale: isolation stays local to the benchmark and a missing counter cannot silently qualify a run.
- Consequences: unsupported cache telemetry stops the series before output is written. Use a fresh output path.

### Identify the request protocol
- Context: two runs may declare the same modes and suite while sending different fields.
- Choice: record `splash-cold-v2` per series and interpret absent markers as legacy. Reject mixed protocols during merge and validation. Deny parity in the CLI report.
- Rejected options: relabel the old measurements or rely on documentation alone.
- Rationale: wire settings and cache evidence cannot be reconstructed retroactively.
- Consequences: rerun both sides for new comparisons. Validate raw files before using standalone viewers.

## Accepted Drift
- Original plan/spec: repair the client and measure the serving policy and prompt layout at fixed target quality.
- Implemented reality: review added a series discriminator. The private timing trials supported keeping the current service. A synthetic prefix optimization remains experimental.
- Why accepted: protocol separation protects repeatability. The verification policy trial missed the speed and memory gates. No raw generations, host configuration or private conversations are included here.

## Validation Evidence
- Eight regression cases failed on the old runner. The corrected runner passed the explicit zero, off, repeat, malformed counter, cache hit and model checks.
- `uv sync --frozen --offline`, `.venv/bin/pytest -q` (28 passed), `.venv/bin/ruff check src tests space` and `git diff --check` passed.
- `qwen4-bench validate results/benchmark_v1.json` passed for 86 runs. `qwen4-bench report results/benchmark_v1.json --output REPORT.md --check` matched.
- A live 32-token control stopped reasoning at 32 and produced a correct answer. The current target completed 43 isolated calls. A final short run verified protocol serialization on a task and repeat. These are checks of the client, not a new published quant comparison.
- Single independent Logic review with parent Spec, base `c09b3c796b54ad6d824d9a9c49386596c63cd2e2`. T1 full patch `1fe6c4dde6b64ca650bc29ab38cf0277095f062e85791360f2f107efaea13d0e` and D1 cumulative patch `ab9b5805e2f3ad8b23910b7fd54f8e76abb1675cb1e3be7159165dc4ae4d3296` both returned GO WITH NOTES. Both independent passes used claude-opus-5-5 with complete deciding-code evidence. T1 raised protocol mixing, resolved in D1. D1 identified the viewer limitation below. No separate adversary required at this tier.
- Simplification and quality checks retained one payload builder and the existing schema defaults and validation conventions. No new dependency. Script mutation probe inapplicable to the Python-only runtime changes.

## Follow-up State
- The Gradio and static viewers read raw JSON and can overstate parity on a manually mixed, unvalidated file. Only display files that pass CLI validation.
- Recheck representative long prompts, quality and memory headroom before activating any prompt reordering. No serving changes shipped.

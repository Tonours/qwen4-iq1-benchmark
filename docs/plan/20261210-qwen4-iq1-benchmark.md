# Implemented: Qwen4-35B-A3B UD-IQ1_S vs UD-IQ1_M Controlled Benchmark, CLI & Gradio Space

## Metadata
- Archived: 2026-12-10
- Source plan: `PLAN.md` — Controlled A/B quality & performance benchmark (`UD-IQ1_S` vs `UD-IQ1_M` on Mac mini M4 16 GiB via Splash 1.8.0 patched)
- Source plan SHA-256: `af19e72fea04b502b833a2bdf8b6381ecd006231d7b344fcf6baa2d82826c6d3`
- Status: IMPLEMENTED
- Tier: standard; review: single
- Commit / branch: `main` (initial release commit)
- Workflow initiative: none

## Outcome
- Built the typed Python package and CLI `qwen4-bench` (`pyproject.toml`, `src/qwen4_bench/`, 19 `pytest` tests, `ruff` clean) with deterministic auto-evaluators across 5 categories (`suites/qwen4_core_v1.json`: 20 synthetic tasks covering sandboxed Python code, logic/math traps, strict instructions, JSON tool calls, and seeded 6K–7K synthetic long-context recall).
- Executed the controlled 86-call A/B benchmark on the Mac mini M4 (`UD-IQ1_M` vs `UD-IQ1_S` on identical `splash-patched` build `src-e0f8c208ecd8...`, `--max-cache-disk 0`, `temp=0`, `presence_penalty=0.0`, `0` cold prefix cache hits, `+0.0 MiB` swap delta, `3/3` exact repeat determinism):
  - `think_low`: `UD-IQ1_M` **20/20 (100.0%)**, 188 avg reasoning tokens, 0 truncations, 98.1 tok/s vs `UD-IQ1_S` **19/20 (95.0%)**, 503 avg reasoning tokens (2.68×), 1 runaway truncation (4,096 tok), 100.9 tok/s.
  - `think_off`: `UD-IQ1_M` **16/20 (80.0%)**, 0 truncations, 107.0 tok/s vs `UD-IQ1_S` **14/20 (70.0%)**, 5 greedy repetition truncations (2,048 tok), 105.4 tok/s.
  - Overall (`ALL`): `UD-IQ1_M` **36/40 (90.0%, 96.4% sub-checks)** vs `UD-IQ1_S` **33/40 (82.5%, 91.0% sub-checks)**.
- Restored the Mac mini production profile (`UD-IQ1_M` on `splash-patched`) to the exact pre-benchmark wrapper (`SHA-256: 86c9148ffb5fe2563806063e8443b830a59ca1c2e0e1e0473f38a0723e00b73b`) and verified `/health` 200, `/v1/models`, `/status`, and live inference.
- Published `results/benchmark_v1.json`, `REPORT.md`, `README.md`, and deploy-ready static Gradio 5 Space (`space/`), and updated satellite obvault notes (`docs/inbox/ai/spec-qwen4-iq1-benchmark-space-20261210.md`, `kb/qwen4-macmini-m4-splash-serving.md`).

## Context
- Live Mac mini inspection (2026-12-10) revealed production had already moved to `UD-IQ1_M-abliterated` on a patched Splash 1.8.0 build (`splash-patched`, `--cached-states int8`), whereas obvault still documented stock Splash `UD-IQ1_S`.
- HF Hub API confirmed `lavendercomputing/Qwen4-35B-A3B-abliterated-GGUF` has `inferenceProviderMapping: {}`, ruling out live Inference Providers demos and validating a static artifact-driven Gradio Space.
- Splash `/v1/chat/completions` exposes exact `usage.prompt_tokens_details.cached_tokens`, `usage.completion_tokens_details.reasoning_tokens`, `metrics`, and `timings`, allowing verified cold-run and reasoning-cost accounting.

## Decisions
### Shared `splash-patched` binary with `--max-cache-disk 0`
- Context: Stock Splash 1.8.0 cannot boot `UD-IQ1_M` with `--expert-memory off` and `--max-cache-disk > 0` due to `planSpill()`.
- Choice: Run both S and M on the identical `splash-patched` binary with `--max-cache-disk 0` (leaving `$BASE/splash-cache` untouched).
- Rejected options: Comparing stock S against patched M (confounded engine/flags).
- Rationale: Isolates quantization impact cleanly while protecting the production SSD prefix cache.
- Consequences: Verified engine parity (`src-e0f8c208ecd8...`) and `0` cold prefix cache hits across all 80 non-repeat runs.

### Fail-closed OS sandbox for Python code grading
- Context: Cross-family reviews flagged running model-generated Python with host OS privileges.
- Choice: Combine static AST import/builtin allowlist, POSIX `resource.setrlimit`, start/finish sentinels, Linux `bwrap --unshare-net --unshare-pid`, and macOS `sandbox-exec` deny-by-default `(deny network*)(deny file-write*)(deny file-read-data)` with explicit runtime allowlist (verified live on Mac mini: `MACOS_STRICT_OK`, `ETC_BLOCKED_OK`, `USERS_BLOCKED_OK`, `NET_BLOCKED_OK`), plus CLI preflight raising `SandboxUnavailableError`.
- Rejected options: Unsandboxed `python -I` fallback or silently scoring missing sandboxes as model failures.
- Rationale: Prevents both host credential/network exposure and false model failures on unsupported hosts.
- Consequences: Running or rescoring Python code tasks requires `bwrap` (Linux) or `sandbox-exec` (macOS), documented in `README.md`.

### Explicit user approval to fold D2 polish and ship
- Context: Cross-family Logic reviews (T1–T3, D2 via `gpt-6.2-sol`) exhausted the bounded review budget with 1 remaining HIGH finding on macOS Seatbelt read-default outside `/Users` plus 5 medium / 4 low edge cases.
- Choice: User selected Option A — fold the strict macOS Seatbelt deny-read profile (verified live on Mac mini) and all 9 D2 medium/low fixes, re-run full validation, archive, and push.
- Rejected options: Shipping without tightening macOS Seatbelt.
- Rationale: Eliminates the final security finding with live verification on the target hardware.
- Consequences: All 10 D2 findings resolved and covered by unit tests before initial push.

## Accepted Drift
- Original spec: 3 short prompts × 2 runs assuming prod was S stock and exploring HF Inference Providers.
- Implemented reality: 20 deterministic auto-scored tasks × 2 thinking modes + 3 repeats = 86 runs on `splash-patched`, prod restored to active `UD-IQ1_M` patched, static Gradio 5 Space, blog article scoped to follow-up plan.
- Why accepted: Pre-plan cross-family adversary pass (`gpt-6.2-sol`, verdict `CHALLENGED`) and user approval (`Oui stp et pars sur un $plan-implement`).

## Validation Evidence
- `uv run pytest -v`: 19/19 passed (0 failed, 0 skipped).
- `uv run ruff check src tests space`: All checks passed (0 errors).
- `uv run qwen4-bench validate results/benchmark_v1.json`: OK — 2 series, 86 runs, 0 leaks, 0 schema errors.
- `uv run qwen4-bench report results/benchmark_v1.json --output REPORT.md --check`: OK.
- `gitleaks detect --source . --no-git`: 1.14 MB scanned, 0 leaks found.
- Live Mac mini macOS Seatbelt verification (`ssh macmini`): `MACOS_STRICT_OK`, `ETC_BLOCKED_OK`, `USERS_BLOCKED_OK`, `NET_BLOCKED_OK`.
- Live Mac mini prod restore verification: `SHA-256: 86c9148f...` matched, `/health` 200, `/v1/models` `UD-IQ1_M`, live completion `'OK'`.
- Local passes: `simplify: removed 2`, `quality: python | mechanical fixed: 0 | findings: 0 | status: clean`, `mutation: n/a (Python-only repo)`.
- Cross-family reviews (`gpt-6.2-sol`, Codex): pre-plan adversary (`CHALLENGED`, 10/10 folded), Logic T1/T2/T3/D2 (all findings including final D2 strict Seatbelt + 9 polish items folded with user Option A sign-off).

## Follow-up State
- Remaining risks: None on Mac mini prod or published repo; HF Space push still requires `HF_TOKEN`.
- Parking lot: Push `space/` + `results/benchmark_v1.json` + `suites/qwen4_core_v1.json` to Hugging Face Spaces; draft bilingual blog article in `~/work/anthonyguimard`.
- Superseded docs/specs: `obvault/docs/inbox/ai/spec-qwen4-iq1-benchmark-space-20261210.md` marked `status: implemented`.
- Next links: `https://github.com/Tonours/qwen4-iq1-benchmark`

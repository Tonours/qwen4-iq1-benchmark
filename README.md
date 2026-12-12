# qwen4-iq1-benchmark

Controlled A/B quality, reasoning-efficiency, and telemetry benchmark comparing **`UD-IQ1_S`** vs **`UD-IQ1_M`** of [`lavendercomputing/Qwen4-35B-A3B-abliterated-GGUF`](https://huggingface.co/lavendercomputing/Qwen4-35B-A3B-abliterated-GGUF) on a **16 GiB Apple Mac mini M4** running **Splash 1.8.0** + [`incoai/Qwen4-35B-A3B-DFlash2`](https://huggingface.co/incoai/Qwen4-35B-A3B-DFlash2).

- **Live Hugging Face Space**: <https://huggingface.co/spaces/tonours/qwen4-iq1-benchmark>
- **Hugging Face Dataset (86 runs)**: <https://huggingface.co/datasets/tonours/qwen4-iq1-benchmark>

Built as a reproducible Python CLI package (`qwen4-bench`), deterministic auto-grading suite (`qwen4_core_v1`), versioned JSON artifact (`results/benchmark_v1.json`), Markdown report generator (`REPORT.md`), static HF Space (`space-static/`), and local/PRO Gradio 5 app (`space/`).

## Key Findings (Controlled Parity Run, `presence_penalty=0.0`, `temperature=0.0`)

**Historical protocol.** The published v1 runs sent `thinking_budget_tokens` instead of Splash's `thinking_token_budget`. The requested 2,048-token reasoning cap therefore did not apply. Both quants used the same server default and the same total output limits per mode. Zero resumed tokens in v1 do not rule out KV deduplication. Keep these observations separate from new runs.

Both quants were evaluated sequentially on the **identical** `splash-patched` binary (`build_id: src-e0f8c208ecd8...`), identical flags (`--max-memory 13312M --expert-memory off --kv-format nvfp4 --state-format bf16 --cached-states int8 --verify-rows all --max-cache-disk 0`), and verified `0` prefix-cache hits on every cold call (`+0.0 MiB` host swap delta on both series):

| Quant | Mode | Pass | Pass Rate | Mean Sub-check | Median TTFT | Mean Decode | Avg Reason / Ans Tok | Truncations (`length`) | Phys Footprint |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`UD-IQ1_M`** | `think_low` | **20/20** | **100.0%** | **100.0%** | 480 ms | 98.1 tok/s | **188 / 182** | **0** | 11,631 MiB |
| `UD-IQ1_S` | `think_low` | 19/20 | 95.0% | 95.0% | 480 ms | 100.9 tok/s | 503 / 209 | 1 (4096 tok) | 10,608 MiB |
| **`UD-IQ1_M`** | `think_off` | **16/20** | **80.0%** | **92.8%** | 464 ms | **107.0 tok/s** | **0 / 166** | **0** | 11,631 MiB |
| `UD-IQ1_S` | `think_off` | 14/20 | 70.0% | 87.1% | 480 ms | 105.4 tok/s | 0 / 625 | 5 (2048 tok) | 10,608 MiB |
| **`UD-IQ1_M`** | **ALL** | **36/40** | **90.0%** | **96.4%** | **469 ms** | 102.6 tok/s | **94 / 174** | **0** | 11,631 MiB |
| `UD-IQ1_S` | **ALL** | 33/40 | 82.5% | 91.0% | 480 ms | 103.1 tok/s | 252 / 417 | 6 | 10,608 MiB |

### Takeaway
1. **Thinking narrows the gap—at 2.7× the reasoning token cost for `UD-IQ1_S`.** Under `think_low`, `UD-IQ1_M` achieves **20/20 (100%)** while `UD-IQ1_S` gets **19/20 (95%)**, spends **503 vs 188** average reasoning tokens, and hits a 4,096-token runaway reasoning loop (`0` answer tokens) on `inst_02_acrostic_numbered`.
2. **Without thinking (`think_off`, greedy `presence_penalty=0.0`), `UD-IQ1_S` degrades sharply (+10 pts for `UD-IQ1_M`).** `UD-IQ1_S` enters greedy repetition/reconsideration loops (`finish_reason=length` at 2,048 tokens) on **5/20 tasks** (2 code, 2 logic, 1 instruction), whereas `UD-IQ1_M` has **0 truncations across all 43 runs**.
3. **Decode speed is virtually identical** (`102.6` vs `103.1 tok/s`) when both keep 100% resident routed experts (`--expert-memory off`), so `UD-IQ1_M` costs ~1.0 GiB extra RAM for significantly higher stability and lower end-to-end wall latency.
4. **Long-context recall (~6K–7K synthetic logs) is 4/4 (100%) on both quants in both modes**, and `temp=0` repeat determinism is `3/3` exact matches on both.

See the full breakdown in [REPORT.md](REPORT.md) or browse every paired output interactively via the Gradio Space in [space/app.py](space/app.py).

> **Scope note:** Conclusions apply to `UD-IQ1_S` vs `UD-IQ1_M` on this specific abliterated GGUF checkpoint under the documented Splash configuration. No unmeasured BF16 baseline delta is claimed.

## Architecture

```text
suites/qwen4_core_v1.json     # 20 synthetic deterministic tasks (5 categories × 4)
src/qwen4_bench/
  schema.py                   # Versioned dataclasses (schema v1.0.0)
  suite.py                    # Loader + seeded deterministic long-context generator
  evaluators.py               # Subprocess+AST code grader, logic, strict constraints, JSON/tools
  runner.py                   # OpenAI/Splash client, /v1/models quant guard, telemetry parser
  sanitize.py                 # Allowlist /status extractor + secret/IP/path leak validator
  report.py                   # Reproducible Markdown report generator (--check mode)
  cli.py                      # `qwen4-bench` CLI (run-series, merge, rescore, validate, report)
results/benchmark_v1.json     # Sanitized, validated raw outputs & telemetry (86 runs)
space/                        # Deploy-ready Hugging Face Gradio 5 Space (static artifact explorer)
tests/                        # pytest unit & Space smoke tests
```

## Quick Start

```bash
# Install dependencies (requires uv, Python >=3.11, and bwrap on Linux or sandbox-exec on macOS for code grading)
uv sync

# Run unit tests + linter
uv run pytest -v
uv run ruff check src tests space

# Validate the published benchmark artifact (schema, cache hygiene, zero leaks)
uv run qwen4-bench validate results/benchmark_v1.json

# Verify REPORT.md matches results/benchmark_v1.json deterministically
uv run qwen4-bench report results/benchmark_v1.json --output REPORT.md --check

# Launch the Gradio Space locally
uv run python space/app.py
```

### Running a new cold series on Splash

The runner sends `thinking_token_budget` only when thinking is enabled and a budget is specified. The artifact still calls the configuration field `thinking_budget_tokens`. Each call, including each determinism repeat, gets a fresh `cache_salt`. Splash must report a cache miss, zero `usage.prompt_tokens_details.cached_tokens` and zero `metrics.cache.deduplicated_tokens` for a successful cold measurement. A failed cache check stops the series before writing its output file. Use a new output path for each run. New series record `request_protocol` as `splash-cold-v2`. Merge and validation reject mixed protocols, including comparisons with unmarked legacy series. Historical artifacts retain their original validation rules.

```bash
export SPLASH_API_KEY="..."
uv run qwen4-bench run-series \
  --suite suites/qwen4_core_v1.json \
  --quant UD-IQ1_M \
  --base-url http://127.0.0.1:18084 \
  --output /tmp/series_m.json
```

### Optional Pi prefix reuse experiment

[The Pi extension](examples/pi/qwen-prefix.ts) targets fresh Fleet chief-of-staff handoffs on provider `qwen4-macmini` and model `qwen4-35b-a3b`. It moves the context size and session ID next to the state in the first user message sent to the provider. The ID must match `self.session` in the state. This lets requests with identical tools, system prompt, rules and project list share a longer prefix when the server has a reusable checkpoint in the same cache namespace. It leaves the transcript, sampling, tool definitions and cache salt alone.

Run `node --test examples/pi/qwen-prefix.test.mjs` with Node 24 or later. To try the extension for a single launch, run `pi -e ./examples/pi/qwen-prefix.ts --provider qwen4-macmini --model qwen4-35b-a3b --thinking low` from this checkout with an existing provider setup. Omit `-e` on the next launch to revert. The cold benchmark never loads this extension.

Changing prompt order can change answers. Compare matched starts and follow-up turns, including cold misses, exact session IDs, reasoning and tool arguments. Check actual cached tokens and time to first token before enabling it for repeated use. A cache hit avoids prefill work and does not imply faster decoding.

### IQ1_M on a 16 GiB Apple M4

[The native prefill study](experiments/iq1m/README.md) measures Qwen4 scratch memory, cold and cached latency, and DFlash2 generation separately. It includes a host-only source patch and a standalone C++ bounds check. The historical benchmark and the CLI use their original engine setup.

### Hugging Face Space & Dataset

Live public artifacts on Hugging Face Hub:
- **Interactive Static Space** (free HF `sdk: static`, built from `space-static/`): <https://huggingface.co/spaces/tonours/qwen4-iq1-benchmark>
- **Versioned Dataset** (`data/runs.jsonl` + `data/benchmark_v1.json`): <https://huggingface.co/datasets/tonours/qwen4-iq1-benchmark>
- **Gradio 5 Space** (`space/app.py`, for local runs `uv run python space/app.py` or HF PRO accounts).

## License

MIT

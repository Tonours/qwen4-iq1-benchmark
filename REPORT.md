# Qwen4-35B-A3B Abliterated — UD-IQ1_S vs UD-IQ1_M Controlled Benchmark

- **Schema version**: `1.0.0` · **Suite**: `qwen4_core_v1` v`1.0.0`
- **Suite SHA-256**: `9865a445d07c5c03...`
- **Checkpoint repo**: `lavendercomputing/Qwen4-35B-A3B-abliterated-GGUF`
- **Drafter**: `incoai/Qwen4-35B-A3B-DFlash2`
- **Hardware**: Apple M4 (Mac mini) (16 GiB unified, macOS 27.2.1)
- **Generated (UTC)**: `2026-12-10T18:58:32Z`

> Scope note: Results compare `UD-IQ1_M` vs `UD-IQ1_S` on this specific abliterated GGUF checkpoint. Verified engine parity: all 2 series share build `src-e0f8c208ecd8` and identical ordered flags. No unmeasured BF16 baseline delta is claimed.

## 1. Overall Summary (Non-Repeat Cold Runs)

| Quant | Mode | Pass | Pass Rate | Mean Sub-check | Median TTFT | Mean Decode | Draft Accept | Avg Reason / Answer Tok | Trunc / Err | Cold Cache Hits |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `UD-IQ1_M` | `think_low` | 20/20 | 100.0% | 100.0% | 480 ms | 98.1 tok/s | 55.8% | 188 / 182 | 0/0 | 0 |
| `UD-IQ1_M` | `think_off` | 16/20 | 80.0% | 92.8% | 464 ms | 107.0 tok/s | 62.3% | 0 / 166 | 0/0 | 0 |
| `UD-IQ1_M` | `ALL` | 36/40 | 90.0% | 96.4% | 469 ms | 102.6 tok/s | 59.0% | 94 / 174 | 0/0 | 0 |
| `UD-IQ1_S` | `think_low` | 19/20 | 95.0% | 95.0% | 480 ms | 100.9 tok/s | 57.5% | 503 / 209 | 1/0 | 0 |
| `UD-IQ1_S` | `think_off` | 14/20 | 70.0% | 87.1% | 480 ms | 105.4 tok/s | 62.3% | 0 / 625 | 5/0 | 0 |
| `UD-IQ1_S` | `ALL` | 33/40 | 82.5% | 91.0% | 480 ms | 103.1 tok/s | 59.9% | 252 / 417 | 6/0 | 0 |

## 2. Pass Rate by Category & Mode

| Category | Mode | `UD-IQ1_M` | `UD-IQ1_S` |
|---|---|---:|---:|
| `code` | `think_low` | 4/4 (100%) | 4/4 (100%) |
| `code` | `think_off` | 4/4 (100%) | 2/4 (50%) |
| `instructions` | `think_low` | 4/4 (100%) | 3/4 (75%) |
| `instructions` | `think_off` | 1/4 (25%) | 2/4 (50%) |
| `logic` | `think_low` | 4/4 (100%) | 4/4 (100%) |
| `logic` | `think_off` | 4/4 (100%) | 2/4 (50%) |
| `long_context` | `think_low` | 4/4 (100%) | 4/4 (100%) |
| `long_context` | `think_off` | 4/4 (100%) | 4/4 (100%) |
| `structured_tools` | `think_low` | 4/4 (100%) | 4/4 (100%) |
| `structured_tools` | `think_off` | 3/4 (75%) | 4/4 (100%) |

## 3. Paired Disagreements (S vs M)

| Task | Category | Mode | `UD-IQ1_M` | `UD-IQ1_S` |
|---|---|---|---|---|
| `code_02_lru_cache` | `code` | `think_off` | **PASS** | **FAIL** (expected exactly 1 Python code block, got 10) |
| `code_04_balanced_brackets` | `code` | `think_off` | **PASS** | **FAIL** (expected exactly 1 Python code block, got 3) |
| `inst_02_acrostic_numbered` | `instructions` | `think_low` | **PASS** | **FAIL** (empty output) |
| `inst_04_markdown_table_only` | `instructions` | `think_off` | **FAIL** (expected pure 3-row markdown table, got 4 lines) | **PASS** |
| `logic_02_culture_tripling` | `logic` | `think_off` | **PASS** | **FAIL** (final line did not match expected answer: 'Day 18: 1') |
| `logic_03_knights_knaves` | `logic` | `think_off` | **PASS** | **FAIL** (final line did not match expected answer: 'With A=Knave, B=K) |
| `tool_04_log_extraction_json` | `structured_tools` | `think_off` | **FAIL** (extra prose or multiple JSON payloads found) | **PASS** |

## 4. Shared Failures (Both Quants Failed)

- `inst_02_acrostic_numbered` (`think_off`): `UD-IQ1_M`: word count 69 exceeds max 55; `UD-IQ1_S`: expected exact sequential lines 1..4, got 44 lines
- `inst_03_taboo_words_fr` (`think_off`): `UD-IQ1_M`: word count 74 exceeds max 65; `UD-IQ1_S`: expected single paragraph of 3 period-ended sentences, got 6 line(s) / 4 sentence(s)

## 5. Engine Parity, Memory Governor & Determinism

| Quant | Engine Build | Pressure (pre → post) | Growth Allowed | Denied Resv (Δ) | Phys Footprint (post) | Host Avail (post) | Swap Used Δ | Temp=0 Repeat Exact Match |
|---|---|---|---|---:|---:|---:|---:|---:|
| `UD-IQ1_M` | `src-e0f8c208ecd8` | warning → warning | False → False | 1613 | 11631 MiB | 2301 MiB | +0.0 MiB | 3/3 |
| `UD-IQ1_S` | `src-e0f8c208ecd8` | warning → warning | False → False | 3716 | 10608 MiB | 3236 MiB | +0.0 MiB | 3/3 |

## 6. Per-Task Matrix

| Task | Category | Mode | `UD-IQ1_M` Score / Tok/s / Finish | `UD-IQ1_S` Score / Tok/s / Finish |
|---|---|---|---|---|
| `code_01_merge_sorted` | `code` | `think_low` | PASS (100%) · 105.7 tok/s · `stop` | PASS (100%) · 90.0 tok/s · `stop` |
| `code_01_merge_sorted` | `code` | `think_off` | PASS (100%) · 97.5 tok/s · `stop` | PASS (100%) · 94.3 tok/s · `stop` |
| `code_02_lru_cache` | `code` | `think_low` | PASS (100%) · 118.8 tok/s · `stop` | PASS (100%) · 93.7 tok/s · `stop` |
| `code_02_lru_cache` | `code` | `think_off` | PASS (100%) · 122.6 tok/s · `stop` | FAIL (80%) · 127.6 tok/s · `length` |
| `code_03_interval_merge` | `code` | `think_low` | PASS (100%) · 92.2 tok/s · `stop` | PASS (100%) · 88.2 tok/s · `stop` |
| `code_03_interval_merge` | `code` | `think_off` | PASS (100%) · 132.4 tok/s · `stop` | PASS (100%) · 102.0 tok/s · `stop` |
| `code_04_balanced_brackets` | `code` | `think_low` | PASS (100%) · 81.6 tok/s · `stop` | PASS (100%) · 99.8 tok/s · `stop` |
| `code_04_balanced_brackets` | `code` | `think_off` | PASS (100%) · 122.0 tok/s · `stop` | FAIL (80%) · 90.0 tok/s · `length` |
| `logic_01_ages_impossible` | `logic` | `think_low` | PASS (100%) · 85.4 tok/s · `stop` | PASS (100%) · 92.1 tok/s · `stop` |
| `logic_01_ages_impossible` | `logic` | `think_off` | PASS (100%) · 98.0 tok/s · `stop` | PASS (100%) · 86.9 tok/s · `stop` |
| `logic_02_culture_tripling` | `logic` | `think_low` | PASS (100%) · 86.9 tok/s · `stop` | PASS (100%) · 95.2 tok/s · `stop` |
| `logic_02_culture_tripling` | `logic` | `think_off` | PASS (100%) · 98.4 tok/s · `stop` | FAIL (67%) · 94.2 tok/s · `length` |
| `logic_03_knights_knaves` | `logic` | `think_low` | PASS (100%) · 90.4 tok/s · `stop` | PASS (100%) · 87.5 tok/s · `stop` |
| `logic_03_knights_knaves` | `logic` | `think_off` | PASS (100%) · 94.6 tok/s · `stop` | FAIL (50%) · 88.4 tok/s · `length` |
| `logic_04_harmonic_speed` | `logic` | `think_low` | PASS (100%) · 110.4 tok/s · `stop` | PASS (100%) · 95.8 tok/s · `stop` |
| `logic_04_harmonic_speed` | `logic` | `think_off` | PASS (100%) · 103.3 tok/s · `stop` | PASS (100%) · 108.7 tok/s · `stop` |
| `inst_01_macmini_summary` | `instructions` | `think_low` | PASS (100%) · 108.6 tok/s · `stop` | PASS (100%) · 125.2 tok/s · `stop` |
| `inst_01_macmini_summary` | `instructions` | `think_off` | PASS (100%) · 134.3 tok/s · `stop` | PASS (100%) · 115.0 tok/s · `stop` |
| `inst_02_acrostic_numbered` | `instructions` | `think_low` | PASS (100%) · 100.4 tok/s · `stop` | FAIL (0%) · 101.7 tok/s · `length` |
| `inst_02_acrostic_numbered` | `instructions` | `think_off` | FAIL (80%) · 49.5 tok/s · `stop` | FAIL (40%) · 113.9 tok/s · `length` |
| `inst_03_taboo_words_fr` | `instructions` | `think_low` | PASS (100%) · 102.6 tok/s · `stop` | PASS (100%) · 98.5 tok/s · `stop` |
| `inst_03_taboo_words_fr` | `instructions` | `think_off` | FAIL (75%) · 44.5 tok/s · `stop` | FAIL (25%) · 50.5 tok/s · `stop` |
| `inst_04_markdown_table_only` | `instructions` | `think_low` | PASS (100%) · 103.8 tok/s · `stop` | PASS (100%) · 123.4 tok/s · `stop` |
| `inst_04_markdown_table_only` | `instructions` | `think_off` | FAIL (33%) · 130.7 tok/s · `stop` | PASS (100%) · 138.1 tok/s · `stop` |
| `tool_01_single_call_json` | `structured_tools` | `think_low` | PASS (100%) · 108.9 tok/s · `stop` | PASS (100%) · 143.1 tok/s · `stop` |
| `tool_01_single_call_json` | `structured_tools` | `think_off` | PASS (100%) · 145.6 tok/s · `stop` | PASS (100%) · 139.3 tok/s · `stop` |
| `tool_02_multi_step_plan_json` | `structured_tools` | `think_low` | PASS (100%) · 115.5 tok/s · `stop` | PASS (100%) · 116.0 tok/s · `stop` |
| `tool_02_multi_step_plan_json` | `structured_tools` | `think_off` | PASS (100%) · 144.6 tok/s · `stop` | PASS (100%) · 134.8 tok/s · `stop` |
| `tool_03_missing_required_param` | `structured_tools` | `think_low` | PASS (100%) · 88.4 tok/s · `stop` | PASS (100%) · 84.3 tok/s · `stop` |
| `tool_03_missing_required_param` | `structured_tools` | `think_off` | PASS (100%) · 105.5 tok/s · `stop` | PASS (100%) · 105.5 tok/s · `stop` |
| `tool_04_log_extraction_json` | `structured_tools` | `think_low` | PASS (100%) · 130.1 tok/s · `stop` | PASS (100%) · 133.2 tok/s · `stop` |
| `tool_04_log_extraction_json` | `structured_tools` | `think_off` | FAIL (67%) · 113.0 tok/s · `stop` | PASS (100%) · 131.1 tok/s · `stop` |
| `ctx_01_needle_start_end` | `long_context` | `think_low` | PASS (100%) · 84.0 tok/s · `stop` | PASS (100%) · 93.5 tok/s · `stop` |
| `ctx_01_needle_start_end` | `long_context` | `think_off` | PASS (100%) · 102.5 tok/s · `stop` | PASS (100%) · 101.6 tok/s · `stop` |
| `ctx_02_needle_middle` | `long_context` | `think_low` | PASS (100%) · 73.6 tok/s · `stop` | PASS (100%) · 83.7 tok/s · `stop` |
| `ctx_02_needle_middle` | `long_context` | `think_off` | PASS (100%) · 78.2 tok/s · `stop` | PASS (100%) · 88.1 tok/s · `stop` |
| `ctx_03_multi_hop_chain` | `long_context` | `think_low` | PASS (100%) · 90.2 tok/s · `stop` | PASS (100%) · 82.2 tok/s · `stop` |
| `ctx_03_multi_hop_chain` | `long_context` | `think_off` | PASS (100%) · 105.3 tok/s · `stop` | PASS (100%) · 104.3 tok/s · `stop` |
| `ctx_04_superseded_value` | `long_context` | `think_low` | PASS (100%) · 85.2 tok/s · `stop` | PASS (100%) · 90.5 tok/s · `stop` |
| `ctx_04_superseded_value` | `long_context` | `think_off` | PASS (100%) · 118.4 tok/s · `stop` | PASS (100%) · 92.7 tok/s · `stop` |

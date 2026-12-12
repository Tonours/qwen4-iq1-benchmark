# Qwen4 IQ1_M prefill workspace on a 16 GiB M4

The [experimental patch](compact-scores.patch) shrank the engine's shared prefill reservation by **224 MiB** on one 10-core GPU Mac mini. The same 20 tasks passed on both builds. A smaller reservation alone does not establish a speedup.

## What changes

In [Splash 1.8.0](https://github.com/incoai/splash/tree/9075511356aaa9e16cd5efcc52b75aff50b16e06), Qwen4-35B has a native window of 1,048,576 tokens. Its [prefill allocation](https://github.com/incoai/splash/blob/1.8.0/runtime/model/Qwen4Steps.cpp#L45-L68) reserves 256 rows of 262,176 float scores, even on a server configured for 114,688 tokens. The patch reserves 32 such rows. The number of full rows determines the storage budget, independent of how many prompt rows the engine processes.

For each sparse sequence, the last prompt row reaches the most complete four-token blocks. The patch rounds that count up to a multiple of 32 blocks and packs as many eight-row tiles as fit in the reserved floats, up to 2,048 rows. At the configured limit, a row spans 28,672 scores and a batch holds 288 rows. At the native limit, 32 rows still fit. Each sequence gets its own stride. The original bitmap length, tail bits, offsets, top-512 selection, decode buffers, shaders and target weights stay unchanged. Very long prompts can require more dispatches.

[BlockIndexer::addSelect](https://github.com/incoai/splash/blob/1.8.0/runtime/ops/BlockIndexer.cpp#L119-L150) checks the sequence width and buffer sizes and issues the final partial batch. The [Metal score kernel](https://github.com/incoai/splash/blob/1.8.0/runtime/metal/kernels/shared/block_indexer.metal#L400-L425) checks both row and block limits. The [selection kernel](https://github.com/incoai/splash/blob/1.8.0/runtime/metal/kernels/shared/block_indexer.metal#L665-L681) reads the batch from row zero and writes masks at the sequence offset.

## Check the patch offline

From this repository root, point SPLASH_SRC at a disposable source tree of the pinned revision. The check requires a C++20 compiler and Git. It uses no model files or running server.

```sh
study="$PWD/experiments/iq1m"
git -C "$SPLASH_SRC" apply --check "$study/compact-scores.patch"
git -C "$SPLASH_SRC" apply "$study/compact-scores.patch"
out=$(mktemp -d)
c++ -std=c++20 -Wall -Wextra -Werror -I"$SPLASH_SRC/runtime" "$study/check_scores.cpp" -o "$out/check"
"$out/check"
git -C "$SPLASH_SRC" apply --reverse "$study/compact-scores.patch"
```

[The check](check_scores.cpp) covers all 262,176 possible nonzero block counts through the padded width, zero and excessive widths, the unchanged allocation for the 262,144-token family, and 18,432 partial sequences across nine endpoints. This checks integer bounds. It cannot certify GPU arithmetic or serving performance.

## Setup

The control was an existing local Splash 1.8.0 build with the full request window resident. Its memory planner skips active KV spill when the requested window passes the local resident capacity estimate. Both arms used that same local change, which is outside the patch. A reconstruction matched the original executable byte for byte. Applying this patch to the clean tag uses upstream's memory policy and produces a different build ID. A stock 16 GiB installation may have a different budget or fail to fit. Check residency and capacity before interpreting results.

- Apple M4, 16 GiB, macOS 27.2.1, SDK 26.4.1, Apple clang 21.0.0. Both Metal libraries matched the 1.8.0 release byte for byte.
- [Lavender UD-IQ1_M](https://huggingface.co/lavendercomputing/Qwen4-35B-A3B-abliterated-GGUF/tree/544d12c9d79f861629265f73fb89ee09a7b8b963/UD-IQ1_M), [Inco DFlash2](https://huggingface.co/incoai/Qwen4-35B-A3B-DFlash2/tree/c5a9152602aa9af9165e518f1df3aa09688217fe), one lane, verify all, 13,312 MiB limit, resident experts, 64 MiB PLE, NVFP4 KV, BF16 state and activations, INT8 cached states, 28 GiB persistent cache, 8K history spacing.
- Control build `src-e0f8c208ecd8`, compact build `src-37d2e4ed745c`. Both ran the same synthetic inputs against the chat-completions API. The control process was already warm. Trial processes used fresh cache directories.

## Results on December 12, 2026

[Paired measurements](paired.csv) cover 35 requests on each engine. Each row matches the same stimulus and repetition. Counts, grades, finish reasons and the first 80 bits of the SHA-256 digests of answer and reasoning text agreed across builds. The tool arguments were checked separately. Neither answers nor private prompts are in the file.

| Measurement | Control | Compact |
| --- | ---: | ---: |
| Shared prefill allocation, MiB | 847.03 | 623.02 |
| Shared decode allocation, MiB | 83.61 | 83.61 |
| Minimum observed host availability, MiB | 1,751 | 2,052 |
| Decode, 8 fixed outputs, tokens/s | 82.86 | 82.59 |
| Cold prefill, 8,285 and 30,093 input tokens, tokens/s | 475.40 | 459.48 |
| First token, 8,285 cold / repeated, ms | 17,106 / 134 | 17,286 / 129 |
| First token, 30,093 cold / repeated, ms | 63,670 / 80 | 66,276 / 85 |
| Natural stops, 20 tasks passed | 20 | 20 |
| Natural stops, prefill / decode, tokens/s | 447.51 / 96.05 | 435.81 / 95.09 |
| Natural stops, elapsed seconds | 168.13 | 171.31 |
| Stock tool call passed | 1/1 | 1/1 |

The long prompts asked for a bare number. Both builds returned the correct value on all four calls. Only two met the format requirement. The repeated 8,285-token call and the cold 30,093-token call added Markdown emphasis. A repeated prompt can produce different text [even at temperature zero](https://github.com/incoai/splash/blob/1.8.0/docs/api.md#L335-L365). Comparisons here pair cold with cold and repeated with repeated.

The samples showed normal macOS pressure (`memory_governor.system_pressure`) and nominal thermals, with no additional swapouts, capacity failures or Metal failures. Splash's own growth policy can limit allocations even then. The governor denied individual memory reservations in both runs. Availability was sampled before and after each request and at one-second intervals during requests. It varies with unrelated allocations and cache history. The 301 MiB difference in observed minima cannot be attributed entirely to the patch.

A later repeat of the original engine after a restart ran the eight fixed probes in the compact order at 82.70 tokens/s. It prefilled the same two cold prompts in 18,109.13 and 67,724.71 ms of engine time, or 447.12 tokens/s combined. This separate drift check falls outside the paired file. The 5.95% change between controls exceeds the 3.35% difference between the first control and the compact run.

**Decision.** Keep the control. Compact scores saved memory. The measurements do not establish a repeatable speed gain, a causal slowdown or general output equivalence. Rerun in alternating order on the target machine before making a deployment decision. The test only exercised single-lane serving through 30,093 input tokens. Native-window and multi-lane GPU behavior remain unverified.

## Workload and accounting

The [runner](../../src/qwen4_bench/runner.py) builds each request with the first mode, `think_low`, temperature and presence penalty zero, thinking enabled, a 2,048-token thinking budget and 4,096 maximum output tokens. Use one fresh random `cache_salt` for each cold request and require a cache miss, zero cached tokens and zero deduplicated tokens. Each warm request repeats its immediately preceding payload, including the salt. Run these steps on an otherwise idle server.

1. For the fixed probes, set seed 42, `ignore_eos=true`, a 96-token thinking budget and 192 output tokens. Use [the suite](../../suites/qwen4_core_v1.json) prompts `code_01_merge_sorted`, `logic_01_ages_impossible`, the French prompt below and `code_03_interval_merge` in that order. Warm up on the first two. Run all four forwards then backwards on the control, backwards then forwards on the compact build. These lengths measure throughput only.
2. With the normal limits and seed 42, run each long prompt twice. The second calls reused 8,256 and 30,080 tokens. The CSV's `deduplicated` is a separate cache counter. Use the actual engine `prefill` count directly.
3. At natural stop, use the unmodified first mode for all 20 tasks once in suite order. Score with [the evaluators](../../src/qwen4_bench/evaluators.py). Both arms each emitted 7,407 tokens including 3,763 thinking tokens.
4. Send the tool prompt below with seed 42. Check for exactly one `stock` call with parsed arguments `{"sku":"LV-731"}`. No tool runs.

```python
french = "Rédige en français une explication complète en 400 mots des causes des saisons terrestres, pour un étudiant en physique."
def register(n):  # use 8192 and 30000
    return (
        "Les lignes qui suivent forment un registre. Retiens le nombre de caisses du lot OPAL.\n"
        + " blue red green white" * (n // 8)
        + "\nLOT OPAL | 31 caisses | rang 9\n"
        + " yellow orange brown grey" * (n // 8)
        + "\nLe lot OPAL reçoit 17 caisses puis en expédie 6. Combien en reste-t-il ? Réponds uniquement par le nombre."
    )

tool_prompt = "Quelle est la quantité actuelle de l'article LV-731 ? Appelle stock exactement une fois avec sa référence."
tools = [{"type": "function", "function": {
    "name": "stock", "description": "Lire la quantité de stock pour une référence.",
    "parameters": {"type": "object", "properties": {"sku": {"type": "string"}},
                   "required": ["sku"], "additionalProperties": False},
}}]
```

For each phase, divide the sum of engine token deltas by the sum of engine wall-time deltas in seconds. Use `short-` for fixed decode, `context-*-cold` for cold prefill and `quality-` for natural stops. The CSV records engine times from adjacent `/status` samples, first-token latency from the response, and elapsed time from the calling process. Exclude warm-ups from rates. A dash in the grade column marks an unscored request.

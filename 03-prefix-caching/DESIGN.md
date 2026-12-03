# 03 · Prefix caching experiment

**Status:** built (runner + report, smoke-tested on mocks) · awaiting the GPU session · **Level:** foundational · **GPU:** L40S 48 GB · **Est.:** 2–3 GPU hours

## Goal

Measure what vLLM's automatic prefix caching buys on workloads with repeated system prompts and long shared prefixes: **cache hit rate, latency improvement and memory behavior**, with caching on and off.

The CPU experiment in `llm-inference-gateway` already showed −89% TTFT on a 0.5B model. This project repeats it on a GPU with a 14B model, adds hit-rate measurement, and varies how much of the prompt is shared.

## Setup

- Model: `Qwen/Qwen2.5-14B-Instruct` BF16, with `--max-model-len 16384`.
- Two server configurations, otherwise identical:
  - **A:** `--no-enable-prefix-caching`
  - **B:** `--enable-prefix-caching` (the default in recent vLLM; set it explicitly anyway)
- Record `--block-size` (default 16). The cache works on full KV blocks, so a shared prefix is reused only up to the last full block.

## Workloads (`common/workloads/`)

| Workload | Shape | Expected |
|---|---|---|
| W1 shared system prompt | 2k-token system prompt shared by all + 50–200-token unique question | high hit rate |
| W2 multi-turn chat | 20 conversations × 8 turns, each turn resends history | hit rate grows with turn number |
| W3 RAG template | 8 document sets of 4k tokens, each queried by 25 questions in random order | hits only when its documents are cached; tests eviction |
| W4 unique prefix (control) | same lengths as W1, all different | ~0% hits |
| W5 shared fraction sweep | 4k prompts where 0%, 25%, 50%, 75% or 95% is shared | TTFT should fall roughly linearly with the shared fraction |
| W6 eviction pressure | W3 with 40 document sets (more than the KV cache holds) | hit rate falls; shows LRU eviction |

Run each at concurrency 1 and 8 (W1 also at 32). Use max output 64 tokens so prefill dominates.

## Metrics

- **Hit rate**, from vLLM Prometheus counters: `rate(vllm:prefix_cache_hits[...]) / rate(vllm:prefix_cache_queries[...])`. Metric names differ between vLLM versions, so check the pinned version's `/metrics` and record the exact names used.
- **TTFT** p50/p95 and end-to-end latency, with prefill tokens/s derived from them.
- **Throughput** at concurrency 8 and 32 (cache hits free compute for decoding).
- **Memory behavior.** vLLM pre-allocates the KV pool, so `nvidia-smi` memory stays flat with or without caching. The meaningful signals are:
  - KV cache usage % (`vllm:kv_cache_usage_perc`, or `gpu_cache_usage_perc` on older versions);
  - the number of preemptions;
  - how many distinct prefixes stay resident (W6).
  Explain this in the report rather than plotting a flat line.

## Procedure

1. For configuration A, then B: run W1–W6 with 3 repeats each.
2. Scrape `/metrics` before and after each run and compute deltas, so hit rates come from counters and not from logs.
3. For W2, record the hit rate per turn index.

## Deliverables

- A table per workload of TTFT p50/p95, hit rate and throughput, for A vs B.
- A chart of shared fraction vs TTFT (W5).
- A chart of hit rate vs turn (W2).
- An eviction curve (W6).
- **Guidance section:** how to structure prompts for cache hits (stable prefix first, volatile content last, no timestamps in system prompts). This links to how the same principle applies to commercial API prompt caching (project 08).

## Acceptance criteria

- [ ] Hit rates come from engine counters, and the report checks them against the expected hit rate for each workload's design.
- [ ] The W4 control shows about 0% hits and no TTFT change, which proves the effect is caching.
- [ ] The memory behavior is explained, not just plotted.

## Risks

- **Prompt formatting differences break prefix identity.** Chat templates, whitespace or tokenizer BOS tokens can do this. Verify with a 2-request test where the hit rate must be over 0 before full runs.
- **Online-only caches are cold after a restart.** Always run a warm-up pass before measuring "B warm".

## Resume bullet (fill after measurement)

> Measured vLLM automatic prefix caching on Qwen2.5-14B (L40S): __% hit rate on shared 2k-token system prompts cut TTFT p50 from __ to __ ms and raised throughput __% at concurrency 32; showed eviction collapse beyond __ cached 4k-token documents.

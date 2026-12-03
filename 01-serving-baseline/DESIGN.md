# 01 · Single-model serving baseline

**Status:** built (runner + report, smoke-tested on mocks) · awaiting the GPU session · **Level:** foundational · **GPU:** L40S 48 GB · **Est.:** 3–4 GPU hours

## Goal

Deploy a 7B and a 14B open-weight model with vLLM behind its OpenAI-compatible endpoint. Measure how **TTFT** and **tokens/s** change with **batch size (concurrency)** and **context length**. Document the configuration and the numbers so later projects have a baseline to compare against.

## Setup

| Item | Choice |
|---|---|
| Engine | vLLM, pinned version (record `vllm --version`); SGLang as an optional cross-check on one configuration |
| Models | `Qwen/Qwen2.5-14B-Instruct` (main), `Qwen/Qwen2.5-7B-Instruct` (size comparison), BF16 |
| Launch | `vllm serve <model> --dtype bfloat16 --max-model-len 16384 --gpu-memory-utilization 0.90 --max-num-seqs 128` (`--enable-prefix-caching` **off** here so later projects can isolate its effect) |
| Client | `common/loadgen` (closed loop), streaming, `temperature=0`, `ignore_eos=true` |

## Experiment matrix

| Variable | Values | Fixed |
|---|---|---|
| Concurrency (proxy for batch size) | 1, 2, 4, 8, 16, 32, 64, 128 | input 512 tokens, output 256 |
| Input (context) length | 128, 512, 2k, 4k, 8k, 16k tokens | concurrency 1 and 16, output 256 |
| Output length | 64, 256, 1024 | concurrency 16, input 512 |
| Model size | 7B vs 14B | the concurrency sweep above |

Use synthetic prompts of exact token length, built with the model's tokenizer, so input length is controlled precisely. Use 64 requests per point, or 4× the concurrency, whichever is larger.

## Metrics

- **TTFT** p50 and p95.
- **TPOT** (time per output token: decode time ÷ (tokens − 1)) p50.
- **End-to-end latency** p50 and p95.
- **Throughput:** output tok/s and requests/s.
- **GPU:** utilization and memory from `gpu_sampler`.
- **vLLM logs:** KV cache capacity (tokens) and max concurrency at the configured `max-model-len`.

## Procedure

1. Start the server. Save the full command and the startup log line that reports KV cache size.
2. Smoke test: `curl /v1/models`, then one chat completion.
3. Run the concurrency sweep, then the context sweep, then the output sweep: 3 repeats each, with warm-ups.
4. Repeat the concurrency sweep on 7B.
5. Cross-check one point with `vllm bench serve`.

## Deliverables

- `configs/`: exact launch commands.
- `results/*.json`.
- `REPORT.md` with:
  - Throughput vs concurrency (both models on one chart).
  - TTFT vs input length.
  - TPOT vs concurrency.
  - A table of the "sweet spot": the highest concurrency where TTFT p95 stays under 1 s.
- **What to explain:** why throughput rises with batch size (memory-bound decode makes batching nearly free until compute or KV cache saturates), why TTFT rises with context length (prefill is compute-bound and grows with input length), and where 14B saturates earlier than 7B.

## Acceptance criteria

- [ ] Every point has 3 repeats, and the spread is shown.
- [ ] The report states the GPU, vLLM version and model revision.
- [ ] The `vllm bench serve` cross-check agrees with loadgen within 10%, or the difference is explained.

## Risks

- **16k context leaves little KV room on 14B.** Record the max concurrency vLLM reports, and expect preemptions; log `num_preemptions`.
- **First-request compilation and CUDA-graph capture inflate early TTFT.** The warm-ups handle this.

## Resume bullet (fill only with measured numbers)

> Deployed Qwen2.5-14B on vLLM (L40S) and characterised TTFT/throughput across concurrency 1–128 and 128–16k-token contexts: throughput __× from batch 1→__ while TTFT p95 stayed < __ ms up to concurrency __.

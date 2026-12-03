# 02 · Quantization comparison

**Status:** built (runner + report, smoke-tested on mocks) · awaiting the GPU session · **Level:** foundational · **GPU:** L40S 48 GB (FP8 needs Ada/Hopper) · **Est.:** 4–5 GPU hours

## Goal

Compare the same model in at least four precisions on **memory, TTFT, throughput and quality**, using a fixed prompt set, and find **where quality degrades**.

## Variants

| Variant | How | Weights (approx.) |
|---|---|---|
| BF16 (reference) | `Qwen/Qwen2.5-14B-Instruct --dtype bfloat16` | ~29 GB |
| FP8 (W8, dynamic) | same checkpoint, `--quantization fp8` (online) | ~15 GB |
| GPTQ-Int8 | `Qwen/Qwen2.5-14B-Instruct-GPTQ-Int8` | ~16 GB |
| AWQ 4-bit | `Qwen/Qwen2.5-14B-Instruct-AWQ` | ~10 GB |
| GPTQ-Int4 (optional) | `Qwen/Qwen2.5-14B-Instruct-GPTQ-Int4` | ~10 GB |
| FP8 KV cache (optional, orthogonal) | BF16 weights + `--kv-cache-dtype fp8` | KV halved |

Keep every other launch flag identical: `--max-model-len 8192 --gpu-memory-utilization 0.90`.

## Metrics

**Memory**
- Weight memory, from vLLM's startup log ("model weights took X GiB").
- KV cache capacity in tokens, from the startup log. This is the real payoff of quantization: more KV means more concurrent sequences.
- `nvidia-smi` peak memory.

**Speed**
- The 01 workload at concurrency 1, 16 and 64 (input 512, output 256): TTFT p50/p95, TPOT, output tok/s.

**Quality**
- Run on a fixed set with greedy decoding (`temperature=0`):

| Set | Size | Score | Why |
|---|---|---|---|
| GSM8K (test) | 200 items, fixed seed | exact match on the final number | multi-step arithmetic degrades early under quantization |
| MMLU subset | 300 items across 10 subjects | accuracy | knowledge recall |
| JSON instruction-following | 50 prompts | % valid JSON matching a schema | format robustness |
| Long-context retrieval | 20 needle-in-a-haystack prompts at 4k and 8k | % correct | precision issues show at length |
| Agreement with BF16 | all prompts above | % identical greedy outputs; first divergence position | cheap drift signal |

- Use `lm-evaluation-harness` against the OpenAI-compatible endpoint (`local-chat-completions`) for GSM8K and MMLU, with the same version and arguments for every variant. Small custom scripts cover JSON and needle tests.
- Report 95% confidence intervals (bootstrap). A 1–2 point difference on 200 items is noise, so say so.

## Procedure

1. For each variant: launch, record startup memory lines, run the speed workload, then the quality sets.
2. Save the raw outputs (JSONL) so the BF16 diff can be recomputed later.
3. Build `REPORT.md`, then hand-inspect 10 GSM8K items where 4-bit fails and BF16 passes.

## Deliverables

- A table per variant with weights GiB, KV tokens, TTFT, tok/s and each quality score with its CI.
- A chart of throughput vs quality (Pareto view).
- **"Where quality degrades":** which task broke first, at which precision, with examples.
- A recommendation per use case, for example FP8 for production chat or AWQ when VRAM is tight.

## Acceptance criteria

- [ ] At least four variants are compared on the same hardware with the same prompts.
- [ ] Quality differences are reported with CIs, and calls of "no measurable difference" are statistically honest.
- [ ] The report explains why 4-bit can be slower at high batch: dequantization overhead, and the kernel used (Marlin vs others). Record which kernel vLLM picked.

## Risks

- **Online FP8 needs compute capability ≥ 8.9.** On A100 it falls back or fails, so use L40S or H100.
- **AWQ and GPTQ checkpoints come from different calibration runs.** Differences are not purely the quantization method, so note it.

## Resume bullet (fill after measurement)

> Compared BF16, FP8, GPTQ-Int8 and AWQ-4bit for Qwen2.5-14B on vLLM: FP8 cut weight memory __% and raised throughput __% with GSM8K within __ pts; 4-bit lost __ pts on GSM8K first while JSON validity held.

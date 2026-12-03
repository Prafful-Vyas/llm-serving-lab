# 04 · Two-model routing prototype

**Status:** built (runner + report, smoke-tested on mocks) · awaiting the GPU session · **Level:** intermediate · **GPU:** one L40S 48 GB hosting both models · **Est.:** 3–4 GPU hours

## Goal

Run a small model and a large model side by side, behind a thin router that sends short or simple requests to the small model and long or hard ones to the large model. Log the chosen model, the reason, latency and token counts. Add a fallback when a model is slow. Measure the latency, throughput and quality trade-off against sending everything to the large model.

## Setup

Two vLLM processes on one GPU, splitting memory explicitly:

```
vllm serve Qwen/Qwen2.5-3B-Instruct  --port 8001 --gpu-memory-utilization 0.25 --max-model-len 8192
vllm serve Qwen/Qwen2.5-14B-Instruct --port 8002 --gpu-memory-utilization 0.65 --max-model-len 8192
```

Start them **sequentially**, because both processes profile memory at startup. Record the KV capacity each one reports.

**Router:** extend `llm-inference-gateway`, which already does rule-based routing, least-in-flight load balancing, failover and first-token timeouts. New work:

| Feature | Detail |
|---|---|
| Routing signals | prompt tokens (from the real tokenizer, not chars/4); `max_tokens` requested; a cheap task classifier (keywords and regex for code, math and reasoning words); optional `x-quality` header |
| Decision log | one JSON line per request: `request_id`, chosen model, rule fired, prompt/completion tokens, TTFT, e2e, fallback used, status. Shipped to `results/routing_log.jsonl` and to Prometheus (`llmgw_routes_total{reason}`) |
| Slow-model fallback | if the small model's first token takes longer than X ms, retry on the large one (and the reverse when the large model is saturated). This uses the existing first-token timeout, made per-route |
| Hedged requests (stretch) | after the p95 TTFT budget, send a duplicate request and keep whichever answers first; measure the extra load it creates |

## Experiments

1. **Policy comparison** on a fixed mixed workload of 600 requests: 50% short chat (Dolly-15k), 25% GSM8K, 15% code (HumanEval prompts), 10% long-context summarization.

   | Policy | Description |
   |---|---|
   | P0 all-large | baseline |
   | P1 all-small | lower bound for quality |
   | P2 length rule | small if prompt < N tokens |
   | P3 length + task classifier | small unless code/math/reasoning or long |

   Measured for each policy: TTFT p50/p95, e2e p95, throughput, and the share of traffic to the small model.

   Quality per policy:
   - GSM8K exact match on the GSM8K slice.
   - HumanEval pass@1 on the code slice (sandboxed execution).
   - For chat, a blind pairwise spot check of 30 samples against P0 (done by hand; record the rubric).

2. **Fallback test.** Slow the small model artificially by flooding it with a background load. Show the fallback rate rising and TTFT p95 staying bounded, compared with no fallback.

3. **Threshold sweep.** Run P2 with N = 64, 256, 1k and 4k tokens and plot the quality vs latency curve.

## Deliverables

- The routing log, plus a summary table per policy.
- A quality vs latency chart.
- A fallback-under-load chart.
- **Report section "where routing goes wrong":** misrouted examples, for instance a short prompt that is actually hard.

## Acceptance criteria

- [ ] Every request is logged with its decision reason.
- [ ] The routing log sums correctly against the Prometheus counters.
- [ ] Quality loss is measured per task slice, not just averaged.
- [ ] The fallback is shown to work under real overload.

## Risks

- **Two vLLM processes on one GPU contend for compute.** Latency under load includes that interference, so note it, and compare once with each model alone.
- **Classifier rules overfit the test mix.** Tune them on a separate tuning split.

## Resume bullet (fill after measurement)

> Built a two-model router (Qwen2.5-3B + 14B on one L40S) with tokenizer-based and task rules, per-request decision logs and first-token-timeout fallback: __% of traffic served by 3B, TTFT p95 −__% vs all-14B, GSM8K within __ pts on routed traffic.

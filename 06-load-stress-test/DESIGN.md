# 06 · Load and latency stress test

**Status:** built (runner + report, smoke-tested on mocks) · awaiting the GPU session · **Level:** intermediate · **GPU:** L40S 48 GB · **Est.:** 4–5 GPU hours

## Goal

Push concurrent load until **TTFT or the error rate degrades**, find the knee, then **tune vLLM's scheduler and limits** and record before/after numbers against an explicit SLO.

## SLO (fix this before testing)

| Metric | Target |
|---|---|
| TTFT p95 | < 1.0 s |
| TPOT p95 | < 60 ms (about 16 tok/s per stream, faster than reading speed) |
| Error rate (5xx, timeouts, 429) | < 1% |

**Goodput** = requests per second that meet every SLO target. This is the headline metric: raw throughput past the knee is meaningless.

## Load method

Use **open-loop** Poisson arrivals at a fixed request rate. A closed-loop "N concurrent users" test slows itself down when the server slows, which hides queueing. This needs the open-loop mode added to `common/loadgen`. Cross-check one level with `vllm bench serve --request-rate`.

- **Ramp:** 0.5, 1, 2, 4, 6, 8, 10, 12, 16 req/s, …, 5 minutes per step, until the error rate exceeds 5% or TTFT p95 exceeds 10 s.
- **Workload:** the 04 mix (realistic lengths), plus a second run with long inputs only (4k tokens in, 256 out) to stress prefill.
- **Also test:**
  - a spike (2× the knee rate for 60 s, then back) to watch recovery time;
  - a soak at 80% of the knee for 30 minutes, to watch for memory creep or throughput decay.

## What to watch while ramping (from project 07's dashboard)

- `vllm:num_requests_running` and `vllm:num_requests_waiting` (queue depth).
- KV cache usage %.
- `vllm:num_preemptions` (KV pressure forces recomputation).
- GPU utilization.
- Gateway 429s from admission control.

## Tuning experiments (one change at a time, rerunning the ramp each time)

| Knob | Values | Hypothesis |
|---|---|---|
| `--max-num-seqs` | 32, 64, 128, 256 | higher raises throughput until KV pressure causes preemptions and TTFT jumps |
| `--max-num-batched-tokens` | 2048, 4096, 8192, 16384 | a smaller budget makes chunked prefill interleave better with decode (TPOT stays low), but slows prefill (TTFT rises) |
| `--enable-chunked-prefill` | on/off (if the pinned version allows) | on prevents long prompts from blocking decodes |
| `--max-model-len` | 4k, 8k, 16k | a shorter max context leaves more KV for concurrency |
| `--gpu-memory-utilization` | 0.85, 0.90, 0.95 | more KV, less safety margin |
| Gateway admission (`max_inflight`) | none, at knee, at 80% of knee | shedding load with 429 keeps the requests it admits inside the SLO |
| Prefix caching | off/on | on raises goodput for the shared-prompt mix |

## Deliverables

- Charts of TTFT p95 / TPOT p95 / error rate vs offered load, with the knee marked, for the default and the tuned configuration.
- A **before/after table:** goodput, the knee rate, and p95 latencies at 80% of the knee.
- Spike recovery time and the soak result.
- **Recommended production config**, explained one knob at a time.

## Acceptance criteria

- [ ] The test is open-loop, and the knee is defined against the stated SLO.
- [ ] Every tuning change is a single variable, compared with the default on identical prompts and rates.
- [ ] Goodput is reported, not just throughput.
- [ ] The load generator is not the bottleneck: show its CPU usage, or run it on a separate machine.

## Risks

- **The load generator saturates.** Python asyncio struggles above roughly 2k streaming chunks/s, as seen with llm-inference-gateway. Use several loadgen processes or `vllm bench serve` at high rates.
- **Rented hosts give noisy neighbours.** Repeat the knee measurement 3 times.

## Resume bullet (fill after measurement)

> Load-tested Qwen2.5-14B on vLLM with open-loop Poisson traffic against a TTFT p95 < 1 s SLO: tuning max-num-seqs/batched-tokens/chunked prefill moved the knee from __ to __ req/s and raised goodput __%; gateway admission control held p95 at __ ms during 2× spikes.

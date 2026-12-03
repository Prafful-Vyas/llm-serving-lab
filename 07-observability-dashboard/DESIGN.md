# 07 · Observability dashboard

**Status:** built (runner + report, smoke-tested on mocks) · awaiting the GPU session · **Level:** close to target work · **GPU:** runs alongside every GPU session · **Est.:** 1–2 GPU hours (most work is local)

## Goal

Export metrics from the serving engine, the GPU and the gateway into Prometheus. Build a Grafana dashboard as code, and define **5–7 alerts or daily checks** you would actually watch, each with a reason and a runbook line.

## Stack (one `docker-compose.yml` on the GPU box)

| Component | Source |
|---|---|
| vLLM metrics | each `vllm serve` exposes `/metrics` |
| GPU metrics | NVIDIA **DCGM exporter** (`DCGM_FI_DEV_GPU_UTIL`, `DCGM_FI_DEV_FB_USED`, `DCGM_FI_DEV_POWER_USAGE`, `DCGM_FI_DEV_GPU_TEMP`) |
| Gateway metrics | `llm-inference-gateway` `/metrics` (`llmgw_*`: TTFT, inter-token latency, tokens, cost, routes, fallbacks, circuit state, rejections) |
| Prometheus | scrapes all three every 5 s; 15-day retention; config in the repo |
| Grafana | dashboards and alert rules **provisioned from files** (`grafana/provisioning/`), so they live in git and not only in the UI |

Develop locally against recorded data first: run Prometheus and Grafana on the laptop against the gateway with mock backends and the CPU vLLM from CI. The dashboard is then ready before any GPU time is spent.

## Dashboard rows (one panel per bullet)

1. **Traffic:** requests/s by model and status; routing distribution; fallbacks/s; escalations/s (08).
2. **Latency:** TTFT p50/p95/p99 (`histogram_quantile` over `vllm:time_to_first_token_seconds_bucket` and `llmgw_ttft_seconds_bucket`); inter-token latency p95; e2e p95.
3. **Engine and queues:** `vllm:num_requests_running`, `vllm:num_requests_waiting`, KV cache usage %, preemptions/s.
4. **Cache:** prefix cache hit rate (`rate(hits) / rate(queries)`), cached tokens share.
5. **Throughput and cost:** prompt and generation tokens/s, $/hour, $/1M tokens (from 05), escalation spend today versus the cap (08).
6. **GPU:** utilization, memory used, power, temperature, per GPU.

**Verify every vLLM metric name against the pinned version's `/metrics` output.** Names changed across versions (for example `gpu_cache_usage_perc` became `kv_cache_usage_perc`). Keep a `METRICS.md` mapping table.

## Alerts and daily checks (definitions to refine against real baselines from 01 and 06)

| # | Alert | PromQL (sketch) | For | Why / runbook |
|---|---|---|---|---|
| 1 | TTFT p95 over SLO | `histogram_quantile(0.95, sum by (le)(rate(vllm:time_to_first_token_seconds_bucket[5m]))) > 1` | 10m | users feel it first; check queue depth, then preemptions, then whether load exceeds the knee from 06 |
| 2 | Queue building up | `vllm:num_requests_waiting > 20` | 5m | at capacity; scale out, or tighten admission (`max_inflight`) |
| 3 | KV cache pressure | `vllm:kv_cache_usage_perc > 0.95` and `rate(vllm:num_preemptions_total[5m]) > 0` | 10m | preemptions recompute work; lower `max-num-seqs` or `max-model-len`, or add GPU |
| 4 | Error rate | `sum(rate(llmgw_requests_total{status="error"}[5m])) / sum(rate(llmgw_requests_total[5m])) > 0.02` | 5m | backend failures; check circuit state and engine logs |
| 5 | Backend circuit open | `max(llmgw_circuit_open) == 1` | 2m | a replica is down; traffic is on fallback, so confirm capacity |
| 6 | Escalation spend (08) | `increase(llmgw_cost_usd_total{backend="commercial"}[1d]) > 0.8 * DAILY_CAP` | – | about to hit the hard cap; check why escalation rate rose |
| 7 | **Daily check:** cache hit rate drop | hit rate over the last 24h < 70% of the 7-day average | daily | a prompt template change probably broke the prefix (a timestamp in the system prompt?) |

Also on the daily list, but not paging: GPU utilization below 20% for over 6 hours (paying for idle capacity), and GPU temperature above 85 °C.

## Validation (fire-drill each alert once)

| Alert | How to trigger it |
|---|---|
| 1, 2 | drive load above the knee (06) |
| 3 | `--max-num-seqs 512` with long prompts |
| 4, 5 | kill a backend |
| 6 | set a tiny cap |
| 7 | inject a timestamp into the system prompt |

Screenshot each one firing and resolving.

## Deliverables

- `docker-compose.yml`, `prometheus.yml`, provisioned dashboard JSON and alert rules.
- `METRICS.md` (name mapping).
- `RUNBOOK.md` (one section per alert).
- Fire-drill screenshots and a dashboard screenshot during a 06 load ramp (for the README).

## Acceptance criteria

- [ ] `docker compose up` on a fresh box brings up the full dashboard with no clicks.
- [ ] Every alert has been fired on purpose at least once, and the evidence is kept.
- [ ] The alert thresholds are based on measured baselines, with the source cited (01/06).

## Resume bullet (fill after measurement)

> Built Prometheus/Grafana observability for a vLLM + gateway stack (DCGM GPU metrics, TTFT/ITL percentiles, queue depth, KV/prefix-cache usage, cost), provisioned as code with 7 fire-drilled alerts and runbooks.

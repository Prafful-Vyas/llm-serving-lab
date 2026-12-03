# 05 · Cost-per-token measurement

**Status:** built (runner + report, smoke-tested on mocks) · awaiting the GPU session · **Level:** intermediate · **GPU:** L40S 48 GB · **Est.:** 2–3 GPU hours

## Goal

Count input and output tokens for every request, then compute the **effective cost per million tokens** under a mixed workload. Include the effect of prefix caching and routing, and compare against a pure large-model baseline.

## Cost model (state it explicitly in the report)

Self-hosted cost is **time**, not tokens: you pay for GPU-hours whether or not they are busy.

```
cost_per_1M_output_tokens = (gpu_usd_per_hour × wall_hours) / output_tokens × 1e6
cost_per_1M_total_tokens  = (gpu_usd_per_hour × wall_hours) / (input + output tokens) × 1e6
```

Three views, all reported:

| View | Meaning |
|---|---|
| **Saturated** | the GPU kept busy at the best throughput (from 01/06). The lower bound. |
| **At workload utilization** | cost at the actual request rate of a realistic mix, including idle capacity. What a real deployment pays. |
| **Per request class** | prefill and decode GPU time split by request type, so routing and caching savings can be attributed |

**Attribution method** (needed because one GPU serves many requests at once): split a run's GPU-seconds across requests in proportion to `prompt_tokens × w_prefill + completion_tokens × w_decode`. The weights are calibrated from 01's measurements of prefill tok/s and decode tok/s. Document the weights. Cached prompt tokens count as roughly free in prefill; the vLLM counters give how many tokens were cached.

## Instrumentation

- The gateway already counts prompt and completion tokens from backend usage (`llmgw_tokens_total`).
- Add **cached prompt tokens** per request where the engine reports them (`usage.prompt_tokens_details.cached_tokens` if the pinned vLLM fills it in; otherwise estimate from the engine's hit counters per run and state this).
- Add **per-request GPU-second attribution** using the method above.
- Add `llmgw_cost_usd_total{model,request_class}`.
- Price inputs (GPU $/hour, and for comparison the commercial API $/1M input and output) live in config, never in code, and are written into every result file.

## Experiments

| Config | Routing | Prefix cache |
|---|---|---|
| C0 baseline | all → 14B | off |
| C1 | all → 14B | on |
| C2 | 3B/14B router (best policy from 04) | off |
| C3 | router | on |

- **Workload:** the 04 mix, plus a shared-system-prompt share (40% of requests carry one of 3 fixed 1.5k-token system prompts).
- **Arrival:** open-loop Poisson at two rates, "busy" (about 70% of 01's saturated throughput) and "quiet" (about 15%).
- **Duration:** 20 minutes per configuration per rate.

## Deliverables

- A table of $/1M output tokens and $/1M total tokens for C0–C3 × busy/quiet, in all three views.
- A savings waterfall: baseline → caching → routing → both.
- **Comparison column:** the same token volume priced at one or two commercial API list prices, as a reference point. State the date and the source of the prices.
- **Break-even analysis:** at what sustained request rate the rented GPU becomes cheaper than the API for this mix.

## Acceptance criteria

- [ ] The cost formula, attribution weights and price inputs are written in the report.
- [ ] The token totals in the result files match the gateway's Prometheus counters.
- [ ] The quiet-rate numbers show that idle capacity dominates cost at low utilization. This is a finding, not something to hide.

## Risks

- **GPU rental prices swing a lot between providers.** Present the results as a function of $/hour, and plot cost against price.
- **Attribution is an approximation.** Show the sensitivity: a ±20% change in the weights moves the results by __.

## Resume bullet (fill after measurement)

> Instrumented per-request token and GPU-time metering across a 3B/14B self-hosted stack: routing + prefix caching cut effective cost from $__ to $__ per 1M output tokens vs all-14B at __ req/s; break-even with commercial API pricing at __ req/s sustained.

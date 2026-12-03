# 09 · End-to-end mini control plane

**Status:** built (runner + report, smoke-tested on mocks) · awaiting the GPU session · **Level:** close to target work · **GPU:** L40S 48 GB · **Est.:** 5–6 GPU hours (including a 3–4 hour run) + API spend under the 08 cap

## Goal

Combine **routing (04) + prefix caching (03) + metering (05) + one fallback (04/08)** into a single service, observed by the dashboard from 07. Run it for **several hours** on a realistic prompt mix and produce a short report:
- cache hit rate;
- routing distribution;
- p95 TTFT;
- estimated cost compared with sending everything to the large model.

## Architecture

```
clients ──► gateway (FastAPI)
              ├─ router (04): tokenizer length + task rules → small | large | escalate
              ├─ admission control (06 tuned limits) → 429 when saturated
              ├─ failover + circuit breakers (existing) → other replica → fallback model
              ├─ escalation (08, capped, switchable)
              └─ metering (05): tokens, cached tokens, GPU-second attribution, $ per request
                    │
     ┌──────────────┼──────────────────┐
  vLLM 3B        vLLM 14B           commercial API
  (prefix cache) (prefix cache)     (hard cap)
                    │
          Prometheus + Grafana (07), run log JSONL
```

All of these exist after 03–08. This project is about **integration, configuration and a long realistic run**.

## Realistic prompt mix (deterministic, replayable)

| Share | Class | Source | Shape |
|---|---|---|---|
| 35% | short chat | Dolly-15k (CC BY-SA) | 20–200 tokens in |
| 20% | RAG-style | 6 fixed 2–4k-token "document" prefixes + question | high prefix reuse |
| 15% | agent/system-prompt traffic | 3 fixed 1.5k-token system prompts + task | high prefix reuse |
| 15% | math | GSM8K (MIT) | needs the large model |
| 10% | code | HumanEval prompts (MIT) | needs the large model |
| 5% | long summarization | 6–10k-token synthetic or public-domain texts | stresses prefill |

**Arrival:** open-loop Poisson. The rate follows a compressed "day" curve: a quiet start, a ramp to about 70% of the knee from 06, a 10-minute 1.3× peak, then decline. This tests autoscaling-free behavior under realistic swings.

## Runs

| Run | Config | Length |
|---|---|---|
| R-baseline | everything → 14B, no caching, no escalation | 1 h (same arrival curve, compressed) |
| R-control-plane | full stack, escalation E2/E3 on, $ cap active | 3–4 h |
| R-chaos (within R-control-plane) | at hour 2, kill the 3B backend for 5 minutes | – |

R-chaos checks that the fallback carries the traffic, the circuit opens and closes, and the alerts fire and resolve.

## Report (`REPORT.md`, about two pages, numbers only from the run files)

1. **Headline table** (R-control-plane vs R-baseline):
   - p95 TTFT;
   - p95 e2e;
   - goodput against the 06 SLO;
   - error rate;
   - $/1M output tokens;
   - total $ for the run;
   - escalation spend.
2. **Prefix cache hit rate:** overall and per traffic class (expected high on RAG and agent traffic, low on chat).
3. **Routing distribution:**
   - the share to 3B, 14B and the API, and the reasons;
   - the misroute rate from quality spot checks: GSM8K and HumanEval accuracy on routed traffic vs all-14B.
4. **Fallback event:** a timeline of the chaos window (latency, fallback rate, circuit state, alerts).
5. **Cost:** a waterfall from all-14B to routing to caching to the net cost after escalation spend, at the measured utilization, plus a note on idle cost.
6. **What I'd change next:** for example autoscaling, a learned router, KV-aware routing, or speculative decoding.

## Acceptance criteria

- [ ] At least 3 hours of continuous traffic, with no manual intervention apart from the planned chaos step.
- [ ] Every report number is reproducible from `results/` by `make report`.
- [ ] The routing log, Prometheus counters and metering totals agree within 1%.
- [ ] API spend is within the cap, and the cap's log shows it.
- [ ] Dashboard screenshots cover the full run, including the chaos window.

## Risks

- **Rental interruptions during a long run** (especially spot instances). Use on-demand for this run and checkpoint the results files every 10 minutes.
- **Quality checks need labelled data.** Only the math and code slices have automatic grading; chat quality is a small manual spot check and is labelled as such.

## Resume bullet (fill after measurement)

> Ran a self-built LLM control plane (3B/14B vLLM routing, prefix caching, metering, failover, capped Claude escalation) for __ h on a realistic mix: __% prefix-cache hit rate, __% of traffic on 3B, p95 TTFT __ ms, and __% lower cost per 1M tokens than all-14B; survived a backend kill with __ errors.

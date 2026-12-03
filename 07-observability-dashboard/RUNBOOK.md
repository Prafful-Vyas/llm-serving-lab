# Runbook

One section per alert in `prometheus/rules.yml`. "Fire drill" is how to trigger the alert on purpose. Record the evidence with `python alerts_evidence.py --watch 900`, which saves the firing and resolved timestamps to `results/`.

## 1. TTFT p95 over SLO
- **Meaning:** users wait more than 1 s for the first token. This is the first thing users notice.
- **Check, in order:**
  1. Queue depth (alert 2). Is load above the knee measured in project 06?
  2. Preemptions (alert 3).
  3. Long-prompt share in traffic.
  4. A recent config change.
- **Act:**
  - Tighten gateway admission (`max_inflight`) so admitted requests stay inside the SLO.
  - Add a replica.
  - Route long prompts elsewhere.
- **Fire drill:** `python 06-load-stress-test/run.py ramp --rates 1.5x-knee` for 10 minutes.

## 2. Queue building up
- **Meaning:** requests are waiting for a scheduler slot (`max-num-seqs` or KV cache is full).
- **Act:** scale out; or lower `max_inflight` at the gateway to shed load with a 429 instead of queueing; or check whether a large batch job is flooding the endpoint.
- **Fire drill:** the same overload as alert 1.

## 3. KV cache pressure
- **Meaning:** the KV pool is above 95% full and the engine is preempting (recomputing) sequences, which wastes GPU time and makes latency spiky.
- **Act:** lower `--max-num-seqs` or `--max-model-len`; enable FP8 KV cache (project 02); or move to a GPU with more memory.
- **Fire drill:** restart with `--max-num-seqs 512` and send long-input traffic (`06 ramp --workload long-input`).

## 4. Error rate
- **Meaning:** more than 2% of gateway requests fail.
- **Act:**
  - Check `llmgw_requests_total{status="error"}` by backend, then the circuit state (alert 5), then the engine logs.
  - Out-of-memory errors at startup mean the memory split between co-hosted models is wrong (project 04).
- **Fire drill:** `docker stop` / kill one engine while traffic flows.

## 5. Backend circuit open
- **Meaning:** a backend failed N times in a row; the gateway is routing around it. Users are served, but by the fallback.
- **Act:** confirm the fallback has capacity for the extra load; restart or replace the failed engine. The circuit closes on its own after a successful probe.
- **Fire drill:** kill the small-model engine in project 09's chaos step.

## 6. Escalation spend near cap
- **Meaning:** paid API spend today is above 80% of the daily cap. At 100% the gateway stops escalating (fails closed).
- **Act:** look at `llmgw_escalations_total` by trigger. A jump in E2 (local failure) means the local stack is unhealthy. A jump in E3 (validation) usually means a prompt or schema change.
- **Fire drill:** set the daily cap to $0.05 in the gateway config and send `x-quality: max` traffic.

## 7. Prefix cache hit rate drop (daily check)
- **Meaning:** reuse fell below 70% of its 7-day level. The usual cause is a prompt-template change that made the shared prefix unique, such as a timestamp or request ID in the system prompt.
- **Act:** diff recent prompt templates; put volatile content after the stable prefix (project 03's guidance section).
- **Fire drill:** inject `datetime.now()` into the system prompt of the W1 workload and replay it.

## Daily checks
- **GPU averaged under 20% for 6 hours:** you are paying for idle capacity. Consider scaling down or consolidating models onto one GPU.
- **GPU above 85 °C:** check the host's cooling or the provider. Sustained heat causes clock throttling, which shows up as a throughput drop.

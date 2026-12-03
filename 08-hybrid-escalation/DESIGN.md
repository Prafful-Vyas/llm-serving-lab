# 08 · Simple hybrid path (escalation to a commercial API)

**Status:** built (runner + report, smoke-tested on mocks) · awaiting the GPU session · **Level:** close to target work · **GPU:** L40S (local models from 04) · **Est.:** 1–2 GPU hours + **API spend hard-capped at $5**

## Goal

Add an **optional, capped and switchable** escalation path from the self-hosted models to a commercial API. Log every escalation with its reason, and measure the cost and latency difference against staying local.

## Provider and model

- **Anthropic Claude via the official `anthropic` Python SDK**, not an OpenAI-compatible shim, behind the gateway's backend interface.
- The default escalation model is **`claude-opus-5-5`**, the current Opus: list price **$4 / 1M input, $20 / 1M output, cache reads $0.20 / 1M**. These prices come from the Anthropic API reference cached on 2026-11-03; re-check the pricing page on the day you run the experiment and store the prices in config.
- The model ID is configurable, so a cheaper tier can be compared; record which one each run used.

**Adapter notes (OpenAI-style request → Anthropic Messages API):**
- Move `system` messages into the top-level `system` field.
- Map streaming events back to OpenAI SSE chunks.
- **Drop `temperature`/`top_p`:** on current models and API versions, sampling parameters are rejected with a 400.
- Thinking on Opus 5.5 cannot be disabled; control cost and latency with `output_config: {effort: "low"}` for escalated chat. Measure `low` vs `medium`.
- Always check `stop_reason`. Handle `"refusal"` by returning the local answer if one exists. Enable the server-side refusal fallback (`fallbacks: "default"` with the `server-side-fallback-2026-07-01` beta) and say so in the README.
- Put the cacheable stable prefix (the system prompt) first and mark it with `cache_control` so repeated escalations hit Claude's prompt cache. This is the same principle as project 03, now on the commercial side. Verify with `usage.cache_read_input_tokens`.
- Use typed SDK exceptions (rate limit vs 5xx vs 400) to decide whether to retry. Never retry a 400.

## When to escalate (each rule individually switchable)

| Trigger | Description |
|---|---|
| E1 quality request | the client sends `x-quality: max` (or the router's "hard" class) and policy allows it |
| E2 local failure | every local replica failed or the circuit is open (last-resort fallback instead of a 503) |
| E3 validation failure | the local answer fails a check (invalid JSON for a schema request, empty or truncated output); retry once on the API |
| E4 local overload (optional) | local queue wait estimate > X s and the request is latency-critical |

## Hard caps and the kill switch

- **Kill switch:** `ESCALATION_ENABLED=false` (env) plus `POST /admin/escalation {enabled:false}` (runtime). When disabled, the triggers degrade to local-only behavior: E2 returns 503, E3 returns the local answer flagged as `validation_failed`.
- **Per-request cap:** `max_tokens` is forced to at most 1024 and input over 8k tokens is refused for escalation.
- **Budget caps:** daily and total limits on requests, input tokens, output tokens and USD, stored in SQLite with an atomic check-and-reserve **before** the call (reserve the worst case, then settle actual usage after). Two concurrent requests can therefore never overshoot the cap.
- **When a cap is hit:** fall back to local behavior, emit `llmgw_rejected_total{reason="escalation_cap"}` and log it. Never fail open.
- **Secrets:** the API key comes from env or a secret store and is never logged. Prompts are logged only as hashes plus lengths, unless debug logging is explicitly enabled.

## Logging

One line per escalation: `request_id`, trigger (E1–E4), the local model tried, local outcome, API model, input/output/cached tokens, cost (USD), API TTFT and e2e, and the remaining budget.

## Experiments

1. **Cost and latency difference.** Take 100 requests from the 04 mix tagged "hard". Run them local-14B only, then escalated. Compare TTFT p50/p95, e2e, $/request and quality (GSM8K and HumanEval slices).
2. **Trigger rates.** Run the 09-style mix for 30 minutes with E1–E3 on. Report the escalation rate per trigger and the spend per 1k requests.
3. **Cap enforcement.** Set the cap to $0.10, fire 50 concurrent escalations, and show the spend stopped at the cap with no overshoot.
4. **Kill switch.** Toggle it mid-run and show escalations dropping to zero within one request.

## Deliverables

- The adapter and escalation module (in `llm-inference-gateway`), with tests that use a mocked Anthropic client. No real API calls in CI.
- An escalation log and a cost/latency comparison table.
- A cap-enforcement test result and a kill-switch demo.
- A README section on when escalation is worth it, with numbers.

## Acceptance criteria

- [ ] Total real API spend for the whole project is ≤ $5, enforced by the project's own cap (eat your own dog food).
- [ ] The concurrent-overshoot test passes.
- [ ] Disabling works at runtime without a restart.
- [ ] Every escalated response carries `x-gateway-escalated: <trigger>`.

## Resume bullet (fill after measurement)

> Added a capped, switchable escalation path from self-hosted Qwen to Claude (official SDK) with atomic budget reservation and per-trigger logging: escalated __% of hard requests, +__ pts GSM8K at $__/1k requests and +__ ms p95; zero cap overshoot across 50 concurrent requests.

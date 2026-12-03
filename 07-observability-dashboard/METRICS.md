# Metric names used by the dashboard and alerts

Before the first GPU session, check every name against the pinned vLLM version's `/metrics` output (`curl -s localhost:8000/metrics | grep '^vllm:' | cut -d'{' -f1 | sort -u`), because vLLM renames metrics between versions. `tests/test_observability.py` fails if a panel or alert uses a name not listed here.

| Purpose | Name used | Older / alternative names (`common/metrics_scrape.py` handles them) |
|---|---|---|
| Time to first token histogram | `vllm:time_to_first_token_seconds` | – |
| Running / waiting requests | `vllm:num_requests_running`, `vllm:num_requests_waiting` | – |
| KV cache usage (0–1) | `vllm:kv_cache_usage_perc` | `vllm:gpu_cache_usage_perc` |
| Preemptions | `vllm:num_preemptions_total` | `vllm:num_preemptions` |
| Prefix cache queries / hits (tokens) | `vllm:prefix_cache_queries_total`, `vllm:prefix_cache_hits_total` | `vllm:gpu_prefix_cache_queries_total`, `..._hits_total`, or (very old) a `gpu_prefix_cache_hit_rate` gauge |
| Prompt / generation tokens | `vllm:prompt_tokens_total`, `vllm:generation_tokens_total` | – |
| Gateway | `llmgw_requests_total`, `llmgw_routes_total`, `llmgw_fallbacks_total`, `llmgw_rejected_total`, `llmgw_ttft_seconds`, `llmgw_inter_token_seconds`, `llmgw_request_seconds`, `llmgw_tokens_total`, `llmgw_cost_usd_total`, `llmgw_inflight`, `llmgw_circuit_open`, `llmgw_escalations_total`, `llmgw_escalation_spent_usd`, `llmgw_escalation_budget_usd` | defined in `llm-inference-gateway/gateway/metrics.py` |
| GPU (DCGM exporter) | `DCGM_FI_DEV_GPU_UTIL`, `DCGM_FI_DEV_FB_USED`, `DCGM_FI_DEV_POWER_USAGE`, `DCGM_FI_DEV_GPU_TEMP` | – |

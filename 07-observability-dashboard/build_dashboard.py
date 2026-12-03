"""Generates grafana/dashboards/llm-serving.json from the panel list below, so the dashboard is
reviewed as code rather than clicked together. Run after editing: python build_dashboard.py"""

import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
DS = {"type": "prometheus", "uid": "prometheus"}

ROWS = [
    ("Traffic", [
        ("Requests/s by model and status", ["sum by (model, status) (rate(llmgw_requests_total[1m]))"], "reqps"),
        ("Routing decisions/s by reason", ["sum by (model, reason) (rate(llmgw_routes_total[1m]))"], "reqps"),
        ("Fallbacks and escalations/s", ["sum(rate(llmgw_fallbacks_total[1m]))",
                                         "sum by (trigger) (rate(llmgw_escalations_total[1m]))"], "reqps"),
        ("Rejected/s by reason", ["sum by (reason) (rate(llmgw_rejected_total[1m]))"], "reqps"),
    ]),
    ("Latency", [
        ("Engine TTFT p50/p95/p99", [f"histogram_quantile({q}, sum by (le) (rate(vllm:time_to_first_token_seconds_bucket[5m])))"
                                     for q in (0.5, 0.95, 0.99)], "s"),
        ("Gateway TTFT p95 by backend", ["histogram_quantile(0.95, sum by (le, backend) (rate(llmgw_ttft_seconds_bucket[5m])))"], "s"),
        ("Inter-token latency p95", ["histogram_quantile(0.95, sum by (le, backend) (rate(llmgw_inter_token_seconds_bucket[5m])))"], "s"),
        ("End-to-end p95", ["histogram_quantile(0.95, sum by (le, backend) (rate(llmgw_request_seconds_bucket[5m])))"], "s"),
    ]),
    ("Engine and queues", [
        ("Running vs waiting requests", ["sum by (instance) (vllm:num_requests_running)",
                                         "sum by (instance) (vllm:num_requests_waiting)"], "short"),
        ("KV cache usage", ["max by (instance) (vllm:kv_cache_usage_perc)"], "percentunit"),
        ("Preemptions/s", ["sum by (instance) (rate(vllm:num_preemptions_total[5m]))"], "short"),
        ("Gateway in-flight by backend", ["sum by (backend) (llmgw_inflight)"], "short"),
    ]),
    ("Cache", [
        ("Prefix cache hit rate (5m)", ["sum by (instance) (rate(vllm:prefix_cache_hits_total[5m])) / "
                                        "sum by (instance) (rate(vllm:prefix_cache_queries_total[5m]))"], "percentunit"),
        ("Prefix cache hit rate (24h)", ["sum(increase(vllm:prefix_cache_hits_total[1d])) / "
                                         "sum(increase(vllm:prefix_cache_queries_total[1d]))"], "percentunit"),
    ]),
    ("Throughput and cost", [
        ("Tokens/s (prompt, generation)", ["sum(rate(vllm:prompt_tokens_total[1m]))",
                                           "sum(rate(vllm:generation_tokens_total[1m]))"], "short"),
        ("Gateway tokens/s by backend", ["sum by (backend, kind) (rate(llmgw_tokens_total[1m]))"], "short"),
        ("Cost USD/hour by backend", ["sum by (backend) (rate(llmgw_cost_usd_total[5m])) * 3600"], "currencyUSD"),
        ("Escalation spend today vs cap", ["llmgw_escalation_spent_usd{window=\"day\"}",
                                           "llmgw_escalation_budget_usd{window=\"day\"}"], "currencyUSD"),
    ]),
    ("GPU", [
        ("GPU utilisation", ["DCGM_FI_DEV_GPU_UTIL"], "percent"),
        ("GPU memory used", ["DCGM_FI_DEV_FB_USED"], "decmbytes"),
        ("Power", ["DCGM_FI_DEV_POWER_USAGE"], "watt"),
        ("Temperature", ["DCGM_FI_DEV_GPU_TEMP"], "celsius"),
    ]),
]


def build() -> dict:
    panels, y, pid = [], 0, 1
    for title, items in ROWS:
        panels.append({"type": "row", "title": title, "id": pid, "gridPos": {"h": 1, "w": 24, "x": 0, "y": y},
                       "collapsed": False, "panels": []})
        pid, y = pid + 1, y + 1
        for i, (ptitle, exprs, unit) in enumerate(items):
            panels.append({
                "type": "timeseries", "title": ptitle, "id": pid, "datasource": DS,
                "gridPos": {"h": 8, "w": 12, "x": 12 * (i % 2), "y": y + 8 * (i // 2)},
                "fieldConfig": {"defaults": {"unit": unit}, "overrides": []},
                "options": {"legend": {"displayMode": "list", "placement": "bottom"}, "tooltip": {"mode": "multi"}},
                "targets": [{"refId": chr(65 + j), "datasource": DS, "expr": e} for j, e in enumerate(exprs)],
            })
            pid += 1
        y += 8 * ((len(items) + 1) // 2)
    panels.append({"type": "alertlist", "title": "Firing alerts", "id": pid, "gridPos": {"h": 8, "w": 24, "x": 0, "y": y},
                   "options": {"alertInstanceLabelFilter": "", "stateFilter": {"firing": True, "pending": True}}})
    return {"uid": "llm-serving", "title": "LLM serving", "schemaVersion": 39, "version": 1, "refresh": "10s",
            "time": {"from": "now-1h", "to": "now"}, "tags": ["vllm", "llm"], "panels": panels}


if __name__ == "__main__":
    out = HERE / "grafana" / "dashboards" / "llm-serving.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(build(), indent=2), encoding="utf-8")
    print(f"wrote {out} ({sum(1 for p in build()['panels'] if p['type'] == 'timeseries')} panels)")

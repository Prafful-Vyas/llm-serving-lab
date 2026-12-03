"""Reads vLLM's Prometheus /metrics and computes per-run deltas.

Metric names changed across vLLM versions, so each logical metric lists candidate names and the
first one present wins; the names actually used are returned so reports can state them.
"""

import httpx
from prometheus_client.parser import text_string_to_metric_families

CANDIDATES = {
    "prefix_cache_queries": ["vllm:prefix_cache_queries_total", "vllm:prefix_cache_queries",
                             "vllm:gpu_prefix_cache_queries_total", "vllm:gpu_prefix_cache_queries"],
    "prefix_cache_hits": ["vllm:prefix_cache_hits_total", "vllm:prefix_cache_hits",
                          "vllm:gpu_prefix_cache_hits_total", "vllm:gpu_prefix_cache_hits"],
    "kv_cache_usage": ["vllm:kv_cache_usage_perc", "vllm:gpu_cache_usage_perc"],
    "preemptions": ["vllm:num_preemptions_total", "vllm:num_preemptions"],
    "running": ["vllm:num_requests_running"],
    "waiting": ["vllm:num_requests_waiting"],
    "prompt_tokens": ["vllm:prompt_tokens_total", "vllm:prompt_tokens"],
    "generation_tokens": ["vllm:generation_tokens_total", "vllm:generation_tokens"],
}


def parse(text: str) -> dict[str, float]:
    """Sum of samples per metric name (across label sets such as model_name/engine)."""
    out: dict[str, float] = {}
    for fam in text_string_to_metric_families(text):
        for s in fam.samples:
            if s.name.endswith(("_bucket", "_created")):
                continue
            out[s.name] = out.get(s.name, 0.0) + s.value
    return out


def snapshot(base_url: str) -> dict[str, float]:
    """base_url is the server root (http://host:8000), not /v1."""
    return parse(httpx.get(f"{base_url.rstrip('/')}/metrics", timeout=10).raise_for_status().text)


def resolve(raw: dict[str, float]) -> tuple[dict[str, float | None], dict[str, str | None]]:
    values, names = {}, {}
    for key, cands in CANDIDATES.items():
        name = next((c for c in cands if c in raw), None)
        values[key], names[key] = (raw[name] if name else None), name
    return values, names


def delta(before: dict[str, float], after: dict[str, float]) -> dict:
    """Counter deltas and the prefix-cache hit rate between two snapshots."""
    b, _ = resolve(before)
    a, names = resolve(after)
    d = {}
    for key in ("prefix_cache_queries", "prefix_cache_hits", "preemptions", "prompt_tokens", "generation_tokens"):
        d[key] = (a[key] - b[key]) if a[key] is not None and b[key] is not None else None
    q, h = d["prefix_cache_queries"], d["prefix_cache_hits"]
    d["prefix_cache_hit_rate"] = round(h / q, 4) if q else None
    d["kv_cache_usage_end"] = a["kv_cache_usage"]
    d["metric_names"] = names
    return d

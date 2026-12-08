"""One measured configuration = load + engine-metric deltas + GPU samples, repeated, aggregated."""

import asyncio
import tempfile
from pathlib import Path

from common import gpu_sampler, metrics_scrape
from common.loadgen import LoadSpec, Slo, run, summarize, write_records
from common.stats import median_spread

KEYS = ["req_per_s", "output_tok_per_s", "ttft_p50_ms", "ttft_p95_ms", "ttft_p99_ms", "tpot_p50_ms", "tpot_p95_ms",
        "e2e_p50_s", "e2e_p95_s", "error_rate", "goodput_req_per_s"]


def run_point(root: str, model: str, items: list[dict], *, concurrency=None, schedule=None, requests=None,
              repeats=3, max_tokens=None, ignore_eos=False, slo: Slo | None = None, records_dir=None,
              tag="point", headers=None, warmup=2, item_transform=None) -> dict:
    """root = server root (no /v1). Returns per-repeat summaries plus median/min/max per key metric.
    item_transform(items, repeat_index) lets a caller vary prompts per repeat (e.g. a cache-busting salt)."""
    reps = []
    for i in range(repeats):
        rep_items = item_transform(items, i) if item_transform else items
        spec = LoadSpec(url=f"{root}/v1", model=model, items=rep_items, concurrency=concurrency, schedule=schedule,
                        requests=requests, max_tokens=max_tokens, ignore_eos=ignore_eos, seed=i,
                        headers=headers or {}, warmup=warmup)
        gpu_csv = Path(records_dir or tempfile.gettempdir()) / f"{tag}.r{i}.gpu.csv"
        try:
            before = metrics_scrape.snapshot(root)
        except Exception:  # endpoint without /metrics (e.g. a third-party API)
            before = None
        with gpu_sampler.GpuSampler(gpu_csv):
            records, wall = asyncio.run(run(spec))
        s = summarize(records, wall, slo)
        if before is not None:
            s["engine"] = metrics_scrape.delta(before, metrics_scrape.snapshot(root))
        s["gpu"] = gpu_sampler.summarize(gpu_csv)
        if records_dir:
            write_records(records, Path(records_dir) / f"{tag}.r{i}.records.jsonl")
        reps.append(s)
    agg = {k: median_spread([r[k] for r in reps]) for k in KEYS}
    hit = [r["engine"]["prefix_cache_hit_rate"] for r in reps if r.get("engine")]
    agg["prefix_cache_hit_rate"] = median_spread([h for h in hit if h is not None])
    return {"repeats": reps, "aggregate": agg}

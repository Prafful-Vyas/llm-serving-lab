"""Project 05: token metering under a mixed workload for four configurations
(C0 all→14B, C1 all→14B + prefix cache, C2 3B/14B router, C3 router + prefix cache)
at a busy and a quiet arrival rate. Cost views are computed by report.py from these runs.

Engines are (re)started per configuration because prefix caching is a launch flag:
  python 05-cost-per-token/run.py --busy-rate 4 --quiet-rate 0.8 --gpu-usd-per-hour 0.99
"""

import argparse
import asyncio
import json
import sys
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from common import metrics_scrape, results, run_meta, workloads  # noqa: E402
from common.gateway_proc import Gateway, two_model_config  # noqa: E402
from common.loadgen import LoadSpec, run, summarize, write_records  # noqa: E402
from common.server import Server, ServerConfig  # noqa: E402

HERE = Path(__file__).resolve().parent
LAB = HERE.parent
SMALL_T = ("vllm serve {model} --port {port} --gpu-memory-utilization 0.25 --max-model-len 8192 "
           "--enable-prompt-tokens-details {args}")
LARGE_T = ("vllm serve {model} --port {port} --gpu-memory-utilization 0.65 --max-model-len 8192 "
           "--enable-prompt-tokens-details {args}")
CONFIGS = {"C0": ("P0-all-large", False), "C1": ("P0-all-large", True),
           "C2": ("P3-length-task", False), "C3": ("P3-length-task", True)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--small-model", default="Qwen/Qwen2.5-3B-Instruct")
    ap.add_argument("--large-model", default="Qwen/Qwen2.5-14B-Instruct")
    ap.add_argument("--small-template", default=SMALL_T)
    ap.add_argument("--large-template", default=LARGE_T)
    ap.add_argument("--small-port", type=int, default=8001)
    ap.add_argument("--large-port", type=int, default=8002)
    ap.add_argument("--configs", nargs="*", default=list(CONFIGS))
    ap.add_argument("--busy-rate", type=float, required=True, help="~0.7x the knee from project 06 (req/s)")
    ap.add_argument("--quiet-rate", type=float, required=True, help="~0.15x the knee")
    ap.add_argument("--duration-s", type=float, default=1200)
    ap.add_argument("--sat-concurrency", type=int, default=64, help="closed-loop saturation run (capacity cost)")
    ap.add_argument("--gpu-usd-per-hour", type=float, required=True)
    ap.add_argument("--gateway-port", type=int, default=8080)
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--results-dir")
    a = ap.parse_args()
    out_root = Path(a.results_dir or HERE / "results")
    policies = yaml.safe_load((LAB / "04-two-model-routing" / "policies.yaml").read_text())["policies"]
    for name in a.configs:
        policy_name, caching = CONFIGS[name]
        flag = "--enable-prefix-caching" if caching else "--no-enable-prefix-caching"
        small = ServerConfig("small", a.small_model, flag, a.small_port, a.small_template)
        large = ServerConfig("large", a.large_model, flag, a.large_port, a.large_template)
        print(f"== {name}: policy {policy_name}, prefix caching {caching}", flush=True)
        with Server(small, out_root / "logs" / f"{name}_small.log") as s_srv, \
                Server(large, out_root / "logs" / f"{name}_large.log") as l_srv:
            path = HERE / "workloads" / f"mix{'-quick' if a.quick else ''}.jsonl"
            if path.exists():
                items = workloads.load_jsonl(path)
            else:
                items = workloads.mix(workloads.TokenCounter(s_srv.root, a.small_model), n=60 if a.quick else 600)
                if a.quick:
                    for it in items:
                        it["max_tokens"] = 16
                workloads.write_jsonl(items, path)
            pol = policies[policy_name]
            # busy/quiet: open-loop at fixed rates (cost at real utilisation, idle included);
            # saturation: closed loop at high concurrency (capacity cost, where caching/routing savings show)
            for rate_name, rate in (("busy", a.busy_rate), ("quiet", a.quiet_rate), ("saturation", None)):
                tag = f"{name}_{rate_name}"
                log = out_root / "decision_logs" / f"{tag}.jsonl"
                log.parent.mkdir(parents=True, exist_ok=True)
                log.unlink(missing_ok=True)
                cfg = two_model_config(s_srv.root, a.small_model, l_srv.root, a.large_model, rules=pol["rules"],
                                       default=pol["default"], decision_log=str(log), tokenizer_url=s_srv.root)
                with Gateway(cfg, port=a.gateway_port, log_path=out_root / "logs" / f"gateway_{tag}.log") as gw:
                    before = {k: metrics_scrape.snapshot(r) for k, r in (("small", s_srv.root), ("large", l_srv.root))}
                    if rate is None:
                        spec = LoadSpec(url=f"{gw.root}/v1", model="auto", items=items, shuffle=True,
                                        concurrency=a.sat_concurrency, requests=len(items), warmup=2)
                    else:
                        spec = LoadSpec(url=f"{gw.root}/v1", model="auto", items=items, shuffle=True,
                                        schedule=[(a.duration_s, rate)], warmup=2)
                    records, wall = asyncio.run(run(spec))
                    engine = {k: metrics_scrape.delta(before[k], metrics_scrape.snapshot(r))
                              for k, r in (("small", s_srv.root), ("large", l_srv.root))}
                write_records(records, out_root / "records" / f"{tag}.records.jsonl")
                decisions = [json.loads(x) for x in log.read_text(encoding="utf-8").splitlines()]
                per_class = {}
                for d in decisions:
                    c = per_class.setdefault(d["request_class"], {"n": 0, "prompt": 0, "cached": 0, "completion": 0,
                                                                  "small": 0, "large": 0})
                    c["n"] += 1
                    c["prompt"] += d.get("prompt_tokens", 0)
                    c["cached"] += d.get("cached_tokens", 0)
                    c["completion"] += d.get("completion_tokens", 0)
                    if d.get("backend") in ("small", "large"):
                        c[d["backend"]] += 1
                meta = run_meta.collect(l_srv.root, f"{s_srv.cfg.command()} && {l_srv.cfg.command()}",
                                        a.gpu_usd_per_hour, {"config": name, "rate": rate_name})
                results.save("05-cost-per-token", tag, {
                    "meta": meta, "config": name, "policy": policy_name, "prefix_caching": caching, "rate_name": rate_name,
                    "offered_rate": rate, "wall_s": wall, "summary": summarize(records, wall), "engine": engine,
                    "per_class": per_class,
                    "totals": {k: sum(c[k] for c in per_class.values()) for k in ("n", "prompt", "cached", "completion")},
                    "by_backend": {b: {"prompt": sum(d.get("prompt_tokens", 0) for d in decisions if d.get("backend") == b),
                                       "cached": sum(d.get("cached_tokens", 0) for d in decisions if d.get("backend") == b),
                                       "completion": sum(d.get("completion_tokens", 0) for d in decisions if d.get("backend") == b)}
                                   for b in ("small", "large")}}, a.results_dir)
                print(f"   {tag}: {len(records)} req in {wall:.0f}s, tokens {per_class and sum(c['completion'] for c in per_class.values())}",
                      flush=True)


if __name__ == "__main__":
    main()

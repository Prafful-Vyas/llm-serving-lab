"""Project 09: the whole control plane on a realistic mix for hours, against an all-14B baseline.

  R-baseline       : engines without prefix caching, everything → 14B, no escalation (compressed curve)
  R-control-plane  : 3B/14B routing (P3) + prefix caching + metering + failover + capped escalation (E2/E3),
                     with a chaos step (the 3B engine is killed for a few minutes, then restarted)

Traffic is open-loop Poisson following a compressed "day": quiet → ramp → peak (1.3x knee) → decline.
Every minute the gateway and engine /metrics are snapshotted to a timeline file.

  python 09-mini-control-plane/run.py --knee 6 --gpu-usd-per-hour 0.99 --hours 3.5      # add --allow-spend for real Claude
"""

import argparse
import asyncio
import json
import os
import subprocess
import sys
import threading
import time
from pathlib import Path

import httpx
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
PRICE = {"input_per_1m": 4.0, "output_per_1m": 20.0, "cache_read_per_1m": 0.20, "cache_write_per_1m": 5.0}


def day_schedule(total_s: float, knee: float, peak_s: float) -> list[tuple[float, float]]:
    """Fractions of the knee rate over a compressed day; the 1.3x peak lasts peak_s."""
    rest = total_s - peak_s
    shape = [(.10, .15), (.10, .35), (.15, .55), (.15, .70), (None, 1.30), (.20, .70), (.15, .45), (.15, .20)]
    return [(peak_s if f is None else rest * f, round(knee * m, 3)) for f, m in shape]


class Timeline(threading.Thread):
    def __init__(self, path: Path, gateway_root: str, engines: dict, every_s: float):
        super().__init__(daemon=True)
        self.path, self.gw, self.engines, self.every = path, gateway_root, engines, every_s
        self.stop = threading.Event()

    def run(self):
        with open(self.path, "a", encoding="utf-8") as f:
            while not self.stop.wait(self.every):
                row = {"t": time.time()}
                try:
                    row["gateway"] = metrics_scrape.parse(httpx.get(f"{self.gw}/metrics", timeout=5).text)
                except httpx.HTTPError:
                    row["gateway"] = None
                for name, root in self.engines.items():
                    try:
                        row[name] = metrics_scrape.resolve(metrics_scrape.snapshot(root))[0]
                    except Exception:
                        row[name] = None  # engine down (chaos window)
                f.write(json.dumps(row) + "\n")
                f.flush()


def load_mix(a, root, model) -> list[dict]:
    path = HERE / "workloads" / f"mix{'-quick' if a.quick else ''}.jsonl"
    if path.exists():
        return workloads.load_jsonl(path)
    items = workloads.mix(workloads.TokenCounter(root, model), n=80 if a.quick else 1200, seed=31)
    for it in items:
        if it["class"] == "agent":
            it["response_format"], it["stream"] = {"type": "json_object"}, False  # E3 applies to these
        if a.quick:
            it["max_tokens"] = min(it["max_tokens"], 24)
    workloads.write_jsonl(items, path)
    return items


def one_run(a, name: str, caching: bool, policy: dict, escalation: dict | None, schedule, env, chaos: bool) -> dict:
    out = Path(a.results_dir or HERE / "results")
    flag = "--enable-prefix-caching" if caching else "--no-enable-prefix-caching"
    small_cfg = ServerConfig("small", a.small_model, flag, a.small_port, a.small_template)
    large_cfg = ServerConfig("large", a.large_model, flag, a.large_port, a.large_template)
    log = out / "decision_logs" / f"{name}.jsonl"
    timeline = out / "timelines" / f"{name}.jsonl"
    for p in (log, timeline):
        p.parent.mkdir(parents=True, exist_ok=True)
        p.unlink(missing_ok=True)
    small = Server(small_cfg, out / "logs" / f"{name}_small.log").__enter__()
    chaos_events = []
    try:
        with Server(large_cfg, out / "logs" / f"{name}_large.log") as large:
            items = load_mix(a, small.root, a.small_model)
            cfg = two_model_config(small.root, a.small_model, large.root, a.large_model, rules=policy["rules"],
                                   default=policy["default"], decision_log=str(log), escalation=escalation,
                                   tokenizer_url=small.root if caching else None, first_token_timeout_s=a.first_token_timeout)
            with Gateway(cfg, port=a.gateway_port, log_path=out / "logs" / f"gateway_{name}.log", env=env) as gw:
                engines = {"small": small.root, "large": large.root}
                before = {k: metrics_scrape.snapshot(v) for k, v in engines.items()}
                tl = Timeline(timeline, gw.root, engines, 10 if a.quick else 60)
                tl.start()

                def chaos_step():
                    nonlocal small
                    time.sleep(a.chaos_at_s)
                    chaos_events.append({"event": "kill_small", "t": time.time()})
                    small.__exit__()
                    time.sleep(a.chaos_duration_s)
                    chaos_events.append({"event": "restart_small", "t": time.time()})
                    small = Server(small_cfg, out / "logs" / f"{name}_small_restart.log").__enter__()
                    chaos_events.append({"event": "small_ready", "t": time.time()})
                th = threading.Thread(target=chaos_step, daemon=True) if chaos else None
                if th:
                    th.start()
                t_start = time.time()
                spec = LoadSpec(url=f"{gw.root}/v1", model="auto", items=items, shuffle=True, warmup=0,  # ledgers must reconcile
                                schedule=schedule, timeout_s=300)
                records, wall = asyncio.run(run(spec))
                if th:
                    th.join()
                tl.stop.set()
                tl.join()
                engine = {k: metrics_scrape.delta(before[k], metrics_scrape.snapshot(v))
                          for k, v in (("small", small.root), ("large", large.root))}
                gw_metrics = metrics_scrape.parse(gw.metrics_text())
                esc_state = gw.admin("/admin/escalation")
    finally:
        small.__exit__()
    write_records(records, out / "records" / f"{name}.records.jsonl")
    return {"workload": str(HERE / "workloads" / f"mix{'-quick' if a.quick else ''}.jsonl"), "wall_s": wall, "t_start": t_start, "summary": summarize(records, wall), "engine": engine,
            "gateway_metrics": {k: v for k, v in gw_metrics.items() if k.startswith("llmgw_")},
            "escalation_state": esc_state, "chaos": chaos_events, "schedule": schedule,
            "decision_log": str(log), "timeline": str(timeline),
            "records": str(out / "records" / f"{name}.records.jsonl")}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--small-model", default="Qwen/Qwen2.5-3B-Instruct")
    ap.add_argument("--large-model", default="Qwen/Qwen2.5-14B-Instruct")
    ap.add_argument("--small-template", default=SMALL_T)
    ap.add_argument("--large-template", default=LARGE_T)
    ap.add_argument("--small-port", type=int, default=8001)
    ap.add_argument("--large-port", type=int, default=8002)
    ap.add_argument("--gateway-port", type=int, default=8080)
    ap.add_argument("--knee", type=float, required=True, help="req/s from project 06")
    ap.add_argument("--hours", type=float, default=3.5)
    ap.add_argument("--baseline-hours", type=float, default=1.0)
    ap.add_argument("--peak-min", type=float, default=10)
    ap.add_argument("--chaos-at-s", type=float, help="default: 2 h into the control-plane run")
    ap.add_argument("--chaos-duration-s", type=float, default=300)
    ap.add_argument("--first-token-timeout", type=float, default=10)
    ap.add_argument("--runs", nargs="*", default=["baseline", "control-plane"])
    ap.add_argument("--allow-spend", action="store_true")
    ap.add_argument("--gpu-usd-per-hour", type=float, required=True)
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--results-dir")
    a = ap.parse_args()
    if a.chaos_at_s is None:
        a.chaos_at_s = 40 if a.quick else 7200
    out = Path(a.results_dir or HERE / "results")
    out.mkdir(parents=True, exist_ok=True)
    policies = yaml.safe_load((LAB / "04-two-model-routing" / "policies.yaml").read_text())["policies"]
    env = {"GATEWAY_ADMIN_KEY": "lab-admin-" + os.urandom(4).hex()}
    mock = None
    if a.allow_spend:
        if not os.getenv("ANTHROPIC_API_KEY"):
            sys.exit("--allow-spend needs ANTHROPIC_API_KEY")
        api = "anthropic"
    else:
        mock = subprocess.Popen([sys.executable, "-m", "common.mock_anthropic", "--port", "9100"], cwd=LAB,
                                stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        env.update(ANTHROPIC_BASE_URL="http://127.0.0.1:9100", ANTHROPIC_API_KEY="mock-key")
        api = "mock (plumbing check only)"
    escalation = {"enabled": True, "model": "claude-opus-5-5", "effort": "low", "price": PRICE,
                  "budget_db": str(LAB / "08-hybrid-escalation" / "results" / "escalation-budget.sqlite")
                  if a.allow_spend else str(out / "mock-budget.sqlite"),
                  "caps": {"max_tokens": 1024, "max_input_tokens": 8000, "daily_usd": 1.0, "total_usd": 4.90},
                  "triggers": {"quality_header": None, "local_failure": True, "validation": True}}
    Path(escalation["budget_db"]).parent.mkdir(parents=True, exist_ok=True)
    try:
        meta = run_meta.collect(None, None, a.gpu_usd_per_hour, {"api": api, "knee": a.knee})
        scale = 1 / 60 if a.quick else 1  # quick: hours become minutes
        if "baseline" in a.runs:
            sched = day_schedule(a.baseline_hours * 3600 * scale, a.knee, a.peak_min * 60 * scale)
            res = one_run(a, "baseline", False, policies["P0-all-large"], None, sched, env, chaos=False)
            results.save("09-mini-control-plane", "baseline", {"meta": meta, "run": "baseline", **res}, a.results_dir)
            print(f"== baseline: {res['summary']['requests']} requests, TTFT p95 {res['summary']['ttft_p95_ms']} ms", flush=True)
        if "control-plane" in a.runs:
            sched = day_schedule(a.hours * 3600 * scale, a.knee, a.peak_min * 60 * scale)
            res = one_run(a, "control-plane", True, policies["P3-length-task"], escalation, sched, env, chaos=True)
            results.save("09-mini-control-plane", "control-plane", {"meta": meta, "run": "control-plane", **res},
                         a.results_dir)
            print(f"== control-plane: {res['summary']['requests']} requests, TTFT p95 {res['summary']['ttft_p95_ms']} ms, "
                  f"chaos {[e['event'] for e in res['chaos']]}", flush=True)
    finally:
        if mock:
            mock.terminate()


if __name__ == "__main__":
    main()

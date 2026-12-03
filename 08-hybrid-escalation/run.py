"""Project 08: escalation from the self-hosted models to Claude, capped and switchable.

experiments
  compare : hard requests (math + code) served locally vs escalated (E1 header): latency, $/request, quality
  triggers: mixed open-loop traffic with E1 on a share of hard requests, E2/E3 enabled; escalation rate per trigger
  cap     : 50 concurrent escalations against a $0.10 cap (fresh ledger) — spend must stop at the cap
  kill    : steady E1 traffic, kill switch flipped mid-run — escalations must stop at once

Spending real money needs --allow-spend and ANTHROPIC_API_KEY; every run shares one persistent
ledger (results/escalation-budget.sqlite) capped at $4.90, plus $0.10 for the cap test = $5 total.
Without --allow-spend the Anthropic SDK is pointed at common.mock_anthropic (plumbing check only).

  python 08-hybrid-escalation/run.py --small-url http://127.0.0.1:8001 --small-model Qwen/Qwen2.5-3B-Instruct \
      --large-url http://127.0.0.1:8002 --large-model Qwen/Qwen2.5-14B-Instruct --allow-spend
"""

import argparse
import asyncio
import json
import os
import random
import subprocess
import sys
import threading
import time
from pathlib import Path

import httpx
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from common import quality, results, run_meta, workloads  # noqa: E402
from common.gateway_proc import Gateway, two_model_config  # noqa: E402
from common.loadgen import LoadSpec, run, summarize  # noqa: E402
from common.stats import bootstrap_ci, pct  # noqa: E402

HERE = Path(__file__).resolve().parent
LAB = HERE.parent
# Claude Opus 5.5 list prices (Anthropic API reference, cached 2026-11-03) — re-check before a paid run.
PRICE = {"input_per_1m": 4.0, "output_per_1m": 20.0, "cache_read_per_1m": 0.20, "cache_write_per_1m": 5.0}


def escalation_cfg(a, db: Path, **caps) -> dict:
    return {"enabled": True, "model": a.claude_model, "effort": a.effort, "price": PRICE, "budget_db": str(db),
            "caps": {"max_tokens": 1024, "max_input_tokens": 8000, "daily_usd": 4.90, "total_usd": 4.90,
                     "daily_requests": 2000, **caps},
            "triggers": {"quality_header": "x-quality=max", "local_failure": True, "validation": True}}


def decisions(path: Path) -> list[dict]:
    return [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines()] if path.exists() else []


def graded_summary(rows: list[dict], decs: list[dict]) -> dict:
    ok = [r for r in rows if r["ok"]]
    by_cls = {}
    for r in rows:
        if r["correct"] is not None:
            by_cls.setdefault(r["class"], []).append(bool(r["correct"]))
    return {"n": len(rows), "errors": len(rows) - len(ok),
            "ttft_p50_ms": round(pct([r["ttft"] for r in ok], .5) * 1000, 1),
            "ttft_p95_ms": round(pct([r["ttft"] for r in ok], .95) * 1000, 1),
            "e2e_p50_s": round(pct([r["e2e"] for r in ok], .5), 3), "e2e_p95_s": round(pct([r["e2e"] for r in ok], .95), 3),
            "quality": {c: dict(zip(("accuracy", "ci_low", "ci_high"), bootstrap_ci(v)), n=len(v)) for c, v in by_cls.items()},
            "api_usd": round(sum(d.get("cost_usd", 0) for d in decs if d.get("backend") == "escalation"), 6),
            "escalated": sum(1 for d in decs if (d.get("escalation") or "").endswith(":ok")),
            "escalation_outcomes": {k: sum(d.get("escalation") == k for d in decs) for k in {d.get("escalation") for d in decs} if k}}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--small-url", required=True)
    ap.add_argument("--small-model", required=True)
    ap.add_argument("--large-url", required=True)
    ap.add_argument("--large-model", required=True)
    ap.add_argument("--experiments", nargs="*", default=["compare", "triggers", "cap", "kill"])
    ap.add_argument("--claude-model", default="claude-opus-5-5")
    ap.add_argument("--effort", default="low")
    ap.add_argument("--allow-spend", action="store_true", help="call the real Anthropic API (needs ANTHROPIC_API_KEY)")
    ap.add_argument("--e1-share", type=float, default=0.1, help="share of hard requests sent with x-quality: max")
    ap.add_argument("--rate", type=float, default=2.0)
    ap.add_argument("--duration-s", type=float, default=1800)
    ap.add_argument("--gpu-usd-per-hour", type=float)
    ap.add_argument("--gateway-port", type=int, default=8080)
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--results-dir")
    a = ap.parse_args()
    out_root = Path(a.results_dir or HERE / "results")
    out_root.mkdir(parents=True, exist_ok=True)
    env = {"GATEWAY_ADMIN_KEY": "lab-admin-" + os.urandom(4).hex()}
    mock_proc = None
    if a.allow_spend:
        if not os.getenv("ANTHROPIC_API_KEY"):
            sys.exit("--allow-spend needs ANTHROPIC_API_KEY in the environment")
        api_kind = "anthropic"
    else:
        mock_proc = subprocess.Popen([sys.executable, "-m", "common.mock_anthropic", "--port", "9100"], cwd=LAB,
                                     stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        for _ in range(60):
            try:
                httpx.post("http://127.0.0.1:9100/v1/messages", json={}, timeout=1)
                break
            except httpx.HTTPError:
                time.sleep(0.3)
        env.update(ANTHROPIC_BASE_URL="http://127.0.0.1:9100", ANTHROPIC_API_KEY="mock-key")
        api_kind = "mock (plumbing check only)"
    policy = yaml.safe_load((LAB / "04-two-model-routing" / "policies.yaml").read_text())["policies"]["P3-length-task"]
    counter = workloads.TokenCounter(a.small_url, a.small_model)
    mix = workloads.mix(counter, n=60 if a.quick else 600, seed=21)
    hard = [it for it in mix if it["class"] in ("math", "code")][: 6 if a.quick else 100]
    for it in mix:
        if it["class"] == "agent":  # exercises E3: the local answer must be valid JSON (non-streamed)
            it["response_format"] = {"type": "json_object"}
            it["stream"] = False
    if a.quick:
        for it in mix + hard:
            it["max_tokens"] = min(it.get("max_tokens", 64), 32)
    meta = run_meta.collect(a.large_url, None, a.gpu_usd_per_hour, {"api": api_kind, "claude_model": a.claude_model,
                                                                    "effort": a.effort, "price": PRICE})
    ledger = out_root / "escalation-budget.sqlite"

    def gw(name, esc, **kw):
        log = out_root / "decision_logs" / f"{name}.jsonl"
        log.parent.mkdir(parents=True, exist_ok=True)
        log.unlink(missing_ok=True)
        cfg = two_model_config(a.small_url, a.small_model, a.large_url, a.large_model, rules=policy["rules"],
                               default=policy["default"], decision_log=str(log), escalation=esc, **kw)
        return Gateway(cfg, port=a.gateway_port, log_path=out_root / "logs" / f"gateway_{name}.log", env=env), log

    try:
        if "compare" in a.experiments:
            out = {}
            for label, headers in (("local", {}), ("escalated", {"x-quality": "max"})):
                g, log = gw(f"compare-{label}", escalation_cfg(a, ledger))
                with g as gwy:
                    rows = quality.run_graded(f"{gwy.root}/v1", "large", hard, concurrency=4, headers=headers)
                out[label] = graded_summary(rows, decisions(log))
                print(f"== compare/{label}: {json.dumps({k: out[label][k] for k in ('ttft_p95_ms', 'e2e_p95_s', 'api_usd', 'escalated')})}",
                      flush=True)
            results.save("08-hybrid-escalation", "compare", {"meta": meta, **out}, a.results_dir)

        if "triggers" in a.experiments:
            rng = random.Random(5)
            for it in mix:
                if it["class"] in ("math", "code") and rng.random() < a.e1_share:
                    it["headers"] = {"x-quality": "max"}
            g, log = gw("triggers", escalation_cfg(a, ledger))
            with g as gwy:
                spec = LoadSpec(url=f"{gwy.root}/v1", model="auto", items=mix, shuffle=True, warmup=0,
                                schedule=[(30 if a.quick else a.duration_s, a.rate)])
                records, wall = asyncio.run(run(spec))
                state = gwy.admin("/admin/escalation")
            decs = decisions(log)
            by_trigger = {}
            for d in decs:
                if d.get("escalation"):
                    trig, outcome = d["escalation"].split(":", 1)
                    by_trigger.setdefault(trig, {}).setdefault(outcome, 0)
                    by_trigger[trig][outcome] += 1
            spend = sum(d.get("cost_usd", 0) for d in decs if d.get("backend") == "escalation")
            res = {"meta": meta, "summary": summarize(records, wall), "requests": len(decs), "by_trigger": by_trigger,
                   "escalation_rate": round(sum(1 for d in decs if (d.get("escalation") or "").endswith(":ok")) / max(len(decs), 1), 4),
                   "api_usd": round(spend, 6), "usd_per_1k_requests": round(spend / max(len(decs), 1) * 1000, 4),
                   "ledger": state.get("budget")}
            results.save("08-hybrid-escalation", "triggers", res, a.results_dir)
            print(f"== triggers: {by_trigger}, ${res['api_usd']}", flush=True)

        if "cap" in a.experiments:
            cap_db = out_root / f"cap-test-{int(time.time())}.sqlite"
            cap = 0.02 if a.quick and not a.allow_spend else 0.10  # quick: ~1/3 of the 50 fit (worst case ~0.0012 each)
            g, log = gw("cap", escalation_cfg(a, cap_db, daily_usd=cap, total_usd=cap))
            items = [dict(hard[i % len(hard)], headers={"x-quality": "max"}) for i in range(50)]
            with g as gwy:
                spec = LoadSpec(url=f"{gwy.root}/v1", model="large", items=items, concurrency=50, requests=50, warmup=0)
                records, wall = asyncio.run(run(spec))
                state = gwy.admin("/admin/escalation")
            decs = decisions(log)
            res = {"meta": meta, "cap_usd": cap, "requests": len(records),
                   "escalated": sum(1 for d in decs if (d.get("escalation") or "").endswith(":ok")),
                   "blocked": sum(1 for d in decs if "cap" in (d.get("escalation") or "")),
                   "settled_usd": state["budget"]["total_usd"], "errors": sum(not r["ok"] for r in records),
                   "overshoot": state["budget"]["total_usd"] > cap}
            results.save("08-hybrid-escalation", "cap", res, a.results_dir)
            print(f"== cap: { {k: v for k, v in res.items() if k != 'meta'} }", flush=True)

        if "kill" in a.experiments:
            g, log = gw("kill", escalation_cfg(a, ledger))
            items = [dict(it, headers={"x-quality": "max"}) for it in hard]
            run_s = 20 if a.quick else 120
            with g as gwy:
                toggle = {}

                def flip():
                    time.sleep(run_s / 2)
                    toggle["t"] = time.time()
                    toggle["resp"] = gwy.admin("/admin/escalation", {"enabled": False})
                th = threading.Thread(target=flip)
                th.start()
                spec = LoadSpec(url=f"{gwy.root}/v1", model="large", items=items, warmup=0,
                                schedule=[(run_s, 1.0 if a.quick else 0.5)])
                asyncio.run(run(spec))
                th.join()
            decs = decisions(log)
            after = [d for d in decs if d["t"] > toggle["t"] + 0.5]  # requests that arrived after the switch
            res = {"meta": meta, "toggle_response": toggle["resp"], "requests_after_toggle": len(after),
                   "escalated_after_toggle": sum(1 for d in after if (d.get("escalation") or "").endswith(":ok")),
                   "escalated_before_toggle": sum(1 for d in decs if d["t"] <= toggle["t"]
                                                  and (d.get("escalation") or "").endswith(":ok"))}
            results.save("08-hybrid-escalation", "kill", res, a.results_dir)
            print(f"== kill: { {k: v for k, v in res.items() if k != 'meta'} }", flush=True)
    finally:
        if mock_proc:
            mock_proc.terminate()


if __name__ == "__main__":
    main()

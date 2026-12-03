"""Project 04: two models behind the gateway, routing policies compared on one graded workload.

  bash 04-two-model-routing/serve.sh            # 3B on :8001, 14B on :8002
  python 04-two-model-routing/run.py --small-url http://127.0.0.1:8001 --small-model Qwen/Qwen2.5-3B-Instruct \
      --large-url http://127.0.0.1:8002 --large-model Qwen/Qwen2.5-14B-Instruct

experiments: policies (P0–P3) · fallback under load · P2 threshold sweep
"""

import argparse
import asyncio
import json
import sys
import threading
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from common import quality, results, run_meta, workloads  # noqa: E402
from common.gateway_proc import Gateway, two_model_config  # noqa: E402
from common.loadgen import LoadSpec, run, summarize  # noqa: E402
from common.stats import bootstrap_ci, pct  # noqa: E402

HERE = Path(__file__).resolve().parent


def mix_items(a) -> list[dict]:
    path = HERE / "workloads" / f"mix{'-quick' if a.quick else ''}.jsonl"
    if path.exists():
        return workloads.load_jsonl(path)
    counter = workloads.TokenCounter(a.small_url, a.small_model)
    shares = {"chat": .50, "math": .25, "code": .15, "long": .10}  # the design's policy-comparison mix
    items = workloads.mix(counter, n=40 if a.quick else 600, shares=shares)
    if a.quick:  # plumbing check only: keep generations short
        for it in items:
            it["max_tokens"] = 16
    workloads.write_jsonl(items, path)
    return items


def evaluate(a, name: str, policy: dict, items: list[dict], out_root: Path, *, first_token_timeout_s: float = 30,
             background: tuple | None = None) -> dict:
    log = out_root / "decision_logs" / f"{name}.jsonl"
    log.parent.mkdir(parents=True, exist_ok=True)
    log.unlink(missing_ok=True)
    cfg = two_model_config(a.small_url, a.small_model, a.large_url, a.large_model, rules=policy["rules"],
                           default=policy["default"], decision_log=str(log), first_token_timeout_s=first_token_timeout_s,
                           tokenizer_url=a.small_url)
    with Gateway(cfg, port=a.gateway_port, log_path=out_root / "logs" / f"gateway_{name}.log") as gw:
        stop = threading.Event()
        t = None
        if background:  # flood one engine directly to slow it down (fallback experiment)
            url, model, conc = background
            flood = workloads.synthetic(workloads.TokenCounter(), 512, 64, max_tokens=256)

            def bg():
                while not stop.is_set():
                    asyncio.run(run(LoadSpec(url=f"{url}/v1", model=model, items=flood, concurrency=conc,
                                             requests=conc * 2, warmup=0)))
            t = threading.Thread(target=bg, daemon=True)
            t.start()
        try:
            rows = quality.run_graded(f"{gw.root}/v1", "auto", items, concurrency=a.concurrency)
        finally:
            stop.set()
            if t:
                t.join()  # let the flood drain so it cannot leak into the next experiment
    decisions = [json.loads(line) for line in log.read_text(encoding="utf-8").splitlines()] if log.exists() else []
    ok = [r for r in rows if r["ok"]]
    by_cls = {}
    for r in rows:
        if r["correct"] is not None:
            by_cls.setdefault(r["class"], []).append(bool(r["correct"]))
    quality_by_class = {c: dict(zip(("accuracy", "ci_low", "ci_high"), bootstrap_ci(v)), n=len(v)) for c, v in by_cls.items()}
    share = {}
    for d in decisions:
        share[d.get("backend") or "none"] = share.get(d.get("backend") or "none", 0) + 1
    fallbacks = sum(len(d.get("attempts", [])) > 1 for d in decisions)
    return {
        "policy": policy, "n": len(rows), "errors": len(rows) - len(ok),
        "ttft_p50_ms": round(pct([r["ttft"] for r in ok], .5) * 1000, 1),
        "ttft_p95_ms": round(pct([r["ttft"] for r in ok], .95) * 1000, 1),
        "e2e_p95_s": round(pct([r["e2e"] for r in ok], .95), 3),
        "served_by": share, "route_reasons": {k: sum(d.get("route_reason") == k for d in decisions)
                                              for k in {d.get("route_reason") for d in decisions}},
        "fallback_share": round(fallbacks / len(decisions), 4) if decisions else None,
        "quality": quality_by_class,
        "tokens": {"prompt": sum(d.get("prompt_tokens", 0) for d in decisions),
                   "completion": sum(d.get("completion_tokens", 0) for d in decisions)},
        "misroutes_sample": [{"id": r["id"], "class": r["class"], "backend": r["backend"], "reason": r["route_reason"]}
                             for r in rows if r["correct"] is False and r["backend"] == "small"][:10],
        "rows": [{k: r[k] for k in ("id", "class", "ok", "correct", "backend", "route_reason", "ttft", "e2e")} for r in rows],
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--small-url", required=True)
    ap.add_argument("--small-model", required=True)
    ap.add_argument("--large-url", required=True)
    ap.add_argument("--large-model", required=True)
    ap.add_argument("--experiments", nargs="*", default=["policies", "fallback", "sweep"])
    ap.add_argument("--concurrency", type=int, default=8)
    ap.add_argument("--gateway-port", type=int, default=8080)
    ap.add_argument("--gpu-usd-per-hour", type=float)
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--results-dir")
    a = ap.parse_args()
    cfg = yaml.safe_load((HERE / "policies.yaml").read_text())
    out_root = Path(a.results_dir or HERE / "results")
    items = mix_items(a)
    meta = run_meta.collect(a.large_url, None, a.gpu_usd_per_hour,
                            {"small": run_meta.server_info(a.small_url), "large": run_meta.server_info(a.large_url)})

    def save(name, res):
        results.save("04-two-model-routing", name, {"meta": meta, "experiment": name.split("_")[0], **res}, a.results_dir)
        q = {c: round(v["accuracy"], 3) for c, v in res["quality"].items()}
        print(f"== {name}: TTFT p95 {res['ttft_p95_ms']} ms, served {res['served_by']}, "
              f"fallbacks {res['fallback_share']}, quality {q}", flush=True)

    if "policies" in a.experiments:
        for name, pol in cfg["policies"].items():
            save(f"policy_{name}", evaluate(a, name, pol, items, out_root))
    if "fallback" in a.experiments:
        pol = cfg["policies"]["P3-length-task"]
        for label, timeout in (("no-fallback", 600), ("fallback", 2.0 if not a.quick else 0.5)):
            save(f"fallback_{label}", evaluate(a, f"fallback-{label}", pol, items, out_root, first_token_timeout_s=timeout,
                                               background=(a.small_url, a.small_model, 8 if a.quick else 96)))
    if "sweep" in a.experiments:
        for n in cfg["sweep_thresholds"]:
            pol = {"default": "small", "rules": [{"when": {"min_prompt_tokens": n}, "model": "large", "reason": "long_prompt"}]}
            save(f"sweep_{n}", evaluate(a, f"sweep-{n}", pol, items, out_root))


if __name__ == "__main__":
    main()

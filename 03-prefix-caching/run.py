"""Project 03: automatic prefix caching off (A) vs on (B) across workloads W1–W6.

Hit rates come from the engine's own counters (delta of /metrics around each run); per-request
cached tokens come from usage.prompt_tokens_details (vLLM needs --enable-prompt-tokens-details).

  python 03-prefix-caching/run.py --model Qwen/Qwen2.5-14B-Instruct --gpu-usd-per-hour 0.99
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from common import results, run_meta, workloads  # noqa: E402
from common.experiment import run_point  # noqa: E402
from common.server import Server, ServerConfig  # noqa: E402

HERE = Path(__file__).resolve().parent
COMMON = "--max-model-len 16384 --gpu-memory-utilization 0.90 --enable-prompt-tokens-details"
CONFIGS = {"A-off": f"{COMMON} --no-enable-prefix-caching", "B-on": f"{COMMON} --enable-prefix-caching"}


def salted(tag: str):
    """Prefixes every item's first message with a per-run marker. Each measured pass starts with a cold
    cache (an earlier pass of the same prompts would otherwise be served from the prefix cache), while the
    sharing pattern inside the pass is unchanged."""
    def transform(items: list[dict], rep: int) -> list[dict]:
        out = []
        for it in items:
            msgs = [dict(m) for m in it["messages"]]
            msgs[0]["content"] = f"[run {tag}-r{rep}] " + msgs[0]["content"]
            out.append({**it, "messages": msgs})
        return out
    return transform


def build(name: str, counter, quick: bool) -> list[dict]:
    if quick:
        small = {"w1-shared-system": lambda: workloads.shared_system(counter, prefix_tokens=400, n=16, max_tokens=8),
                 "w2-multiturn": lambda: workloads.multiturn(counter, conversations=3, turns=4, turn_tokens=60, max_tokens=8),
                 "w3-rag": lambda: workloads.rag(counter, doc_sets=3, doc_tokens=500, questions=5, max_tokens=8),
                 "w4-unique-prefix": lambda: workloads.unique_prefix(counter, prefix_tokens=400, n=16, max_tokens=8),
                 "w5-shared-fraction": lambda: workloads.shared_fraction(counter, total_tokens=600, fractions=(0, .5, .95),
                                                                         per=4, max_tokens=8),
                 "w6-eviction": lambda: workloads.rag(counter, doc_sets=12, doc_tokens=500, questions=2, max_tokens=8,
                                                      cls="w6-eviction")}
        return small[name]()
    return workloads.BUILDERS[name](counter)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--template", default="vllm serve {model} --port {port} {args}")
    ap.add_argument("--configs", nargs="*", default=list(CONFIGS))
    ap.add_argument("--workloads", nargs="*", default=["w1-shared-system", "w2-multiturn", "w3-rag",
                                                        "w4-unique-prefix", "w5-shared-fraction", "w6-eviction"])
    ap.add_argument("--gpu-usd-per-hour", type=float)
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--results-dir")
    a = ap.parse_args()
    out_root = Path(a.results_dir or HERE / "results")
    for cfg_name in a.configs:
        sc = ServerConfig(name=f"pc-{cfg_name}", model=a.model, port=a.port, args=CONFIGS[cfg_name], template=a.template)
        print(f"== {cfg_name}: {sc.command()}", flush=True)
        with Server(sc, out_root / "logs" / f"{cfg_name}.log") as srv:
            counter = workloads.TokenCounter(srv.root, a.model)
            meta = run_meta.collect(srv.root, sc.command(), a.gpu_usd_per_hour, {"config": cfg_name})
            meta["startup"] = srv.startup_facts()
            for wl in a.workloads:
                path = HERE / "workloads" / f"{wl}{'-quick' if a.quick else ''}.jsonl"
                items = workloads.load_jsonl(path) if path.exists() else build(wl, counter, a.quick)
                workloads.write_jsonl(items, path)
                concs = [1, 8] + ([32] if wl == "w1-shared-system" and not a.quick else [])
                for c in concs:
                    # W2/W3/W6 are order-sensitive (history and eviction), so every item runs once, in order.
                    res = run_point(srv.root, a.model, items, concurrency=c, requests=len(items),
                                    repeats=1 if a.quick else 3, warmup=0, records_dir=out_root / "records",
                                    tag=f"{cfg_name}_{wl}_c{c}", item_transform=salted(f"{wl}-c{c}"))
                    per_class = {}
                    for rep in [0]:
                        recs = workloads.load_jsonl(out_root / "records" / f"{cfg_name}_{wl}_c{c}.r{rep}.records.jsonl")
                        for r in recs:
                            pc = per_class.setdefault(r["class"], {"prompt": 0, "cached": 0, "ttft": []})
                            pc["prompt"] += r.get("prompt_tokens") or 0
                            pc["cached"] += r.get("cached_tokens") or 0
                            if r.get("ttft") is not None:
                                pc["ttft"].append(r["ttft"])
                    res["per_class"] = {k: {"cached_share": round(v["cached"] / v["prompt"], 4) if v["prompt"] else None,
                                            "ttft_p50_ms": round(sorted(v["ttft"])[len(v["ttft"]) // 2] * 1000, 1)
                                            if v["ttft"] else None, "n": len(v["ttft"])}
                                        for k, v in per_class.items()}
                    results.save("03-prefix-caching", f"{cfg_name}_{wl}_c{c}",
                                 {"meta": meta, "config": cfg_name, "workload": wl, "concurrency": c, **res},
                                 a.results_dir)
                    ag = res["aggregate"]
                    print(f"   {wl} c={c}: TTFT p50 {ag['ttft_p50_ms']['median']} ms, hit rate "
                          f"{ag['prefix_cache_hit_rate']['median']}", flush=True)


if __name__ == "__main__":
    main()

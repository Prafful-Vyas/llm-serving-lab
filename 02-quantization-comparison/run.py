"""Project 02: same model, several precisions — memory, speed and graded quality.

Launches each variant from variants.yaml in turn (one server at a time), then:
  speed   : concurrency 1/16/64, input 512, output 256 (ignore_eos)
  quality : GSM8K 200, JSON-schema 50, needle 4k/8k 20 (greedy); raw outputs saved for agreement
  optional: lm-evaluation-harness tasks against the same endpoint (--lm-eval-tasks)

  python 02-quantization-comparison/run.py --gpu-usd-per-hour 0.99
  python 02-quantization-comparison/run.py --only fp8 awq-int4
"""

import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from common import quality, results, run_meta, workloads  # noqa: E402
from common.experiment import run_point  # noqa: E402
from common.server import Server, ServerConfig  # noqa: E402
from common.stats import bootstrap_ci  # noqa: E402

HERE = Path(__file__).resolve().parent


def quality_sets(counter, quick: bool) -> dict[str, list[dict]]:
    if quick:
        return {"gsm8k": quality.gsm8k_items(8), "json": quality.json_items(5),
                "needle": quality.needle_items(counter, lengths=(400,), per=2)}
    return {"gsm8k": quality.gsm8k_items(200), "json": quality.json_items(50),
            "needle": quality.needle_items(counter, lengths=(4000, 8000), per=10)}


def lm_eval(root: str, model: str, tasks: str, out: Path, limit: int | None) -> dict | None:
    if not shutil.which("lm_eval"):
        print("lm_eval not installed; skipping (pip install lm-eval)")
        return None
    cmd = ["lm_eval", "--model", "local-chat-completions", "--tasks", tasks, "--apply_chat_template",
           "--model_args", f"model={model},base_url={root}/v1/chat/completions,num_concurrent=8,max_retries=3",
           "--output_path", str(out)] + (["--limit", str(limit)] if limit else [])
    subprocess.run(cmd, check=True)
    files = sorted(out.rglob("results*.json"))
    return json.loads(files[-1].read_text())["results"] if files else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(HERE / "variants.yaml"))
    ap.add_argument("--only", nargs="*")
    ap.add_argument("--model", help="override every variant's checkpoint (CI runs the flow on a small CPU model)")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--template", help="override the launch template (e.g. docker for CPU smoke tests)")
    ap.add_argument("--gpu-usd-per-hour", type=float)
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--lm-eval-tasks", help="e.g. mmlu_flan_n_shot_generative (generative tasks only via chat API)")
    ap.add_argument("--lm-eval-limit", type=int)
    ap.add_argument("--results-dir")
    a = ap.parse_args()
    cfg = yaml.safe_load(Path(a.config).read_text())
    out_root = Path(a.results_dir or HERE / "results")
    for v in cfg["variants"]:
        if a.only and v["name"] not in a.only:
            continue
        if a.model:
            v = {**v, "model": a.model}
        sc = ServerConfig(name=f"q-{v['name']}", model=v["model"], port=a.port,
                          args=f"{cfg.get('common_args', '')} {v['args']}".strip(),
                          template=a.template or cfg["template"])
        print(f"== {v['name']}: {sc.command()}", flush=True)
        with Server(sc, out_root / "logs" / f"{v['name']}.log") as srv:
            root = srv.root
            counter = workloads.TokenCounter(root, v["model"])
            meta = run_meta.collect(root, sc.command(), a.gpu_usd_per_hour, {"variant": v["name"]})
            meta["startup"] = srv.startup_facts()
            n_in, n_out = (128, 32) if a.quick else (512, 256)
            speed = {}
            for c in ([1, 4] if a.quick else [1, 16, 64]):
                n_req = max(16 if a.quick else 64, 4 * c)
                items = workloads.synthetic(counter, n_in, n_req, seed=7)
                speed[str(c)] = run_point(root, v["model"], items, concurrency=c, requests=n_req,
                                          repeats=1 if a.quick else 3, max_tokens=n_out, ignore_eos=True,
                                          records_dir=out_root / "records", tag=f"{v['name']}_c{c}")
            qual = {}
            for set_name, items in quality_sets(counter, a.quick).items():
                rows = quality.run_graded(f"{root}/v1", v["model"], items)
                acc, lo, hi = bootstrap_ci([bool(r["correct"]) for r in rows])
                qual[set_name] = {"accuracy": acc, "ci95": [lo, hi], "n": len(rows), "rows": rows}
                print(f"   {set_name}: {acc:.3f} [{lo:.3f}, {hi:.3f}]", flush=True)
            harness = lm_eval(root, v["model"], a.lm_eval_tasks, out_root / "lm_eval" / v["name"],
                              a.lm_eval_limit) if a.lm_eval_tasks else None
        results.save("02-quantization-comparison", v["name"],
                     {"meta": meta, "variant": v, "speed": speed, "quality": qual, "lm_eval": harness},
                     a.results_dir)


if __name__ == "__main__":
    main()

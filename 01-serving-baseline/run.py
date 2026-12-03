"""Project 01: TTFT and throughput vs concurrency, input length and output length.

Start the server first (see configs/), then:
  python 01-serving-baseline/run.py --root http://127.0.0.1:8000 --model Qwen/Qwen2.5-14B-Instruct \
      --label 14B-bf16 --server-cmd "$(cat 01-serving-baseline/configs/14b.sh)" --gpu-usd-per-hour 0.99
  python 01-serving-baseline/report.py
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from common import results, run_meta, workloads  # noqa: E402
from common.experiment import run_point  # noqa: E402
from common.server import parse_startup_log  # noqa: E402

HERE = Path(__file__).resolve().parent
FULL = {"concurrency": [1, 2, 4, 8, 16, 32, 64, 128], "context": [128, 512, 2048, 4096, 8192, 16384],
        "output": [64, 256, 1024], "repeats": 3}
QUICK = {"concurrency": [1, 4], "context": [128, 512], "output": [16, 64], "repeats": 1}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True, help="server root, e.g. http://127.0.0.1:8000")
    ap.add_argument("--model", required=True)
    ap.add_argument("--label", required=True, help="e.g. 14B-bf16 (used in charts)")
    ap.add_argument("--server-cmd", help="exact launch command, stored with results")
    ap.add_argument("--server-log", help="engine startup log, to record KV capacity and weight memory")
    ap.add_argument("--gpu-usd-per-hour", type=float)
    ap.add_argument("--quick", action="store_true", help="tiny matrix for CPU/CI smoke tests")
    ap.add_argument("--only", choices=["concurrency", "context", "output"])
    ap.add_argument("--results-dir")
    a = ap.parse_args()
    m = QUICK if a.quick else FULL
    counter = workloads.TokenCounter(a.root, a.model)
    meta = run_meta.collect(a.root, a.server_cmd, a.gpu_usd_per_hour, {"label": a.label})
    if a.server_log:
        meta["startup"] = parse_startup_log(Path(a.server_log).read_text(encoding="utf-8", errors="replace"))
    out_tok = 16 if a.quick else 256
    in_default = 128 if a.quick else 512

    def items(n_in, count):
        path = HERE / "workloads" / f"{a.model.replace('/', '_')}_in{n_in}.jsonl"
        if path.exists() and len(workloads.load_jsonl(path)) >= count:
            return workloads.load_jsonl(path)
        it = workloads.synthetic(counter, n_in, count)
        workloads.write_jsonl(it, path)
        return it

    def point(sweep, value, n_in, conc, n_out):
        n_req = max(16 if a.quick else 64, 4 * conc)
        res = run_point(a.root, a.model, items(n_in, n_req), concurrency=conc, requests=n_req,
                        repeats=m["repeats"], max_tokens=n_out, ignore_eos=True,
                        records_dir=Path(a.results_dir or HERE / "results") / "records", tag=f"{a.label}_{sweep}_{value}")
        path = results.save("01-serving-baseline", f"{a.label}_{sweep}_{value}",
                            {"meta": meta, "sweep": sweep, "params": {"input_tokens": n_in, "concurrency": conc,
                                                                      "output_tokens": n_out}, **res},
                            a.results_dir)
        ag = res["aggregate"]
        print(f"{sweep}={value}: {ag['output_tok_per_s']['median']} tok/s, TTFT p95 "
              f"{ag['ttft_p95_ms']['median']} ms -> {path.name}", flush=True)

    if a.only in (None, "concurrency"):
        for c in m["concurrency"]:
            point("concurrency", c, in_default, c, out_tok)
    if a.only in (None, "context"):
        for n_in in m["context"]:
            for c in (1, 16 if not a.quick else 4):
                point("context", f"{n_in}_c{c}", n_in, c, out_tok)
    if a.only in (None, "output"):
        for n_out in m["output"]:
            point("output", n_out, in_default, 16 if not a.quick else 4, n_out)


if __name__ == "__main__":
    main()

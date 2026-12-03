"""Project 06: open-loop load until the SLO breaks, then tune and compare.

modes
  ramp  : Poisson arrivals at increasing rates (step_s each) until error rate > 5% or TTFT p95 > 10 s
  spike : steady at 0.8x knee, 2x knee for 60 s, back to 0.8x; measures recovery time
  soak  : 0.8x knee for 30 min; compares first vs last 5 minutes
  tune  : for each config in tune.yaml, launch the server and run a ramp (one flag changed per config)

  python 06-load-stress-test/run.py ramp --root http://127.0.0.1:8000 --model M --label default
  python 06-load-stress-test/run.py spike --root ... --knee 6
  python 06-load-stress-test/run.py tune --model M
Point --root at the gateway (with --url-root) to test admission control instead of the engine.
"""

import argparse
import sys
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from common import results, run_meta, workloads  # noqa: E402
from common.experiment import run_point  # noqa: E402
from common.loadgen import Slo  # noqa: E402
from common.server import Server, ServerConfig  # noqa: E402

HERE = Path(__file__).resolve().parent
DEFAULT_RATES = [0.5, 1, 2, 4, 6, 8, 10, 12, 16, 20, 24, 32]


def load_items(a, root) -> list[dict]:
    path = HERE / "workloads" / f"{a.workload}{'-quick' if a.quick else ''}.jsonl"
    if path.exists():
        return workloads.load_jsonl(path)
    counter = workloads.TokenCounter(root, a.model)
    if a.workload == "mix":
        items = workloads.mix(counter, n=60 if a.quick else 600)
    else:  # long-input stress: 4k in, 256 out
        items = workloads.synthetic(counter, 400 if a.quick else 4096, 32 if a.quick else 200,
                                    max_tokens=16 if a.quick else 256)
    workloads.write_jsonl(items, path)
    return items


def ramp(a, root, label, meta, slo) -> dict:
    items = load_items(a, root)
    steps = []
    for rate in a.rates:
        res = run_point(root, a.model, items, schedule=[(a.step_s, rate)], repeats=1, slo=slo, warmup=1,
                        max_tokens=16 if a.quick else None, records_dir=Path(a.results_dir or HERE / "results") / "records",
                        tag=f"{label}_ramp_{rate}")
        s = res["repeats"][0]
        steps.append({"offered_rate": rate, **{k: s[k] for k in ("req_per_s", "goodput_req_per_s", "ttft_p50_ms",
                                                                    "ttft_p95_ms", "tpot_p95_ms", "e2e_p95_s",
                                                                    "error_rate", "output_tok_per_s")},
                      "engine": s.get("engine"), "error_kinds": s.get("error_kinds")})
        print(f"   {label} rate={rate}: TTFT p95 {s['ttft_p95_ms']} ms, TPOT p95 {s['tpot_p95_ms']} ms, "
              f"errors {s['error_rate']}, goodput {s['goodput_req_per_s']}", flush=True)
        if s["error_rate"] > 0.05 or (s["ttft_p95_ms"] or 0) > 10_000:
            break
    ok = [st for st in steps if (st["ttft_p95_ms"] or 1e9) <= slo.ttft_s * 1000
          and (st["tpot_p95_ms"] or 0) <= slo.tpot_s * 1000 and st["error_rate"] <= 0.01]
    knee = max((st["offered_rate"] for st in ok), default=None)
    out = {"meta": meta, "mode": "ramp", "label": label, "workload": a.workload, "steps": steps, "knee_rate": knee,
           "max_goodput": max((st["goodput_req_per_s"] for st in steps), default=None),
           "slo": {"ttft_s": slo.ttft_s, "tpot_s": slo.tpot_s, "max_error_rate": 0.01}}
    results.save("06-load-stress-test", f"{label}_ramp_{a.workload}", out, a.results_dir)
    print(f"== {label}: knee {knee} req/s, max goodput {out['max_goodput']}", flush=True)
    return out


def windows(records: list[dict], width_s: float) -> list[dict]:
    """TTFT p95 and errors per time window (for spike recovery and soak drift)."""
    from common.stats import pct
    buckets = {}
    for r in records:
        buckets.setdefault(int(r["t_send"] // width_s), []).append(r)
    return [{"t": k * width_s, "n": len(v), "ttft_p95_ms": round(pct([r["ttft"] for r in v if r["ok"]], .95) * 1000, 1),
             "errors": sum(not r["ok"] for r in v)} for k, v in sorted(buckets.items())]


def timed(a, root, label, meta, slo, mode) -> dict:
    items = load_items(a, root)
    base = 0.8 * a.knee
    if mode == "spike":
        sched = [(a.pre_s, base), (60 if not a.quick else 10, 2 * a.knee), (a.post_s, base)]
    else:
        sched = [(a.soak_s, base)]
    tag = f"{label}_{mode}"
    rdir = Path(a.results_dir or HERE / "results") / "records"
    res = run_point(root, a.model, items, schedule=sched, repeats=1, slo=slo, warmup=1, records_dir=rdir, tag=tag,
                    max_tokens=16 if a.quick else None)
    recs = workloads.load_jsonl(rdir / f"{tag}.r0.records.jsonl")
    win = windows(recs, 10 if mode == "spike" else 60)
    out = {"meta": meta, "mode": mode, "label": label, "schedule": sched, "summary": res["repeats"][0], "windows": win}
    if mode == "spike":
        spike_end = sched[0][0] + sched[1][0]
        after = [w for w in win if w["t"] >= spike_end]
        rec = next((w["t"] - spike_end for w in after if w["ttft_p95_ms"] <= slo.ttft_s * 1000 and not w["errors"]), None)
        out["recovery_s"] = rec
    else:
        first, last = win[:5], win[-5:]
        out["drift"] = {"ttft_p95_first5_ms": max(w["ttft_p95_ms"] for w in first),
                        "ttft_p95_last5_ms": max(w["ttft_p95_ms"] for w in last),
                        "requests_first5": sum(w["n"] for w in first), "requests_last5": sum(w["n"] for w in last)}
    results.save("06-load-stress-test", tag, out, a.results_dir)
    print(f"== {tag}: {out.get('recovery_s', out.get('drift'))}", flush=True)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["ramp", "spike", "soak", "tune"])
    ap.add_argument("--root", help="server (or gateway) root; not needed for tune")
    ap.add_argument("--model", required=True)
    ap.add_argument("--label", default="default")
    ap.add_argument("--workload", choices=["mix", "long-input"], default="mix")
    ap.add_argument("--rates", type=float, nargs="*", default=DEFAULT_RATES)
    ap.add_argument("--step-s", type=float, default=300)
    ap.add_argument("--knee", type=float, help="req/s from a ramp (spike/soak)")
    ap.add_argument("--pre-s", type=float, default=120)
    ap.add_argument("--post-s", type=float, default=180)
    ap.add_argument("--soak-s", type=float, default=1800)
    ap.add_argument("--ttft-slo", type=float, default=1.0)
    ap.add_argument("--tpot-slo", type=float, default=0.06)
    ap.add_argument("--config", default=str(HERE / "tune.yaml"))
    ap.add_argument("--only", nargs="*")
    ap.add_argument("--template")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--gpu-usd-per-hour", type=float)
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--results-dir")
    a = ap.parse_args()
    slo = Slo(a.ttft_slo, a.tpot_slo)
    if a.mode == "tune":
        cfg = yaml.safe_load(Path(a.config).read_text())
        for c in cfg["configs"]:
            if a.only and c["name"] not in a.only:
                continue
            sc = ServerConfig(name=f"tune-{c['name']}", model=a.model, port=a.port,
                              args=f"{cfg['base_args']} {c['args']}".strip(), template=a.template or cfg["template"])
            print(f"== {c['name']}: {sc.command()}", flush=True)
            with Server(sc, Path(a.results_dir or HERE / "results") / "logs" / f"{c['name']}.log") as srv:
                meta = run_meta.collect(srv.root, sc.command(), a.gpu_usd_per_hour, {"label": c["name"]})
                meta["startup"] = srv.startup_facts()
                ramp(a, srv.root, c["name"], meta, slo)
        return
    meta = run_meta.collect(a.root, None, a.gpu_usd_per_hour, {"label": a.label})
    if a.mode == "ramp":
        ramp(a, a.root, a.label, meta, slo)
    else:
        if not a.knee:
            sys.exit("--knee is required for spike/soak (take it from a ramp result)")
        timed(a, a.root, a.label, meta, slo, a.mode)


if __name__ == "__main__":
    main()

"""Builds 05-cost-per-token/REPORT.md.

Self-hosted cost is GPU time, so every figure is (GPU $/h x hours) spread over tokens:
  saturated      : $/h ÷ best measured output tok/s (pass --saturated-tok-s from project 01/06)
  at utilisation : $/h x wall hours of the run ÷ output tokens actually produced (includes idle capacity)
  per class      : the run's GPU cost split across requests by weight = uncached_prompt x w_prefill + completion x w_decode,
                   with w = 1 / tokens-per-second for prefill and decode (from project 01); ±20% sensitivity shown
Commercial reference prices are inputs with a date and source; they are not measurements.
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from common import results  # noqa: E402
from common.report import header, md_table  # noqa: E402

HERE = Path(__file__).resolve().parent


def per_class_cost(r: dict, gpu_usd: float, w_prefill: float, w_decode: float) -> dict:
    weights = {c: (v["prompt"] - v["cached"]) * w_prefill + v["completion"] * w_decode for c, v in r["per_class"].items()}
    total_w = sum(weights.values()) or 1
    return {c: {"usd": gpu_usd * w / total_w,
                "usd_per_1m_out": gpu_usd * w / total_w / r["per_class"][c]["completion"] * 1e6
                if r["per_class"][c]["completion"] else None} for c, w in weights.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results-dir")
    ap.add_argument("--out")
    ap.add_argument("--saturated-tok-s", type=float, help="best output tok/s from project 01 (14B)")
    ap.add_argument("--prefill-tok-s", type=float, default=8000.0, help="from project 01 TTFT vs input length")
    ap.add_argument("--decode-tok-s", type=float, default=30.0, help="per-stream decode speed from project 01")
    ap.add_argument("--api-price", action="append", default=[],
                    help="name:input_per_1m:output_per_1m:date:source, e.g. "
                         "'claude-opus-5-5:4:20:2026-11-03:Anthropic API reference'")
    a = ap.parse_args()
    out_dir = Path(a.out) if a.out else HERE
    res = {r["name"]: r for r in results.load_all("05-cost-per-token", a.results_dir)}
    if not res:
        sys.exit("no results yet")
    md = [header("05 · Cost per token", list(res.values()))]
    rows = []
    for name, r in sorted(res.items()):
        gpu_h = r["meta"]["gpu_usd_per_hour"]
        usd = gpu_h * r["wall_s"] / 3600
        t = r["totals"]
        rows.append({"run": name, "cache": r["prefix_caching"], "policy": r["policy"], "rate": r["offered_rate"],
                     "out": t["completion"], "cached": round(t["cached"] / t["prompt"], 3) if t["prompt"] else None,
                     "usd": round(usd, 4),
                     "out_1m": round(usd / t["completion"] * 1e6, 3) if t["completion"] else None,
                     "tot_1m": round(usd / (t["prompt"] + t["completion"]) * 1e6, 3) if t["prompt"] + t["completion"] else None,
                     "small": round(r["by_backend"]["small"]["completion"] / t["completion"], 3) if t["completion"] else None})
    md.append("## Effective cost at the measured utilisation\n\nGPU price: "
              f"${next(iter(res.values()))['meta']['gpu_usd_per_hour']}/h (from run metadata). Cost = price × wall time of the "
              "run, so idle capacity is included.\n\n")
    md.append(md_table(rows, ["run", "policy", "cache", "rate", "out", "cached", "small", "usd", "out_1m", "tot_1m"],
                       ["run", "routing", "prefix cache", "offered req/s", "output tokens", "cached prompt share",
                        "output share on 3B", "GPU $", "$ / 1M output", "$ / 1M total tokens"]))
    if a.saturated_tok_s:
        gpu_h = next(iter(res.values()))["meta"]["gpu_usd_per_hour"]
        md.append(f"\n**Saturated lower bound:** ${gpu_h} / h ÷ {a.saturated_tok_s} tok/s = "
                  f"**${gpu_h / (a.saturated_tok_s * 3600) * 1e6:.3f} per 1M output tokens**.\n")
    sat = {r["config"]: r for r in res.values() if r["rate_name"] == "saturation"}
    if {"C0", "C1", "C2", "C3"} <= set(sat):
        def c(k):
            r = sat[k]
            return r["meta"]["gpu_usd_per_hour"] * r["wall_s"] / 3600 / r["totals"]["completion"] * 1e6
        md.append("\n## Savings waterfall (capacity cost from the saturation runs, $ per 1M output tokens)\n\n"
                  "At a fixed arrival rate the run length is set by the schedule, so cost per token barely moves "
                  "between configurations: savings appear as spare capacity. The saturation runs (closed loop, high "
                  "concurrency) turn that capacity into cost per token.\n\n" + md_table(
            [{"step": "all → 14B, no cache (C0)", "v": round(c("C0"), 3)},
             {"step": "+ prefix caching (C1)", "v": round(c("C1"), 3)},
             {"step": "routing only (C2)", "v": round(c("C2"), 3)},
             {"step": "routing + caching (C3)", "v": round(c("C3"), 3)},
             {"step": "total change C0 → C3", "v": f"{(c('C3') / c('C0') - 1) * 100:+.1f}%"}], ["step", "v"], ["step", "$ / 1M output"]))
    md.append(f"\n## Cost per request class (attribution)\n\nWeights: prefill {a.prefill_tok_s} tok/s, decode "
              f"{a.decode_tok_s} tok/s (pass the project 01 values). Sensitivity: the same split with the prefill "
              f"weight ±20%.\n\n")
    for name, r in sorted(res.items()):
        gpu_usd = r["meta"]["gpu_usd_per_hour"] * r["wall_s"] / 3600
        base = per_class_cost(r, gpu_usd, 1 / a.prefill_tok_s, 1 / a.decode_tok_s)
        lo = per_class_cost(r, gpu_usd, 0.8 / a.prefill_tok_s, 1 / a.decode_tok_s)
        hi = per_class_cost(r, gpu_usd, 1.2 / a.prefill_tok_s, 1 / a.decode_tok_s)
        crow = [{"cls": k, "n": r["per_class"][k]["n"], "v": round(v["usd_per_1m_out"], 3) if v["usd_per_1m_out"] else None,
                 "range": f"{lo[k]['usd_per_1m_out'] or 0:.3f}–{hi[k]['usd_per_1m_out'] or 0:.3f}"} for k, v in base.items()]
        md.append(f"\n### {name}\n\n" + md_table(crow, ["cls", "n", "v", "range"],
                                                 ["class", "requests", "$ / 1M output", "±20% prefill weight"]))
    if a.api_price:
        md.append("\n## Commercial API reference (list prices; inputs, not measurements)\n\n")
        prow = []
        for spec in a.api_price:
            nm, pin, pout, date, src = spec.split(":", 4)
            for name, r in sorted(res.items()):
                t = r["totals"]
                api_usd = (t["prompt"] * float(pin) + t["completion"] * float(pout)) / 1e6
                gpu_usd = r["meta"]["gpu_usd_per_hour"] * r["wall_s"] / 3600
                per_req = api_usd / max(t["n"], 1)
                prow.append({"run": name, "api": nm, "api_usd": round(api_usd, 4), "gpu_usd": round(gpu_usd, 4),
                             "be": round(r["meta"]["gpu_usd_per_hour"] / (per_req * 3600), 3) if per_req else None,
                             "src": f"{date}, {src}"})
        md.append(md_table(prow, ["run", "api", "api_usd", "gpu_usd", "be", "src"],
                           ["run", "API", "API $ for the same tokens", "GPU $ (measured)",
                            "break-even req/s (GPU cheaper above)", "price source"]))
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "REPORT.md").write_text("".join(md), encoding="utf-8")
    print(f"wrote {out_dir / 'REPORT.md'}")


if __name__ == "__main__":
    main()

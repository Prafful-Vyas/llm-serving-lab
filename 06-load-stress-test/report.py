"""Builds 06-load-stress-test/REPORT.md: latency/error vs offered load per config, knee and
goodput table, spike recovery and soak drift."""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from common import results  # noqa: E402
from common.report import header, line_chart, md_table  # noqa: E402

HERE = Path(__file__).resolve().parent


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results-dir")
    ap.add_argument("--out")
    a = ap.parse_args()
    out_dir = Path(a.out) if a.out else HERE
    res = results.load_all("06-load-stress-test", a.results_dir)
    if not res:
        sys.exit("no results yet")
    ramps = {(r["label"], r["workload"]): r for r in res if r["mode"] == "ramp"}
    md = [header("06 · Load and latency stress test", res)]
    if ramps:
        slo = next(iter(ramps.values()))["slo"]
        md.append(f"SLO: TTFT p95 <= {slo['ttft_s'] * 1000:.0f} ms, TPOT p95 <= {slo['tpot_s'] * 1000:.0f} ms, "
                  f"error rate <= {slo['max_error_rate']:.0%}. Load is open-loop Poisson.\n\n")
        for metric, ylabel, fname, hl in (("ttft_p95_ms", "TTFT p95 (ms)", "ttft_vs_load.png", slo["ttft_s"] * 1000),
                                          ("tpot_p95_ms", "TPOT p95 (ms)", "tpot_vs_load.png", slo["tpot_s"] * 1000),
                                          ("error_rate", "error rate", "errors_vs_load.png", slo["max_error_rate"]),
                                          ("goodput_req_per_s", "goodput (req/s)", "goodput_vs_load.png", None)):
            series = {f"{lab} ({wl})": ([s["offered_rate"] for s in r["steps"]], [s[metric] for s in r["steps"]])
                      for (lab, wl), r in ramps.items()}
            chart = line_chart(series, out_dir / "charts" / fname, "offered load (req/s)", ylabel,
                               ylabel + " vs offered load", hline=hl)
            md.append(f"![{metric}](charts/{chart})\n")
        default = {wl: r for (lab, wl), r in ramps.items() if lab == "default"}
        rows = []
        for (lab, wl), r in sorted(ramps.items()):
            base = default.get(wl)
            rows.append({"label": lab, "wl": wl, "knee": r["knee_rate"], "goodput": r["max_goodput"],
                         "vs": (f"{(r['max_goodput'] / base['max_goodput'] - 1) * 100:+.0f}%"
                                if base and base["max_goodput"] and lab != "default" else None),
                         "kv": r["meta"].get("startup", {}).get("kv_cache_tokens")})
        md.append("\n## Knee and goodput per configuration\n\n" + md_table(
            rows, ["label", "wl", "knee", "goodput", "vs", "kv"],
            ["config", "workload", "knee (req/s within SLO)", "max goodput req/s", "goodput vs default", "KV tokens"]))
    for r in res:
        if r["mode"] == "spike":
            md.append(f"\n## Spike ({r['label']})\n\nSchedule (s, req/s): {r['schedule']}. Recovery to SLO after the "
                      f"spike: **{r.get('recovery_s')} s**.\n\n" + md_table(r["windows"], ["t", "n", "ttft_p95_ms", "errors"]))
        if r["mode"] == "soak":
            md.append(f"\n## Soak ({r['label']})\n\n{r['drift']}\n")
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "REPORT.md").write_text("".join(md), encoding="utf-8")
    print(f"wrote {out_dir / 'REPORT.md'}")


if __name__ == "__main__":
    main()

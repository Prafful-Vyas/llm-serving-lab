"""Builds 01-serving-baseline/REPORT.md and charts from results/*.json."""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from common import results  # noqa: E402
from common.report import header, line_chart, md_table, med, spread  # noqa: E402

HERE = Path(__file__).resolve().parent


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results-dir")
    ap.add_argument("--ttft-slo-ms", type=float, default=1000)
    ap.add_argument("--out", help="output directory for REPORT.md and charts (default: this project)")
    a = ap.parse_args()
    out_dir = Path(a.out) if a.out else HERE
    res = results.load_all("01-serving-baseline", a.results_dir)
    if not res:
        sys.exit("no results yet: run run.py first")
    labels = sorted({r["meta"]["label"] for r in res})
    md = [header("01 · Single-model serving baseline", res)]

    conc = {lab: sorted((r for r in res if r["sweep"] == "concurrency" and r["meta"]["label"] == lab),
                        key=lambda r: r["params"]["concurrency"]) for lab in labels}
    if any(conc.values()):
        md.append("## Throughput and latency vs concurrency\n")
        tp = line_chart({lab: ([r["params"]["concurrency"] for r in rs], [med(r, "output_tok_per_s") for r in rs])
                         for lab, rs in conc.items() if rs}, out_dir / "charts" / "throughput_vs_concurrency.png",
                        "concurrency", "output tokens/s", "Throughput vs concurrency", logx=True)
        tt = line_chart({lab: ([r["params"]["concurrency"] for r in rs], [med(r, "ttft_p95_ms") for r in rs])
                         for lab, rs in conc.items() if rs}, out_dir / "charts" / "ttft_vs_concurrency.png",
                        "concurrency", "TTFT p95 (ms)", "TTFT p95 vs concurrency", logx=True, hline=a.ttft_slo_ms)
        tpot = line_chart({lab: ([r["params"]["concurrency"] for r in rs], [med(r, "tpot_p50_ms") for r in rs])
                           for lab, rs in conc.items() if rs}, out_dir / "charts" / "tpot_vs_concurrency.png",
                          "concurrency", "TPOT p50 (ms)", "Time per output token vs concurrency", logx=True)
        md.append(f"![throughput](charts/{tp})\n![ttft](charts/{tt})\n![tpot](charts/{tpot})\n")
        for lab, rs in conc.items():
            rows = [{"concurrency": r["params"]["concurrency"], "tok_s": spread(r, "output_tok_per_s"),
                     "ttft_p50": spread(r, "ttft_p50_ms"), "ttft_p95": spread(r, "ttft_p95_ms"),
                     "tpot_p50": spread(r, "tpot_p50_ms"), "e2e_p95": spread(r, "e2e_p95_s"),
                     "errors": spread(r, "error_rate")} for r in rs]
            md.append(f"\n### {lab}\n\n(median over repeats, min–max in brackets)\n\n")
            md.append(md_table(rows, list(rows[0]), ["concurrency", "output tok/s", "TTFT p50 ms", "TTFT p95 ms",
                                                     "TPOT p50 ms", "e2e p95 s", "error rate"]))
        md.append("\n### Sweet spot (highest concurrency with TTFT p95 under the SLO)\n\n")
        rows = []
        for lab, rs in conc.items():
            ok = [r for r in rs if med(r, "ttft_p95_ms") <= a.ttft_slo_ms and med(r, "error_rate") == 0]
            best = max(ok, key=lambda r: r["params"]["concurrency"]) if ok else None
            base = rs[0] if rs else None
            rows.append({"label": lab, "concurrency": best["params"]["concurrency"] if best else None,
                         "tok_s": med(best, "output_tok_per_s") if best else None,
                         "x_vs_c1": round(med(best, "output_tok_per_s") / med(base, "output_tok_per_s"), 1)
                         if best and base and med(base, "output_tok_per_s") else None})
        md.append(md_table(rows, ["label", "concurrency", "tok_s", "x_vs_c1"],
                           ["model", "concurrency", "output tok/s", "× vs concurrency 1"]))

    ctx = [r for r in res if r["sweep"] == "context"]
    if ctx:
        md.append("\n## TTFT vs input length\n\n")
        series = {}
        for lab in labels:
            for c in sorted({r["params"]["concurrency"] for r in ctx}):
                rs = sorted((r for r in ctx if r["meta"]["label"] == lab and r["params"]["concurrency"] == c),
                            key=lambda r: r["params"]["input_tokens"])
                if rs:
                    series[f"{lab} c={c}"] = ([r["params"]["input_tokens"] for r in rs], [med(r, "ttft_p50_ms") for r in rs])
        md.append(f"![ctx](charts/{line_chart(series, out_dir / 'charts' / 'ttft_vs_input.png', 'input tokens', 'TTFT p50 (ms)', 'TTFT vs input length', logx=True)})\n")

    out = [r for r in res if r["sweep"] == "output"]
    if out:
        rows = [{"label": r["meta"]["label"], "out": r["params"]["output_tokens"], "tok_s": spread(r, "output_tok_per_s"),
                 "e2e": spread(r, "e2e_p95_s")} for r in sorted(out, key=lambda r: (r["meta"]["label"], r["params"]["output_tokens"]))]
        md.append("\n## Output length (concurrency 16)\n\n" + md_table(rows, ["label", "out", "tok_s", "e2e"],
                                                                       ["model", "output tokens", "output tok/s", "e2e p95 s"]))

    startup = {r["meta"]["label"]: r["meta"].get("startup") for r in res if r["meta"].get("startup")}
    if startup:
        rows = [{"label": k, "w": v.get("weights_gib"), "kv": v.get("kv_cache_tokens"),
                 "mc": (v.get("max_concurrency_at_len") or {}).get("x")} for k, v in startup.items()]
        md.append("\n## Engine capacity (from startup logs)\n\n" + md_table(rows, ["label", "w", "kv", "mc"],
                                                                            ["model", "weights GiB", "KV cache tokens", "max concurrency at max-model-len"]))
    md.append("\n## Configuration\n\n" + "\n".join(f"- **{r['meta']['label']}**: `{r['meta']['server'].get('command')}`"
                                                   for r in {r['meta']['label']: r for r in res}.values()) + "\n")
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "REPORT.md").write_text("".join(md), encoding="utf-8")
    print(f"wrote {out_dir / 'REPORT.md'}")


if __name__ == "__main__":
    main()

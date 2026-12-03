"""Builds 03-prefix-caching/REPORT.md from results: A (off) vs B (on) per workload, the shared-fraction
curve, hit rate by conversation turn, and eviction (W3 vs W6)."""

import argparse
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from common import results  # noqa: E402
from common.report import header, line_chart, md_table, med  # noqa: E402

HERE = Path(__file__).resolve().parent


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results-dir")
    ap.add_argument("--out")
    a = ap.parse_args()
    out_dir = Path(a.out) if a.out else HERE
    res = results.load_all("03-prefix-caching", a.results_dir)
    if not res:
        sys.exit("no results yet")
    latest = {(r["config"], r["workload"], r["concurrency"]): r for r in res}
    md = [header("03 · Prefix caching experiment", res)]
    rows = []
    for (wl, c) in sorted({(w, c) for _, w, c in latest}):
        A, B = latest.get(("A-off", wl, c)), latest.get(("B-on", wl, c))
        row = {"wl": wl, "c": c}
        for tag, r in (("A", A), ("B", B)):
            if r:
                row[f"{tag}_p50"], row[f"{tag}_p95"] = med(r, "ttft_p50_ms"), med(r, "ttft_p95_ms")
                row[f"{tag}_tps"] = med(r, "output_tok_per_s")
                row[f"{tag}_hit"] = med(r, "prefix_cache_hit_rate")
        if A and B and med(A, "ttft_p50_ms"):
            row["delta"] = f"{(med(B, 'ttft_p50_ms') / med(A, 'ttft_p50_ms') - 1) * 100:+.0f}%"
        rows.append(row)
    md.append("## Caching off (A) vs on (B)\n\nHit rate = Δ prefix_cache_hits / Δ prefix_cache_queries from the "
              "engine's counters (names recorded in each result file).\n\n")
    md.append(md_table(rows, ["wl", "c", "A_p50", "B_p50", "delta", "A_p95", "B_p95", "A_tps", "B_tps", "B_hit", "A_hit"],
                       ["workload", "conc.", "TTFT p50 A ms", "TTFT p50 B ms", "Δ TTFT p50", "TTFT p95 A", "TTFT p95 B",
                        "tok/s A", "tok/s B", "hit rate B", "hit rate A"]))

    w5 = {cfg: latest.get((cfg, "w5-shared-fraction", 1)) for cfg in ("A-off", "B-on")}
    series = {}
    for cfg, r in w5.items():
        if r and r.get("per_class"):
            pts = sorted((int(re.sub(r"\D", "", k)), v["ttft_p50_ms"]) for k, v in r["per_class"].items())
            series[cfg] = ([p[0] for p in pts], [p[1] for p in pts])
    if series:
        md.append(f"\n## TTFT vs shared fraction of a 4k-token prompt (W5, concurrency 1)\n\n"
                  f"![w5](charts/{line_chart(series, out_dir / 'charts' / 'w5_shared_fraction.png', 'shared prefix (%)', 'TTFT p50 (ms)', 'TTFT vs shared fraction')})\n")
    w2 = latest.get(("B-on", "w2-multiturn", 1))
    if w2 and w2.get("per_class"):
        pts = sorted((int(re.sub(r"\D", "", k)), v["cached_share"]) for k, v in w2["per_class"].items()
                     if v["cached_share"] is not None)
        if pts:
            md.append(f"\n## Cached share of prompt tokens by conversation turn (W2, caching on)\n\n"
                      f"![w2](charts/{line_chart({'B-on': ([p[0] for p in pts], [p[1] for p in pts])}, out_dir / 'charts' / 'w2_turns.png', 'turn', 'cached share of prompt tokens', 'Multi-turn reuse')})\n")
        else:
            md.append("\n(W2 per-turn cached share unavailable: start vLLM with --enable-prompt-tokens-details)\n")
    w3, w6 = latest.get(("B-on", "w3-rag", 1)), latest.get(("B-on", "w6-eviction", 1))
    if w3 and w6:
        md.append(f"\n## Eviction\n\nHit rate with the working set inside the KV cache (W3): "
                  f"**{med(w3, 'prefix_cache_hit_rate')}**; with far more documents than fit (W6): "
                  f"**{med(w6, 'prefix_cache_hit_rate')}**. KV capacity: "
                  f"{w6['meta'].get('startup', {}).get('kv_cache_tokens')} tokens.\n")
    md.append("\n## Memory behaviour\n\nvLLM pre-allocates the KV-cache pool at startup "
              "(`--gpu-memory-utilization`), so GPU memory reported by nvidia-smi is flat with or without caching. "
              "What changes is how that pool is used: KV usage at the end of each run and preemptions are below.\n\n")
    mem = [{"key": f"{r['config']} {r['workload']} c{r['concurrency']}",
            "kv": r["repeats"][0].get("engine", {}).get("kv_cache_usage_end"),
            "pre": r["repeats"][0].get("engine", {}).get("preemptions"),
            "gpu": next(iter(r["repeats"][0].get("gpu", {}).values()), {}).get("mem_used_max_mib")}
           for r in latest.values()]
    md.append(md_table(mem, ["key", "kv", "pre", "gpu"], ["run", "KV usage at end", "preemptions", "GPU mem max MiB"]))
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "REPORT.md").write_text("".join(md), encoding="utf-8")
    print(f"wrote {out_dir / 'REPORT.md'}")


if __name__ == "__main__":
    main()

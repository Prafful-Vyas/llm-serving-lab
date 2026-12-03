"""Builds 04-two-model-routing/REPORT.md: policy table (latency, traffic split, quality per slice),
quality-vs-latency chart, fallback under load, threshold sweep and misrouted examples."""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from common import results  # noqa: E402
from common.report import header, md_table  # noqa: E402

HERE = Path(__file__).resolve().parent


def q(r, cls):
    v = r["quality"].get(cls)
    return f"{v['accuracy']:.3f} [{v['ci_low']:.2f}–{v['ci_high']:.2f}]" if v else None


def small_share(r):
    total = sum(r["served_by"].values()) or 1
    return round(r["served_by"].get("small", 0) / total, 3)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results-dir")
    ap.add_argument("--out")
    a = ap.parse_args()
    out_dir = Path(a.out) if a.out else HERE
    res = {r["name"]: r for r in results.load_all("04-two-model-routing", a.results_dir)}
    if not res:
        sys.exit("no results yet")
    md = [header("04 · Two-model routing prototype", list(res.values()))]
    pol = {k.removeprefix("policy_"): v for k, v in res.items() if k.startswith("policy_")}
    if pol:
        rows = [{"p": k, "small": small_share(r), "t50": r["ttft_p50_ms"], "t95": r["ttft_p95_ms"], "e95": r["e2e_p95_s"],
                 "math": q(r, "math"), "code": q(r, "code"), "err": r["errors"]} for k, r in pol.items()]
        md.append("## Policies on the same workload\n\nQuality: GSM8K exact match (math) and HumanEval pass@1 (code), "
                  "95% bootstrap CI. Chat and long-document slices have no automatic grader.\n\n")
        md.append(md_table(rows, ["p", "small", "t50", "t95", "e95", "math", "code", "err"],
                           ["policy", "share to small", "TTFT p50 ms", "TTFT p95 ms", "e2e p95 s", "math", "code", "errors"]))
        try:
            import matplotlib.pyplot as plt
            fig, ax = plt.subplots(figsize=(6, 4))
            for k, r in pol.items():
                if "math" in r["quality"]:
                    ax.scatter(r["ttft_p95_ms"], r["quality"]["math"]["accuracy"])
                    ax.annotate(k, (r["ttft_p95_ms"], r["quality"]["math"]["accuracy"]), xytext=(4, 4),
                                textcoords="offset points")
            ax.set_xlabel("TTFT p95 (ms)")
            ax.set_ylabel("GSM8K accuracy (math slice)")
            ax.grid(alpha=.3)
            (out_dir / "charts").mkdir(parents=True, exist_ok=True)
            fig.tight_layout()
            fig.savefig(out_dir / "charts" / "quality_vs_latency.png", dpi=120)
            md.append("\n![quality vs latency](charts/quality_vs_latency.png)\n")
        except Exception as e:
            md.append(f"\n(chart skipped: {e})\n")
        best = pol.get("P3-length-task")
        if best and best["misroutes_sample"]:
            md.append("\n### Where routing goes wrong (P3: wrong answers served by the small model)\n\n" +
                      md_table(best["misroutes_sample"], ["id", "class", "reason"]))
    fb = {k.removeprefix("fallback_"): v for k, v in res.items() if k.startswith("fallback_")}
    if fb:
        md.append("\n## Fallback with the small model overloaded\n\n" + md_table(
            [{"cfg": k, "fb": r["fallback_share"], "t95": r["ttft_p95_ms"], "e95": r["e2e_p95_s"], "err": r["errors"]}
             for k, r in fb.items()], ["cfg", "fb", "t95", "e95", "err"],
            ["config", "fallback share", "TTFT p95 ms", "e2e p95 s", "errors"]))
    sw = sorted(((int(k.removeprefix("sweep_")), v) for k, v in res.items() if k.startswith("sweep_")))
    if sw:
        md.append("\n## Length-threshold sweep (P2)\n\n" + md_table(
            [{"n": n, "small": small_share(r), "t95": r["ttft_p95_ms"], "math": q(r, "math"), "code": q(r, "code")}
             for n, r in sw], ["n", "small", "t95", "math", "code"],
            ["threshold (prompt tokens)", "share to small", "TTFT p95 ms", "math", "code"]))
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "REPORT.md").write_text("".join(md), encoding="utf-8")
    print(f"wrote {out_dir / 'REPORT.md'}")


if __name__ == "__main__":
    main()

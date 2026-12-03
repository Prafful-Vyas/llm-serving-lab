"""Builds 08-hybrid-escalation/REPORT.md: local vs escalated (latency, cost, quality), trigger rates
and spend, cap enforcement and the kill-switch check."""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from common import results  # noqa: E402
from common.report import header, md_table  # noqa: E402

HERE = Path(__file__).resolve().parent


def qual(s, cls):
    v = s["quality"].get(cls)
    return f"{v['accuracy']:.3f} [{v['ci_low']:.2f}–{v['ci_high']:.2f}] (n={v['n']})" if v else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results-dir")
    ap.add_argument("--out")
    a = ap.parse_args()
    out_dir = Path(a.out) if a.out else HERE
    res = {r["name"]: r for r in results.load_all("08-hybrid-escalation", a.results_dir)}
    if not res:
        sys.exit("no results yet")
    any_meta = next(iter(res.values()))["meta"]
    md = [header("08 · Hybrid escalation path", list(res.values())),
          f"API: **{any_meta.get('api')}** · model `{any_meta.get('claude_model')}` · effort `{any_meta.get('effort')}` · "
          f"list prices used: {any_meta.get('price')} (USD per 1M tokens).\n\n"]
    if "compare" in res:
        c = res["compare"]
        rows = []
        for label in ("local", "escalated"):
            s = c[label]
            rows.append({"path": label, "t50": s["ttft_p50_ms"], "t95": s["ttft_p95_ms"], "e95": s["e2e_p95_s"],
                         "math": qual(s, "math"), "code": qual(s, "code"),
                         "usd": round(s["api_usd"] / max(s["n"], 1), 5) if label == "escalated" else "GPU only",
                         "esc": s["escalated"]})
        md.append("## Hard requests: local 14B vs escalated\n\n" + md_table(
            rows, ["path", "t50", "t95", "e95", "math", "code", "usd", "esc"],
            ["path", "TTFT p50 ms", "TTFT p95 ms", "e2e p95 s", "math (GSM8K)", "code (HumanEval)", "API $ / request",
             "escalated"]))
    if "triggers" in res:
        t = res["triggers"]
        md.append(f"\n## Trigger rates on mixed traffic\n\n{t['requests']} requests, escalation rate "
                  f"**{t['escalation_rate']:.1%}**, API spend **${t['api_usd']}** (${t['usd_per_1k_requests']} per 1k requests).\n\n")
        md.append(md_table([{"trig": k, **{o: n for o, n in v.items()}} for k, v in sorted(t["by_trigger"].items())],
                           ["trig"] + sorted({o for v in t["by_trigger"].values() for o in v})))
    if "cap" in res:
        c = res["cap"]
        md.append(f"\n## Cap enforcement\n\n50 concurrent escalations against a ${c['cap_usd']} cap: {c['escalated']} escalated, "
                  f"{c['blocked']} blocked (served locally), spend settled at **${c['settled_usd']}**, overshoot: "
                  f"**{c['overshoot']}**, client errors: {c['errors']}.\n")
    if "kill" in res:
        k = res["kill"]
        md.append(f"\n## Kill switch\n\nFlipped at runtime (`POST /admin/escalation`): {k['escalated_before_toggle']} escalations "
                  f"before, **{k['escalated_after_toggle']}** of {k['requests_after_toggle']} requests after.\n")
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "REPORT.md").write_text("".join(md), encoding="utf-8")
    print(f"wrote {out_dir / 'REPORT.md'}")


if __name__ == "__main__":
    main()

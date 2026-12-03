"""Builds 09-mini-control-plane/REPORT.md from the baseline and control-plane runs:
headline table, prefix-cache hit rate (overall and per class), routing distribution, quality of routed
traffic, the chaos window, cost comparison and a consistency check between the three ledgers
(load-generator records, gateway decision log, gateway Prometheus counters)."""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from common import quality, results, workloads  # noqa: E402
from common.report import header, line_chart, md_table  # noqa: E402
from common.stats import bootstrap_ci, pct  # noqa: E402

HERE = Path(__file__).resolve().parent


def jl(path) -> list[dict]:
    p = Path(path)
    return [json.loads(x) for x in p.read_text(encoding="utf-8").splitlines() if x.strip()] if p.exists() else []


def increase(values: list) -> float:
    """Counter increase over a series, treating a drop as a restart (as Prometheus' increase() does)."""
    total, prev = 0.0, None
    for v in values:
        if v is None:
            continue
        if prev is not None:
            total += v - prev if v >= prev else v
        prev = v
    return total


def timeline_hit_rates(rows: list[dict]) -> dict:
    """Per-engine prefix-cache hit rate from the per-minute snapshots, correct across the chaos restart."""
    out = {}
    for eng in ("small", "large"):
        q = increase([(r.get(eng) or {}).get("prefix_cache_queries") for r in rows])
        h = increase([(r.get(eng) or {}).get("prefix_cache_hits") for r in rows])
        if q:
            out[eng] = round(h / q, 4)
    return out


def cost(r) -> dict:
    gpu = r["meta"]["gpu_usd_per_hour"] * r["wall_s"] / 3600
    api = sum(d.get("cost_usd", 0) for d in jl(r["decision_log"]) if d.get("backend") == "escalation")
    out_tok = r["summary"]["completion_tokens"]
    return {"gpu": gpu, "api": api, "per_1m": (gpu + api) / out_tok * 1e6 if out_tok else None}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results-dir")
    ap.add_argument("--out")
    ap.add_argument("--window-s", type=float, default=30)
    a = ap.parse_args()
    out_dir = Path(a.out) if a.out else HERE
    res = {r["run"]: r for r in results.load_all("09-mini-control-plane", a.results_dir)}
    if "control-plane" not in res:
        sys.exit("no control-plane run yet")
    cp, base = res["control-plane"], res.get("baseline")
    md = [header("09 · End-to-end mini control plane", list(res.values())),
          f"Escalation API: **{cp['meta'].get('api')}**. Knee from project 06: {cp['meta'].get('knee')} req/s. "
          f"Control-plane run: {cp['wall_s'] / 3600:.2f} h; baseline: {base['wall_s'] / 3600:.2f} h.\n\n" if base else ""]

    # 1. headline
    rows = []
    for name, r in res.items():
        s, c = r["summary"], cost(r)
        rows.append({"run": name, "req": s["requests"], "t95": s["ttft_p95_ms"], "e95": s["e2e_p95_s"],
                     "good": s["goodput_req_per_s"], "err": s["error_rate"], "per1m": round(c["per_1m"], 3) if c["per_1m"] else None,
                     "total": round(c["gpu"] + c["api"], 4), "api": round(c["api"], 4)})
    md.append("## Headline\n\n" + md_table(rows, ["run", "req", "t95", "e95", "good", "err", "per1m", "total", "api"],
                                         ["run", "requests", "TTFT p95 ms", "e2e p95 s", "goodput req/s (SLO)", "error rate",
                                          "$ / 1M output (GPU + API)", "total $", "of which API $"]))

    # 2. cache hit rate
    recs = jl(cp["records"])
    hit = timeline_hit_rates(jl(cp["timeline"])) or {k: v.get("prefix_cache_hit_rate") for k, v in cp["engine"].items()}
    per_cls = {}
    for r in recs:
        if r["ok"]:
            c = per_cls.setdefault(r["class"], [0, 0])
            c[0] += r.get("cached_tokens") or 0
            c[1] += r.get("prompt_tokens") or 0
    md.append(f"\n## Prefix cache\n\nEngine hit rate (counters): small {hit.get('small')}, large {hit.get('large')}.\n\n" +
              md_table([{"cls": k, "share": round(v[0] / v[1], 3) if v[1] else None, "n": v[1]} for k, v in sorted(per_cls.items())],
                       ["cls", "share", "n"], ["class", "cached share of prompt tokens", "prompt tokens"]))

    # 3. routing distribution
    decs = jl(cp["decision_log"])
    served, reasons = {}, {}
    for d in decs:
        served[d.get("backend") or d.get("status")] = served.get(d.get("backend") or d.get("status"), 0) + 1
        reasons[d.get("route_reason")] = reasons.get(d.get("route_reason"), 0) + 1
    n = max(len(decs), 1)
    md.append("\n## Routing distribution\n\n" + md_table(
        [{"k": k, "n": v, "share": round(v / n, 3)} for k, v in sorted(served.items(), key=lambda x: -x[1])],
        ["k", "n", "share"], ["served by", "requests", "share"]) + "\n" + md_table(
        [{"k": k, "n": v} for k, v in sorted(reasons.items(), key=lambda x: -x[1])], ["k", "n"], ["route reason", "requests"]))

    # quality of routed traffic (math/code have graders)
    items = {it["id"]: it for it in workloads.load_jsonl(cp["workload"])} if Path(cp["workload"]).exists() else {}
    qrows = []
    for run_name, r in res.items():
        by = {}
        for rec in jl(r["records"]):
            it = items.get(rec["id"])
            if rec["ok"] and it and it.get("gold"):
                by.setdefault((it["class"], rec.get("backend")), []).append(bool(quality.grade(it, rec.get("text") or "")))
        for (cls, backend), v in sorted(by.items(), key=lambda x: (x[0][0], str(x[0][1]))):
            acc, lo, hi = bootstrap_ci(v)
            qrows.append({"run": run_name, "cls": cls, "b": backend, "acc": f"{acc:.3f} [{lo:.2f}–{hi:.2f}]", "n": len(v)})
    if qrows:
        md.append("\n## Quality of routed traffic (automatic graders only)\n\n" +
                  md_table(qrows, ["run", "cls", "b", "acc", "n"], ["run", "class", "served by", "accuracy (95% CI)", "n"]))

    # 4. chaos window
    if cp.get("chaos"):
        t0 = cp["t_start"]
        ev = {e["event"]: e["t"] - t0 for e in cp["chaos"]}
        lo_t, hi_t = ev.get("kill_small", 0) - 120, ev.get("small_ready", ev.get("kill_small", 0) + 300) + 180
        wins = {}
        for r in recs:
            if lo_t <= r["t_send"] <= hi_t:
                wins.setdefault(int(r["t_send"] // a.window_s), []).append(r)
        trows = [{"t": round(k * a.window_s - ev.get("kill_small", 0)), "n": len(v),
                  "t95": round(pct([x["ttft"] for x in v if x["ok"]], .95) * 1000, 1),
                  "err": sum(not x["ok"] for x in v),
                  "small": sum(x.get("backend") == "small" for x in v), "large": sum(x.get("backend") == "large" for x in v),
                  "esc": sum(x.get("backend") == "escalation" for x in v)} for k, v in sorted(wins.items())]
        md.append(f"\n## Chaos window (3B engine killed at t=0, restart begun at {ev.get('restart_small', 0) - ev.get('kill_small', 0):.0f} s, "
                  f"ready at {ev.get('small_ready', 0) - ev.get('kill_small', 0):.0f} s)\n\n" +
                  md_table(trows, ["t", "n", "t95", "err", "small", "large", "esc"],
                           ["t (s)", "requests", "TTFT p95 ms", "errors", "→ small", "→ large", "→ escalation"]))
        if trows:
            chart = line_chart({"TTFT p95": ([x["t"] for x in trows], [x["t95"] for x in trows])},
                               out_dir / "charts" / "chaos.png", "seconds from kill", "TTFT p95 (ms)", "Chaos window")
            md.append(f"\n![chaos](charts/{chart})\n")

    # 5. consistency between ledgers
    gm = cp["gateway_metrics"]
    attempts = sum(len(d.get("attempts", [])) for d in decs)
    prom_requests = gm.get("llmgw_requests_total", 0)
    log_out = sum(d.get("completion_tokens", 0) for d in decs)
    prom_out = gm.get("llmgw_tokens_total", 0)
    md.append("\n## Consistency check\n\n" + md_table([
        {"what": "requests: load-generator records vs decision-log lines", "a": len(recs), "b": len(decs)},
        {"what": "backend attempts: decision log vs llmgw_requests_total", "a": attempts, "b": prom_requests},
        {"what": f"completion tokens delivered (load generator) vs consumed (decision log; includes the rejected local "
                 f"answers of {sum(1 for d in decs if (d.get('escalation') or '').startswith('E3:ok'))} E3 escalations)",
         "a": cp["summary"]["completion_tokens"], "b": log_out},
        {"what": "all tokens: llmgw_tokens_total (prompt+cached+completion, all backends)", "a": prom_out,
         "b": sum(d.get("prompt_tokens", 0) + d.get("cached_tokens", 0) + d.get("completion_tokens", 0) for d in decs)},
    ], ["what", "a", "b"], ["check", "value A", "value B"]))
    md.append(f"\nEscalation ledger at the end: {cp.get('escalation_state', {}).get('budget')}\n")
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "REPORT.md").write_text("".join(md), encoding="utf-8")
    print(f"wrote {out_dir / 'REPORT.md'}")


if __name__ == "__main__":
    main()

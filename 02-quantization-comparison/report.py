"""Builds 02-quantization-comparison/REPORT.md: memory, speed, quality with CIs, agreement with
the reference precision, a throughput-vs-quality chart and where quality degraded."""

import argparse
import sys
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from common import quality, results  # noqa: E402
from common.report import header, md_table  # noqa: E402
from common.stats import paired_bootstrap_diff  # noqa: E402

HERE = Path(__file__).resolve().parent


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results-dir")
    ap.add_argument("--out")
    a = ap.parse_args()
    out_dir = Path(a.out) if a.out else HERE
    res = {r["name"]: r for r in results.load_all("02-quantization-comparison", a.results_dir)}  # latest per variant
    if not res:
        sys.exit("no results yet")
    ref_name = yaml.safe_load((HERE / "variants.yaml").read_text()).get("reference", "bf16")
    ref = res.get(ref_name)
    md = [header("02 · Quantization comparison", list(res.values()))]
    concs = sorted({c for r in res.values() for c in r["speed"]}, key=int)
    hi = concs[-1]

    rows = []
    for name, r in res.items():
        st = r["meta"].get("startup", {})
        row = {"variant": name, "weights": st.get("weights_gib"), "kv": st.get("kv_cache_tokens")}
        for c in concs:
            ag = r["speed"].get(c, {}).get("aggregate", {})
            row[f"tps{c}"] = ag.get("output_tok_per_s", {}).get("median")
        row["ttft"] = r["speed"].get(hi, {}).get("aggregate", {}).get("ttft_p95_ms", {}).get("median")
        rows.append(row)
    cols = ["variant", "weights", "kv"] + [f"tps{c}" for c in concs] + ["ttft"]
    md.append("## Memory and speed\n\n" + md_table(rows, cols, ["variant", "weights GiB", "KV cache tokens"] +
                                                    [f"tok/s @c{c}" for c in concs] + [f"TTFT p95 ms @c{hi}"]))

    sets = sorted({s for r in res.values() for s in r["quality"]})
    rows = []
    for name, r in res.items():
        row = {"variant": name}
        for s in sets:
            q = r["quality"].get(s)
            row[s] = f"{q['accuracy']:.3f} [{q['ci95'][0]:.3f}–{q['ci95'][1]:.3f}]" if q else None
            if ref and name != ref_name and q and s in ref["quality"]:
                a_ok = {x["id"]: bool(x["correct"]) for x in q["rows"]}
                b_ok = {x["id"]: bool(x["correct"]) for x in ref["quality"][s]["rows"]}
                ids = sorted(set(a_ok) & set(b_ok))
                d, lo, hi_ = paired_bootstrap_diff([a_ok[i] for i in ids], [b_ok[i] for i in ids])
                row[f"{s}_d"] = f"{d:+.3f} [{lo:+.3f}, {hi_:+.3f}]" + (" *" if lo > 0 or hi_ < 0 else "")
        if ref and name != ref_name:
            texts = {x["id"]: x["text"] for s in sets for x in r["quality"].get(s, {}).get("rows", [])}
            ref_texts = {x["id"]: x["text"] for s in sets for x in ref["quality"].get(s, {}).get("rows", [])}
            row["agree"] = quality.agreement(ref_texts, texts)["identical_share"]
        rows.append(row)
    qcols = ["variant"] + sets + [f"{s}_d" for s in sets] + ["agree"]
    md.append(f"\n## Quality (95% bootstrap CI; Δ vs {ref_name} is a paired bootstrap, * = CI excludes 0)\n\n" +
              md_table(rows, qcols, ["variant"] + sets + [f"Δ {s}" for s in sets] + [f"identical greedy output vs {ref_name}"]))

    if ref:
        md.append("\n## Where quality degrades\n\n")
        for name, r in res.items():
            if name == ref_name:
                continue
            for s in sets:
                if s not in r["quality"] or s not in ref["quality"]:
                    continue
                ref_ok = {x["id"] for x in ref["quality"][s]["rows"] if x["correct"]}
                lost = [x for x in r["quality"][s]["rows"] if x["id"] in ref_ok and not x["correct"]]
                gained = [x for x in r["quality"][s]["rows"] if x["id"] not in ref_ok and x["correct"]]
                md.append(f"- **{name} / {s}**: {len(lost)} items lost vs {ref_name}, {len(gained)} gained"
                          + (f" (e.g. {', '.join(x['id'] for x in lost[:3])})" if lost else "") + "\n")

    try:
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(6, 4))
        for name, r in res.items():
            x = r["speed"].get(hi, {}).get("aggregate", {}).get("output_tok_per_s", {}).get("median")
            y = r["quality"].get("gsm8k", {}).get("accuracy")
            if x is not None and y is not None:
                ax.scatter(x, y)
                ax.annotate(name, (x, y), textcoords="offset points", xytext=(4, 4))
        ax.set_xlabel(f"output tok/s @ concurrency {hi}")
        ax.set_ylabel("GSM8K accuracy")
        ax.set_title("Throughput vs quality")
        ax.grid(alpha=.3)
        (out_dir / "charts").mkdir(parents=True, exist_ok=True)
        fig.tight_layout()
        fig.savefig(out_dir / "charts" / "pareto.png", dpi=120)
        md.append("\n![pareto](charts/pareto.png)\n")
    except Exception as e:  # chart is optional
        md.append(f"\n(chart skipped: {e})\n")

    md.append("\n## Kernels reported by the engine\n\n" + "".join(
        f"- **{n}**: {', '.join(r['meta'].get('startup', {}).get('kernel_lines') or ['(none logged)'])}\n" for n, r in res.items()))
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "REPORT.md").write_text("".join(md), encoding="utf-8")
    print(f"wrote {out_dir / 'REPORT.md'}")


if __name__ == "__main__":
    main()

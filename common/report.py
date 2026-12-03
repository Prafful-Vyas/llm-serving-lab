"""Markdown tables and matplotlib charts for REPORT.md files."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


def md_table(rows: list[dict], cols: list[str], headers: list[str] | None = None) -> str:
    headers = headers or cols
    out = ["| " + " | ".join(headers) + " |", "|" + "---|" * len(cols)]
    for r in rows:
        out.append("| " + " | ".join(_fmt(r.get(c)) for c in cols) + " |")
    return "\n".join(out) + "\n"


def _fmt(v) -> str:
    if v is None:
        return "–"
    if isinstance(v, float):
        return f"{v:,.3f}".rstrip("0").rstrip(".") if abs(v) < 10 else f"{v:,.1f}"
    return str(v)


def med(result: dict, key: str):
    return result["aggregate"][key]["median"]


def spread(result: dict, key: str) -> str:
    a = result["aggregate"][key]
    if a["n"] <= 1:
        return _fmt(a["median"])
    return f"{_fmt(a['median'])} ({_fmt(a['min'])}–{_fmt(a['max'])})"


def line_chart(series: dict[str, tuple[list, list]], path: str | Path, xlabel: str, ylabel: str, title: str,
               logx: bool = False, hline: float | None = None) -> str:
    fig, ax = plt.subplots(figsize=(7, 4.2))
    for label, (xs, ys) in series.items():
        ax.plot(xs, ys, marker="o", label=label)
    if hline is not None:
        ax.axhline(hline, linestyle="--", color="grey", linewidth=1)
    if logx:
        ax.set_xscale("log", base=2)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.grid(alpha=.3)
    if len(series) > 1:
        ax.legend()
    fig.tight_layout()
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=120)
    plt.close(fig)
    return Path(path).name


def header(title: str, results: list[dict]) -> str:
    metas = [r.get("meta", {}) for r in results]
    gpus = sorted({g["name"] for m in metas for g in m.get("gpus", [])}) or ["(no GPU detected)"]
    versions = sorted({str(m.get("server", {}).get("version")) for m in metas})
    shas = sorted({str(m.get("git_sha")) for m in metas})
    return (f"# {title}\n\nGenerated from {len(results)} result files. GPU: {', '.join(gpus)} · "
            f"engine version: {', '.join(versions)} · lab commit: {', '.join(shas)}.\n\n")

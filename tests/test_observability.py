"""Every metric used in a dashboard panel or alert must be a documented name, and the generated
dashboard JSON must match build_dashboard.py (so the committed file is never stale)."""

import importlib.util
import json
import re
from pathlib import Path

import yaml

OBS = Path(__file__).resolve().parent.parent / "07-observability-dashboard"
KNOWN = set(re.findall(r"`((?:vllm:|llmgw_|DCGM_)[A-Za-z_:]+)`", (OBS / "METRICS.md").read_text(encoding="utf-8")))
TOKEN = re.compile(r"\b((?:vllm:|llmgw_|DCGM_)[A-Za-z_:]+)")
SUFFIX = re.compile(r"_(bucket|count|sum)$")


def names(expr: str) -> set[str]:
    return {SUFFIX.sub("", n) for n in TOKEN.findall(expr)}


def test_alert_rules_use_documented_metrics():
    rules = yaml.safe_load((OBS / "prometheus" / "rules.yml").read_text(encoding="utf-8"))
    used = set().union(*(names(r["expr"]) for g in rules["groups"] for r in g["rules"]))
    assert used and used <= KNOWN, used - KNOWN
    assert all("runbook" in r["annotations"] for g in rules["groups"] for r in g["rules"])


def test_dashboard_uses_documented_metrics_and_is_up_to_date():
    spec = importlib.util.spec_from_file_location("build_dashboard", OBS / "build_dashboard.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    committed = json.loads((OBS / "grafana" / "dashboards" / "llm-serving.json").read_text(encoding="utf-8"))
    assert committed == mod.build(), "run 07-observability-dashboard/build_dashboard.py"
    used = set().union(*(names(t["expr"]) for p in committed["panels"] for t in p.get("targets", [])))
    assert used <= KNOWN, used - KNOWN


def test_runbook_has_a_section_per_paging_alert():
    runbook = (OBS / "RUNBOOK.md").read_text(encoding="utf-8").lower()
    rules = yaml.safe_load((OBS / "prometheus" / "rules.yml").read_text(encoding="utf-8"))
    for r in rules["groups"][0]["rules"]:
        anchor = r["annotations"]["runbook"].split("#")[1]
        heading = anchor.replace("-", " ")
        assert heading.split(" ", 1)[1] in runbook.replace("-", " "), anchor

"""Runs every project's runner and report in --quick mode against the mock engine (and the mock
Anthropic API), then asserts the invariants each design promises. A plumbing test: the numbers are
simulated and never reported.

  python scripts/smoke_mock.py [--only 03 08]
"""

import argparse
import json
import os
import shutil
import socket
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import httpx

LAB = Path(__file__).resolve().parent.parent
PY = sys.executable
MOCK = "{python} -m common.mock_vllm --port {port} --model {model} %s {args}"


def port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def sh(*args, timeout=900):
    print("$", " ".join(str(a) for a in args), flush=True)
    r = subprocess.run([PY, *map(str, args)], cwd=LAB, timeout=timeout, capture_output=True, text=True)
    if r.returncode:
        print(r.stdout[-3000:], r.stderr[-5000:])
        raise SystemExit(f"failed: {args[0]}")
    return r.stdout


def mock(model: str, extra: str = "") -> tuple[subprocess.Popen, str]:
    p = port()
    proc = subprocess.Popen([PY, "-m", "common.mock_vllm", "--port", str(p), "--model", model, *extra.split()],
                            cwd=LAB, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    root = f"http://127.0.0.1:{p}"
    for _ in range(100):
        try:
            httpx.get(f"{root}/version", timeout=1)
            return proc, root
        except httpx.HTTPError:
            time.sleep(0.2)
    raise RuntimeError("mock did not start")


def latest(d: Path, name: str) -> dict:
    files = sorted(d.glob(f"*_{name}.json"))
    assert files, f"no result {name} in {d}"
    return json.loads(files[-1].read_text())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", nargs="*")
    a = ap.parse_args()
    want = lambda p: not a.only or p in a.only  # noqa: E731
    tmp = Path(tempfile.mkdtemp(prefix="lab-smoke-"))
    procs = []
    try:
        if want("01"):
            proc, root = mock("mock-model")
            procs.append(proc)
            sh("01-serving-baseline/run.py", "--root", root, "--model", "mock-model", "--label", "mock", "--quick",
               "--only", "concurrency", "--results-dir", tmp / "01")
            sh("01-serving-baseline/report.py", "--results-dir", tmp / "01", "--out", tmp / "01/out")
            r = latest(tmp / "01", "mock_concurrency_4")
            assert r["aggregate"]["output_tok_per_s"]["median"] > 0
        if want("02"):
            sh("02-quantization-comparison/run.py", "--quick", "--only", "bf16", "awq-int4", "--port", port(),
               "--template", MOCK % "", "--results-dir", tmp / "02")
            sh("02-quantization-comparison/report.py", "--results-dir", tmp / "02", "--out", tmp / "02/out")
            assert "Where quality degrades" in (tmp / "02/out/REPORT.md").read_text(encoding="utf-8")
        if want("03"):
            sh("03-prefix-caching/run.py", "--quick", "--model", "mock-model", "--port", port(),
               "--template", MOCK % "--kv-tokens 500000", "--workloads", "w1-shared-system", "w4-unique-prefix",
               "--results-dir", tmp / "03")
            sh("03-prefix-caching/report.py", "--results-dir", tmp / "03", "--out", tmp / "03/out")
            w1 = latest(tmp / "03", "B-on_w1-shared-system_c1")["aggregate"]["prefix_cache_hit_rate"]["median"]
            w4 = [latest(tmp / "03", f"B-on_w4-unique-prefix_c{c}")["aggregate"]["prefix_cache_hit_rate"]["median"]
                  for c in (1, 8)]
            assert w1 > 0.5 and max(w4) < 0.05, (w1, w4)  # shared prefix hits; the control never does, at any level
        if want("06"):
            sh("06-load-stress-test/run.py", "tune", "--quick", "--model", "mock-model", "--port", port(),
               "--only", "default", "--template", MOCK % "--max-num-seqs 4", "--rates", "1", "8", "64",
               "--step-s", "6", "--ttft-slo", "0.3", "--results-dir", tmp / "06")
            sh("06-load-stress-test/report.py", "--results-dir", tmp / "06", "--out", tmp / "06/out")
            ramp = latest(tmp / "06", "default_ramp_mix")
            assert ramp["steps"][-1]["ttft_p95_ms"] > ramp["steps"][0]["ttft_p95_ms"]  # overload is visible
        if any(want(p) for p in ("04", "08")):
            ps, small = mock("small-m", "--tpot-ms 20 --max-num-seqs 4")
            pl, large = mock("large-m", "--tpot-ms 40")
            procs += [ps, pl]
            common = ["--quick", "--small-url", small, "--small-model", "small-m", "--large-url", large,
                      "--large-model", "large-m", "--gateway-port", port()]
            if want("04"):
                sh("04-two-model-routing/run.py", *common, "--experiments", "policies", "fallback",
                   "--results-dir", tmp / "04")
                sh("04-two-model-routing/report.py", "--results-dir", tmp / "04", "--out", tmp / "04/out")
                p0, p3 = latest(tmp / "04", "policy_P0-all-large"), latest(tmp / "04", "policy_P3-length-task")
                assert p0["served_by"] == {"large": p0["n"]} and 0 < p3["served_by"].get("small", 0) < p3["n"]
                assert latest(tmp / "04", "fallback_fallback")["fallback_share"] > 0
            if want("08"):
                sh("08-hybrid-escalation/run.py", *common, "--experiments", "compare", "cap", "kill",
                   "--results-dir", tmp / "08")
                sh("08-hybrid-escalation/report.py", "--results-dir", tmp / "08", "--out", tmp / "08/out")
                cap, kill = latest(tmp / "08", "cap"), latest(tmp / "08", "kill")
                assert not cap["overshoot"] and cap["blocked"] > 0 and cap["escalated"] > 0 and cap["errors"] == 0
                assert kill["escalated_after_toggle"] == 0 and kill["escalated_before_toggle"] > 0
        if want("05"):
            sh("05-cost-per-token/run.py", "--quick", "--small-model", "small-m", "--large-model", "large-m",
               "--small-template", MOCK % "--tpot-ms 20 --max-num-seqs 8",
               "--large-template", MOCK % "--tpot-ms 40 --max-num-seqs 8 --prefill-ms-per-1k 200",
               "--small-port", port(), "--large-port", port(), "--gateway-port", port(), "--configs", "C0", "C3",
               "--busy-rate", "3", "--quiet-rate", "1", "--duration-s", "8", "--sat-concurrency", "16",
               "--gpu-usd-per-hour", "1.0", "--results-dir", tmp / "05")
            sh("05-cost-per-token/report.py", "--results-dir", tmp / "05", "--out", tmp / "05/out")
            assert latest(tmp / "05", "C3_saturation")["totals"]["cached"] > 0
        if want("09"):
            sh("09-mini-control-plane/run.py", "--quick", "--runs", "control-plane", "--small-model", "small-m",
               "--large-model", "large-m", "--small-template", MOCK % "--tpot-ms 20 --max-num-seqs 16",
               "--large-template", MOCK % "--tpot-ms 40 --max-num-seqs 16", "--small-port", port(),
               "--large-port", port(), "--gateway-port", port(), "--knee", "3", "--hours", "1.5",
               "--chaos-at-s", "30", "--chaos-duration-s", "10", "--gpu-usd-per-hour", "1.0",
               "--results-dir", tmp / "09")
            sh("09-mini-control-plane/report.py", "--results-dir", tmp / "09", "--out", tmp / "09/out")
            cp = latest(tmp / "09", "control-plane")
            decs = [json.loads(x) for x in Path(cp["decision_log"]).read_text().splitlines()]
            assert len(decs) == cp["summary"]["requests"]  # ledgers reconcile
            assert [e["event"] for e in cp["chaos"]] == ["kill_small", "restart_small", "small_ready"]
        print(f"\nSMOKE OK ({tmp})")
    finally:
        for p in procs:
            p.terminate()
        if os.getenv("CI"):
            shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    main()

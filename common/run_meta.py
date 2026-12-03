"""Metadata saved with every result, so numbers can be traced to exactly what produced them."""

import os
import platform
import shutil
import subprocess
import time
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parent.parent


def _cmd(args: list[str]) -> str | None:
    try:
        return subprocess.run(args, capture_output=True, text=True, timeout=15, cwd=ROOT).stdout.strip() or None
    except (OSError, subprocess.TimeoutExpired):
        return None


def gpu_info() -> list[dict]:
    if not shutil.which("nvidia-smi"):
        return []
    out = _cmd(["nvidia-smi", "--query-gpu=name,memory.total,driver_version,compute_cap", "--format=csv,noheader"])
    gpus = []
    for line in (out or "").splitlines():
        name, mem, drv, cc = [x.strip() for x in line.split(",")]
        gpus.append({"name": name, "memory_total": mem, "driver": drv, "compute_cap": cc})
    return gpus


def server_info(root_url: str | None) -> dict:
    if not root_url:
        return {}
    info = {}
    try:
        info["version"] = httpx.get(f"{root_url}/version", timeout=5).json().get("version")
    except (httpx.HTTPError, ValueError):
        info["version"] = None
    try:
        info["models"] = [m["id"] for m in httpx.get(f"{root_url}/v1/models", timeout=5).json()["data"]]
    except (httpx.HTTPError, ValueError, KeyError):
        info["models"] = None
    return info


def collect(root_url: str | None = None, server_cmd: str | None = None, gpu_usd_per_hour: float | None = None,
            extra: dict | None = None) -> dict:
    return {
        "time_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "git_sha": _cmd(["git", "rev-parse", "--short", "HEAD"]),
        "git_dirty": bool(_cmd(["git", "status", "--porcelain"])),
        "host": platform.node(), "python": platform.python_version(),
        "gpus": gpu_info(),
        "gpu_usd_per_hour": gpu_usd_per_hour if gpu_usd_per_hour is not None else
        (float(os.environ["GPU_USD_PER_HOUR"]) if os.environ.get("GPU_USD_PER_HOUR") else None),
        "server": {**server_info(root_url), "command": server_cmd},
        **(extra or {}),
    }

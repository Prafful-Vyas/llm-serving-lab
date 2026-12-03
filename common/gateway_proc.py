"""Runs the llm-inference-gateway (a sibling checkout, GATEWAY_DIR) with a generated config.

The gateway lives in its own repository; projects 04, 05, 08 and 09 drive it as a process so the
measured path is exactly what would be deployed.
"""

import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import httpx
import yaml

LAB = Path(__file__).resolve().parent.parent
GATEWAY_DIR = Path(os.getenv("GATEWAY_DIR", LAB.parent / "llm-inference-gateway"))


class Gateway:
    def __init__(self, config: dict, port: int = 8080, log_path: str | Path | None = None, env: dict | None = None):
        self.config, self.port, self.env = config, port, env or {}
        self.log_path = Path(log_path) if log_path else Path(tempfile.gettempdir()) / f"gateway-{port}.log"
        self.root = f"http://127.0.0.1:{port}"
        self.proc = None

    def __enter__(self):
        if not (GATEWAY_DIR / "gateway" / "app.py").exists():
            raise FileNotFoundError(f"llm-inference-gateway not found at {GATEWAY_DIR}; set GATEWAY_DIR")
        cfg_file = Path(tempfile.mkstemp(suffix=".yaml", prefix="gw-")[1])
        cfg_file.write_text(yaml.safe_dump(self.config, sort_keys=False), encoding="utf-8")
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        self._log = open(self.log_path, "w", encoding="utf-8")
        env = {**os.environ, **self.env, "GATEWAY_CONFIG": str(cfg_file)}
        self.proc = subprocess.Popen([sys.executable, "-m", "uvicorn", "gateway.app:create_app_from_env", "--factory",
                                      "--port", str(self.port), "--log-level", "warning"],
                                     cwd=GATEWAY_DIR, env=env, stdout=self._log, stderr=subprocess.STDOUT)
        for _ in range(120):
            if self.proc.poll() is not None:
                raise RuntimeError(f"gateway exited; see {self.log_path}")
            try:
                if httpx.get(f"{self.root}/v1/models", timeout=2).status_code == 200:
                    return self
            except httpx.HTTPError:
                pass
            time.sleep(0.5)
        raise TimeoutError(f"gateway not ready; see {self.log_path}")

    def __exit__(self, *exc):
        if self.proc and self.proc.poll() is None:
            self.proc.terminate()
            try:
                self.proc.wait(timeout=20)
            except subprocess.TimeoutExpired:
                self.proc.kill()
        self._log.close()

    def metrics_text(self) -> str:
        return httpx.get(f"{self.root}/metrics", timeout=10).text

    def admin(self, path: str, payload: dict | None = None) -> dict:
        key = self.env.get("GATEWAY_ADMIN_KEY", os.getenv("GATEWAY_ADMIN_KEY", ""))
        if payload is None:
            return httpx.get(f"{self.root}{path}", timeout=10).json()
        return httpx.post(f"{self.root}{path}", json=payload, headers={"x-admin-key": key}, timeout=10).json()


def two_model_config(small_url: str, small_model: str, large_url: str, large_model: str, *, rules: list[dict],
                     default: str, decision_log: str | None = None, first_token_timeout_s: float = 30,
                     fallback: dict | None = None, escalation: dict | None = None,
                     tokenizer_url: str | None = None, max_inflight: int = 64) -> dict:
    cfg = {
        "backends": [
            {"name": "small", "url": f"{small_url}/v1", "model": small_model, "max_inflight": max_inflight,
             "first_token_timeout_s": first_token_timeout_s, "timeout_s": 600},
            {"name": "large", "url": f"{large_url}/v1", "model": large_model, "max_inflight": max_inflight,
             "first_token_timeout_s": max(first_token_timeout_s, 60), "timeout_s": 600},
        ],
        "models": {"small": ["small"], "large": ["large"]},
        "routing": {"default": default, "rules": rules,
                    "fallback": fallback if fallback is not None else {"small": ["large"], "large": ["small"]}},
        "circuit_breaker": {"failures": 3, "cooldown_s": 30},
    }
    if tokenizer_url:
        cfg["routing"]["tokenizer_url"] = tokenizer_url
    if decision_log:
        cfg["decision_log"] = decision_log
    if escalation:
        cfg["escalation"] = escalation
    return cfg

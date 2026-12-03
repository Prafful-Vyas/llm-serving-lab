"""Starts and stops a serving engine for one configuration, so sweeps over launch flags
(quantization variants, prefix caching on/off, scheduler limits) run unattended.

The launch command is a template, which keeps this engine- and environment-agnostic:
  native vLLM  : "vllm serve {model} --port {port} {args}"
  docker (CPU) : "docker run --rm --name {name} -p {port}:8000 --shm-size=4g ... vllm/vllm-openai-cpu:<tag> serve {model} {args}"
  SGLang       : "python -m sglang.launch_server --model-path {model} --port {port} {args}"
  mock (tests) : "{python} -m common.mock_vllm --port {port} --model {model} {args}"
"""

import re
import shlex
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import httpx

KV_TOKENS = re.compile(r"(?:GPU|CPU) KV cache size:\s*([\d,]+)\s*tokens")
MAX_CONC = re.compile(r"Maximum concurrency for ([\d,]+) tokens per request:\s*([\d.]+)x")
WEIGHTS = re.compile(r"Model loading took ([\d.]+) ?GiB")
KERNEL = re.compile(r"(Using \w+ kernel[^\n]*|Using \w+ backend[^\n]*|quantization[^\n]*kernel[^\n]*)", re.I)


@dataclass
class ServerConfig:
    name: str
    model: str
    args: str = ""
    port: int = 8000
    template: str = "vllm serve {model} --port {port} {args}"
    stop_template: str | None = None   # e.g. "docker stop {name}"; default: terminate the process
    startup_timeout_s: float = 1800

    def command(self) -> str:
        return self.template.format(model=self.model, port=self.port, args=self.args, name=self.name,
                                    python=sys.executable.replace("\\", "/"))


class Server:
    def __init__(self, cfg: ServerConfig, log_path: str | Path):
        self.cfg, self.log_path = cfg, Path(log_path)
        self.proc = None
        self.root = f"http://127.0.0.1:{cfg.port}"

    def __enter__(self):
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        self._log = open(self.log_path, "w", encoding="utf-8")
        self.proc = subprocess.Popen(shlex.split(self.cfg.command()), stdout=self._log, stderr=subprocess.STDOUT)
        deadline = time.time() + self.cfg.startup_timeout_s
        while time.time() < deadline:
            if self.proc.poll() is not None:
                raise RuntimeError(f"server exited early (code {self.proc.returncode}); see {self.log_path}")
            try:
                if httpx.get(f"{self.root}/v1/models", timeout=3).status_code == 200:
                    return self
            except httpx.HTTPError:
                pass
            time.sleep(3)
        self.__exit__()
        raise TimeoutError(f"server not ready in {self.cfg.startup_timeout_s}s; see {self.log_path}")

    def __exit__(self, *exc):
        if self.cfg.stop_template:
            subprocess.run(shlex.split(self.cfg.stop_template.format(name=self.cfg.name)), capture_output=True)
        if self.proc and self.proc.poll() is None:
            self.proc.terminate()
            try:
                self.proc.wait(timeout=60)
            except subprocess.TimeoutExpired:
                self.proc.kill()
        self._log.close()

    def startup_facts(self) -> dict:
        return parse_startup_log(self.log_path.read_text(encoding="utf-8", errors="replace"))


def parse_startup_log(text: str) -> dict:
    kv = KV_TOKENS.search(text)
    conc = MAX_CONC.search(text)
    w = WEIGHTS.search(text)
    return {"kv_cache_tokens": int(kv.group(1).replace(",", "")) if kv else None,
            "max_concurrency_at_len": {"tokens": int(conc.group(1).replace(",", "")), "x": float(conc.group(2))}
            if conc else None,
            "weights_gib": float(w.group(1)) if w else None,
            "kernel_lines": sorted(set(m.group(1).strip() for m in KERNEL.finditer(text)))[:10]}

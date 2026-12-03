"""Samples GPU utilisation, memory and power once a second into a CSV while a run is going.
No-op (empty CSV) where nvidia-smi is missing, e.g. CPU CI runs."""

import shutil
import subprocess
import threading
import time
from pathlib import Path

QUERY = "timestamp,index,utilization.gpu,memory.used,memory.total,power.draw,temperature.gpu"


class GpuSampler:
    def __init__(self, path: str | Path, interval_s: float = 1.0):
        self.path, self.interval = Path(path), interval_s
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self.available = shutil.which("nvidia-smi") is not None

    def _run(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with open(self.path, "w", encoding="utf-8") as f:
            f.write(QUERY.replace(".", "_") + "\n")
            while self.available and not self._stop.is_set():
                try:
                    out = subprocess.run(["nvidia-smi", f"--query-gpu={QUERY}", "--format=csv,noheader,nounits"],
                                         capture_output=True, text=True, timeout=5).stdout
                    f.write(out)
                    f.flush()
                except (OSError, subprocess.TimeoutExpired):
                    pass
                self._stop.wait(self.interval)

    def __enter__(self):
        self._thread.start()
        return self

    def __exit__(self, *exc):
        self._stop.set()
        self._thread.join(timeout=10)


def summarize(path: str | Path) -> dict:
    """Mean/max utilisation and peak memory per GPU index."""
    rows = [line.split(",") for line in Path(path).read_text(encoding="utf-8").splitlines()[1:] if line.strip()]
    out = {}
    for r in rows:
        idx = r[1].strip()
        g = out.setdefault(idx, {"util": [], "mem": [], "power": []})
        for key, col in (("util", 2), ("mem", 3), ("power", 5)):
            try:
                g[key].append(float(r[col]))
            except ValueError:
                pass
    return {i: {"util_mean": round(sum(g["util"]) / len(g["util"]), 1) if g["util"] else None,
                "util_max": max(g["util"], default=None), "mem_used_max_mib": max(g["mem"], default=None),
                "power_mean_w": round(sum(g["power"]) / len(g["power"]), 1) if g["power"] else None,
                "samples": len(g["util"])} for i, g in out.items()}

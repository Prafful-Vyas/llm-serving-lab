"""One JSON file per run (schema in RESULTS_SCHEMA.md); reports are built only from these."""

import json
import re
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def save(project: str, name: str, payload: dict, results_dir: str | Path | None = None) -> Path:
    out_dir = Path(results_dir) if results_dir else ROOT / project / "results"
    out_dir.mkdir(parents=True, exist_ok=True)
    slug = re.sub(r"[^A-Za-z0-9_.-]+", "_", name)
    path = out_dir / f"{time.strftime('%Y%m%dT%H%M%S')}_{slug}.json"
    path.write_text(json.dumps({"project": project, "name": name, **payload}, indent=2, default=str), encoding="utf-8")
    return path


def load_all(project: str, results_dir: str | Path | None = None) -> list[dict]:
    d = Path(results_dir) if results_dir else ROOT / project / "results"
    return [json.loads(p.read_text(encoding="utf-8")) for p in sorted(d.glob("*.json"))]

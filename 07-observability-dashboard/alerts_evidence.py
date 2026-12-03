"""Polls Prometheus for alert state changes during a fire drill and saves them as evidence.

  python 07-observability-dashboard/alerts_evidence.py --prometheus http://localhost:9090 --watch 900
"""

import argparse
import json
import time
from pathlib import Path

import httpx

HERE = Path(__file__).resolve().parent


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prometheus", default="http://localhost:9090")
    ap.add_argument("--watch", type=float, default=600, help="seconds")
    ap.add_argument("--interval", type=float, default=15)
    a = ap.parse_args()
    seen, events = {}, []
    end = time.time() + a.watch
    while time.time() < end:
        alerts = httpx.get(f"{a.prometheus}/api/v1/alerts", timeout=10).json()["data"]["alerts"]
        current = {(x["labels"]["alertname"], json.dumps(x["labels"], sort_keys=True)): x["state"] for x in alerts}
        for key, state in current.items():
            if seen.get(key) != state:
                events.append({"t": time.strftime("%Y-%m-%dT%H:%M:%S"), "alert": key[0], "state": state,
                               "labels": json.loads(key[1])})
                print(events[-1], flush=True)
        for key in set(seen) - set(current):
            events.append({"t": time.strftime("%Y-%m-%dT%H:%M:%S"), "alert": key[0], "state": "resolved"})
            print(events[-1], flush=True)
        seen = current
        time.sleep(a.interval)
    out = HERE / "results" / f"alerts_{time.strftime('%Y%m%dT%H%M%S')}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(events, indent=2))
    print(f"saved {len(events)} events -> {out}")


if __name__ == "__main__":
    main()

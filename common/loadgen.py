"""Streaming load generator for OpenAI-compatible endpoints (vLLM, SGLang, the gateway).

Two modes:
  closed loop  --concurrency N        N requests always in flight (the server's speed sets the rate)
  open loop    --rate R | --schedule  Poisson arrivals at R req/s regardless of how the server copes,
                                      which is what exposes queueing (projects 06 and 09)

Every request is recorded (TTFT, TPOT, e2e, tokens incl. cached prompt tokens, status, routing
headers) to a JSONL file; a summary with percentiles and SLO goodput is returned and printed.

  python -m common.loadgen --url http://127.0.0.1:8000/v1 --model M --workload wl.jsonl \
      --rate 4 --duration 300 --out results/run
"""

import argparse
import asyncio
import json
import random
import time
from dataclasses import dataclass, field
from pathlib import Path

import httpx

from common.stats import pct
from common.workloads import load_jsonl


@dataclass
class Slo:
    ttft_s: float = 1.0
    tpot_s: float = 0.06

    def met(self, r: dict) -> bool:
        return r["ok"] and r["ttft"] <= self.ttft_s and (r["tpot"] is None or r["tpot"] <= self.tpot_s)


@dataclass
class LoadSpec:
    url: str
    model: str
    items: list[dict]
    concurrency: int | None = None            # closed loop
    schedule: list[tuple[float, float]] | None = None  # open loop: [(seconds, req/s), ...]
    requests: int | None = None               # closed loop: total requests (default 4x concurrency, >= 64)
    max_tokens: int | None = None             # override per-item max_tokens
    ignore_eos: bool = False
    timeout_s: float = 600
    max_outstanding: int = 2000               # open loop safety valve (counted as client_dropped)
    headers: dict = field(default_factory=dict)
    seed: int = 0
    warmup: int = 2
    shuffle: bool = False


async def _one(client: httpx.AsyncClient, spec: LoadSpec, item: dict, t0: float) -> dict:
    body = {"model": spec.model, "messages": item["messages"], "stream": True, "temperature": 0,
            "max_tokens": spec.max_tokens or item.get("max_tokens", 256),
            "stream_options": {"include_usage": True}}
    if spec.ignore_eos:
        body["ignore_eos"] = True  # vLLM extension: always produce max_tokens
    if item.get("response_format"):
        body["response_format"] = item["response_format"]
    headers = {**spec.headers, **item.get("headers", {}), "x-request-class": item.get("class", "default")}
    start = time.perf_counter()
    rec = {"id": item.get("id"), "class": item.get("class", "default"), "t_send": start - t0, "ok": False,
           "status": None, "ttft": None, "tpot": None, "e2e": None, "prompt_tokens": 0, "cached_tokens": 0,
           "completion_tokens": 0, "backend": None, "route_model": None, "route_reason": None,
           "escalated": None, "text": None}
    first = None
    parts = []
    usage = None
    if item.get("stream") is False:  # non-streamed request (e.g. JSON-mode traffic, which E3 validates)
        body["stream"] = False
        body.pop("stream_options")
        try:
            r = await client.post("/chat/completions", json=body, headers=headers)
        except httpx.HTTPError as e:
            rec.update(status=type(e).__name__, e2e=time.perf_counter() - start)
            return rec
        end = time.perf_counter()
        rec.update(status=r.status_code, e2e=end - start, backend=r.headers.get("x-gateway-backend"),
                   route_model=r.headers.get("x-gateway-model"), route_reason=r.headers.get("x-gateway-route-reason"),
                   escalated=r.headers.get("x-gateway-escalated"))
        if r.status_code != 200:
            return rec
        data = r.json()
        u = data.get("usage") or {}
        rec.update(ok=True, ttft=end - start, text=data["choices"][0]["message"].get("content"),
                   prompt_tokens=u.get("prompt_tokens", 0), completion_tokens=u.get("completion_tokens", 0),
                   cached_tokens=((u.get("prompt_tokens_details") or {}).get("cached_tokens") or 0))
        return rec
    try:
        async with client.stream("POST", "/chat/completions", json=body, headers=headers) as r:
            rec["status"] = r.status_code
            rec["backend"] = r.headers.get("x-gateway-backend")
            rec["route_model"] = r.headers.get("x-gateway-model")
            rec["route_reason"] = r.headers.get("x-gateway-route-reason")
            rec["escalated"] = r.headers.get("x-gateway-escalated")
            if r.status_code != 200:
                await r.aread()
                rec["e2e"] = time.perf_counter() - start
                return rec
            async for line in r.aiter_lines():
                if not line.startswith("data:"):
                    continue
                data = line[5:].strip()
                if data == "[DONE]":
                    break
                chunk = json.loads(data)
                if "error" in chunk:
                    rec["status"] = "stream_error"
                    rec["e2e"] = time.perf_counter() - start
                    return rec
                if chunk.get("usage"):
                    usage = chunk["usage"]
                for c in chunk.get("choices") or []:
                    piece = (c.get("delta") or {}).get("content")
                    if piece:
                        if first is None:
                            first = time.perf_counter()
                        parts.append(piece)
    except httpx.HTTPError as e:
        rec["status"] = type(e).__name__
        rec["e2e"] = time.perf_counter() - start
        return rec
    end = time.perf_counter()
    usage = usage or {}
    n = usage.get("completion_tokens", 0)
    rec.update(ok=True, e2e=end - start, ttft=(first or end) - start, text="".join(parts),
               prompt_tokens=usage.get("prompt_tokens", 0), completion_tokens=n,
               cached_tokens=((usage.get("prompt_tokens_details") or {}).get("cached_tokens") or 0),
               tpot=(end - first) / (n - 1) if first and n > 1 else None)
    return rec


def _client(spec: LoadSpec) -> httpx.AsyncClient:
    limits = httpx.Limits(max_connections=spec.max_outstanding + 10, max_keepalive_connections=500)
    return httpx.AsyncClient(base_url=spec.url, timeout=spec.timeout_s, limits=limits)


def _items(spec: LoadSpec):
    order = list(spec.items)
    if spec.shuffle:
        random.Random(spec.seed).shuffle(order)
    i = 0
    while True:
        yield order[i % len(order)]
        i += 1


async def run(spec: LoadSpec) -> tuple[list[dict], float]:
    """Returns (records, wall seconds of the measured window)."""
    async with _client(spec) as client:
        it = _items(spec)
        for _ in range(spec.warmup):
            await _one(client, spec, next(it), time.perf_counter())
        t0 = time.perf_counter()
        if spec.schedule:
            records = await _open_loop(client, spec, it, t0)
        else:
            records = await _closed_loop(client, spec, it, t0)
        return records, time.perf_counter() - t0


async def _closed_loop(client, spec: LoadSpec, it, t0) -> list[dict]:
    c = spec.concurrency or 1
    total = spec.requests or max(64, 4 * c)
    queue = [next(it) for _ in range(total)]
    out = []

    async def worker():
        while queue:
            out.append(await _one(client, spec, queue.pop(), t0))
    await asyncio.gather(*[worker() for _ in range(c)])
    return out


async def _open_loop(client, spec: LoadSpec, it, t0) -> list[dict]:
    rng = random.Random(spec.seed)
    tasks, dropped = [], []
    now = 0.0
    for seg_len, rate in spec.schedule:
        seg_end = now + seg_len
        while rate > 0:
            now += rng.expovariate(rate)
            if now >= seg_end:
                break
            delay = t0 + now - time.perf_counter()
            if delay > 0:
                await asyncio.sleep(delay)
            if sum(not t.done() for t in tasks) >= spec.max_outstanding:
                dropped.append({"id": None, "class": "client_dropped", "t_send": now, "ok": False,
                                "status": "client_dropped", "ttft": None, "tpot": None, "e2e": None})
                continue
            tasks.append(asyncio.create_task(_one(client, spec, next(it), t0)))
        now = seg_end
    return list(await asyncio.gather(*tasks)) + dropped


def summarize(records: list[dict], wall_s: float, slo: Slo | None = None) -> dict:
    slo = slo or Slo()
    ok = [r for r in records if r["ok"]]
    out_tok = sum(r["completion_tokens"] for r in ok)
    in_tok = sum(r["prompt_tokens"] for r in ok)
    cached = sum(r.get("cached_tokens", 0) for r in ok)
    s = {
        "requests": len(records), "ok": len(ok), "errors": len(records) - len(ok),
        "error_rate": round((len(records) - len(ok)) / len(records), 4) if records else 0,
        "wall_s": round(wall_s, 2), "req_per_s": round(len(ok) / wall_s, 3) if wall_s else 0,
        "output_tok_per_s": round(out_tok / wall_s, 1) if wall_s else 0,
        "prompt_tokens": in_tok, "completion_tokens": out_tok, "cached_prompt_tokens": cached,
        "ttft_p50_ms": round(pct([r["ttft"] for r in ok], .5) * 1000, 1),
        "ttft_p95_ms": round(pct([r["ttft"] for r in ok], .95) * 1000, 1),
        "ttft_p99_ms": round(pct([r["ttft"] for r in ok], .99) * 1000, 1),
        "tpot_p50_ms": round(pct([r["tpot"] for r in ok], .5) * 1000, 2),
        "tpot_p95_ms": round(pct([r["tpot"] for r in ok], .95) * 1000, 2),
        "e2e_p50_s": round(pct([r["e2e"] for r in ok], .5), 3),
        "e2e_p95_s": round(pct([r["e2e"] for r in ok], .95), 3),
        "goodput_req_per_s": round(sum(slo.met(r) for r in records) / wall_s, 3) if wall_s else 0,
        "slo": {"ttft_s": slo.ttft_s, "tpot_s": slo.tpot_s},
    }
    status = {}
    for r in records:
        if not r["ok"]:
            status[str(r["status"])] = status.get(str(r["status"]), 0) + 1
    s["error_kinds"] = status
    for key in ("backend", "route_reason", "escalated"):
        counts = {}
        for r in ok:
            if r.get(key):
                counts[r[key]] = counts.get(r[key], 0) + 1
        if counts:
            s[f"by_{key}"] = counts
    return s


def write_records(records: list[dict], path: str | Path) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r) + "\n")


def parse_schedule(text: str) -> list[tuple[float, float]]:
    """'60:1,120:4,60:8' -> [(60, 1), (120, 4), (60, 8)] (seconds:req_per_s)."""
    return [(float(a), float(b)) for a, b in (seg.split(":") for seg in text.split(","))]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--workload", required=True, help="JSONL from common.workloads")
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--concurrency", type=int)
    g.add_argument("--rate", type=float)
    g.add_argument("--schedule", help="seconds:rate,... (open loop)")
    ap.add_argument("--duration", type=float, default=300, help="open loop with --rate")
    ap.add_argument("--requests", type=int)
    ap.add_argument("--max-tokens", type=int)
    ap.add_argument("--ignore-eos", action="store_true")
    ap.add_argument("--ttft-slo", type=float, default=1.0)
    ap.add_argument("--tpot-slo", type=float, default=0.06)
    ap.add_argument("--out", help="path prefix: writes <out>.records.jsonl and <out>.summary.json")
    a = ap.parse_args()
    schedule = parse_schedule(a.schedule) if a.schedule else ([(a.duration, a.rate)] if a.rate else None)
    spec = LoadSpec(url=a.url, model=a.model, items=load_jsonl(a.workload), concurrency=a.concurrency,
                    schedule=schedule, requests=a.requests, max_tokens=a.max_tokens, ignore_eos=a.ignore_eos)
    records, wall = asyncio.run(run(spec))
    summary = summarize(records, wall, Slo(a.ttft_slo, a.tpot_slo))
    print(json.dumps(summary, indent=2))
    if a.out:
        write_records(records, f"{a.out}.records.jsonl")
        Path(f"{a.out}.summary.json").write_text(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()

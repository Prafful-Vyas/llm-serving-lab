"""A vLLM look-alike for testing the lab's runners and reports without a GPU.

It is a *simulator*, not a benchmark target: prefill time scales with uncached prompt tokens,
a block-level LRU prefix cache produces real hit/miss counters, requests above max_num_seqs
queue (num_requests_waiting), decode slows slightly as the batch grows, and /metrics uses
vLLM's metric names. Numbers it produces must never appear in a results table.

  python -m common.mock_vllm --port 8000 --max-num-seqs 32 --kv-tokens 60000
"""

import argparse
import asyncio
import hashlib
import json
import time
from collections import OrderedDict

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, PlainTextResponse, StreamingResponse

BLOCK = 16           # tokens per KV block, as in vLLM
CHARS_PER_TOKEN = 4  # the mock's "tokenizer"


def tokens_of(text: str) -> int:
    return max(1, len(text) // CHARS_PER_TOKEN)


def render(messages: list[dict]) -> str:
    return "".join(f"<|{m['role']}|>{m.get('content', '')}" for m in messages)


class Engine:
    def __init__(self, max_num_seqs=32, kv_tokens=60000, prefix_caching=True, prefill_ms_per_1k=40.0,
                 tpot_ms=20.0, base_ttft_ms=15.0, model="mock-model"):
        self.max_num_seqs, self.kv_blocks, self.prefix_caching = max_num_seqs, kv_tokens // BLOCK, prefix_caching
        self.prefill_ms_per_1k, self.tpot_ms, self.base_ttft_ms, self.model = prefill_ms_per_1k, tpot_ms, base_ttft_ms, model
        self.cache: OrderedDict[str, None] = OrderedDict()
        self.slots = asyncio.Semaphore(max_num_seqs)
        self.running = self.waiting = 0
        self.c = {"prefix_cache_queries": 0, "prefix_cache_hits": 0, "prompt_tokens": 0, "generation_tokens": 0,
                  "preemptions": 0, "requests": 0}
        self.ttft_obs: list[float] = []

    def cached_tokens(self, text: str) -> tuple[int, int]:
        """(prompt tokens, tokens served from cache) using full-block prefix hashes."""
        n = tokens_of(text)
        full = n // BLOCK
        hit_blocks, h = 0, hashlib.sha1()
        keys = []
        for b in range(full):
            h.update(text[b * BLOCK * CHARS_PER_TOKEN:(b + 1) * BLOCK * CHARS_PER_TOKEN].encode())
            keys.append(h.hexdigest())
        if self.prefix_caching:
            for k in keys:
                if k in self.cache:
                    hit_blocks += 1
                    self.cache.move_to_end(k)
                else:
                    break
            for k in keys[hit_blocks:]:
                self.cache[k] = None
            while len(self.cache) > self.kv_blocks:
                self.cache.popitem(last=False)
            self.c["prefix_cache_queries"] += n
            self.c["prefix_cache_hits"] += hit_blocks * BLOCK
        return n, hit_blocks * BLOCK


def create_app(engine: Engine) -> FastAPI:
    app = FastAPI()

    @app.get("/v1/models")
    def models():
        return {"object": "list", "data": [{"id": engine.model, "object": "model"}]}

    @app.get("/version")
    def version():
        return {"version": "mock-0.0"}

    @app.post("/tokenize")
    async def tokenize(request: Request):
        body = await request.json()
        text = body.get("prompt") if "prompt" in body else render(body.get("messages", []))
        n = tokens_of(text)
        return {"count": n, "max_model_len": 32768, "tokens": list(range(n))}

    @app.post("/v1/chat/completions")
    async def chat(request: Request):
        body = await request.json()
        if body.get("model") != engine.model:
            return JSONResponse({"error": {"message": f"model {body.get('model')} not served"}}, 404)
        prompt = render(body["messages"])
        n_out = int(body.get("max_tokens") or 64)
        stream = bool(body.get("stream"))
        include_usage = bool((body.get("stream_options") or {}).get("include_usage"))
        engine.waiting += 1
        t_arrive = time.perf_counter()
        await engine.slots.acquire()
        engine.waiting -= 1
        engine.running += 1
        n_in, cached = engine.cached_tokens(prompt)
        engine.c["prompt_tokens"] += n_in
        engine.c["requests"] += 1
        prefill_s = (engine.base_ttft_ms + engine.prefill_ms_per_1k * (n_in - cached) / 1000) / 1000
        usage = {"prompt_tokens": n_in, "completion_tokens": n_out, "total_tokens": n_in + n_out,
                 "prompt_tokens_details": {"cached_tokens": cached}}
        base = {"id": f"cmpl-{engine.c['requests']}", "created": int(time.time()), "model": engine.model}

        async def decode():
            try:
                await asyncio.sleep(prefill_s)
                engine.ttft_obs.append(time.perf_counter() - t_arrive)
                for i in range(n_out):
                    if i:
                        await asyncio.sleep(engine.tpot_ms / 1000 * (1 + 0.02 * engine.running))
                    engine.c["generation_tokens"] += 1
                    yield i
            finally:
                engine.running -= 1
                engine.slots.release()

        if not stream:
            async for _ in decode():
                pass
            return {**base, "object": "chat.completion", "usage": usage,
                    "choices": [{"index": 0, "finish_reason": "length",
                                 "message": {"role": "assistant", "content": " ".join(f"t{i}" for i in range(n_out))}}]}

        async def sse():
            async for i in decode():
                delta = {"content": f"t{i} "} if i else {"role": "assistant", "content": "t0 "}
                yield f"data: {json.dumps({**base, 'object': 'chat.completion.chunk', 'choices': [{'index': 0, 'delta': delta}]})}\n\n"
            yield f"data: {json.dumps({**base, 'object': 'chat.completion.chunk', 'choices': [{'index': 0, 'delta': {}, 'finish_reason': 'length'}]})}\n\n"
            if include_usage:
                yield f"data: {json.dumps({**base, 'object': 'chat.completion.chunk', 'choices': [], 'usage': usage})}\n\n"
            yield "data: [DONE]\n\n"
        return StreamingResponse(sse(), media_type="text/event-stream")

    @app.get("/metrics")
    def metrics():
        c = engine.c
        used = min(1.0, (engine.running * 512 / BLOCK) / max(engine.kv_blocks, 1))
        lines = [
            f'vllm:num_requests_running{{model_name="{engine.model}"}} {engine.running}',
            f'vllm:num_requests_waiting{{model_name="{engine.model}"}} {engine.waiting}',
            f'vllm:kv_cache_usage_perc{{model_name="{engine.model}"}} {used}',
            "# TYPE vllm:prefix_cache_queries counter",
            f'vllm:prefix_cache_queries_total{{model_name="{engine.model}"}} {c["prefix_cache_queries"]}',
            "# TYPE vllm:prefix_cache_hits counter",
            f'vllm:prefix_cache_hits_total{{model_name="{engine.model}"}} {c["prefix_cache_hits"]}',
            "# TYPE vllm:prompt_tokens counter",
            f'vllm:prompt_tokens_total{{model_name="{engine.model}"}} {c["prompt_tokens"]}',
            "# TYPE vllm:generation_tokens counter",
            f'vllm:generation_tokens_total{{model_name="{engine.model}"}} {c["generation_tokens"]}',
            "# TYPE vllm:num_preemptions counter",
            f'vllm:num_preemptions_total{{model_name="{engine.model}"}} {c["preemptions"]}',
            "# TYPE vllm:time_to_first_token_seconds histogram",
        ]
        obs = engine.ttft_obs
        for le in (0.02, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0):
            lines.append(f'vllm:time_to_first_token_seconds_bucket{{model_name="{engine.model}",le="{le}"}} '
                         f'{sum(o <= le for o in obs)}')
        lines += [f'vllm:time_to_first_token_seconds_bucket{{model_name="{engine.model}",le="+Inf"}} {len(obs)}',
                  f'vllm:time_to_first_token_seconds_count{{model_name="{engine.model}"}} {len(obs)}',
                  f'vllm:time_to_first_token_seconds_sum{{model_name="{engine.model}"}} {sum(obs)}']
        return PlainTextResponse("\n".join(lines) + "\n")

    return app


def main():
    import uvicorn
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--model", default="mock-model")
    ap.add_argument("--max-num-seqs", type=int, default=32)
    ap.add_argument("--kv-tokens", type=int, default=60000)
    ap.add_argument("--no-enable-prefix-caching", action="store_true")
    ap.add_argument("--tpot-ms", type=float, default=20)
    ap.add_argument("--prefill-ms-per-1k", type=float, default=40)
    a, _unknown = ap.parse_known_args()  # tolerate real vLLM flags passed by sweep templates
    eng = Engine(a.max_num_seqs, a.kv_tokens, not a.no_enable_prefix_caching, a.prefill_ms_per_1k, a.tpot_ms,
                 model=a.model)
    uvicorn.run(create_app(eng), host="127.0.0.1", port=a.port, log_level="warning")


if __name__ == "__main__":
    main()

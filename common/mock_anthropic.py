"""Local stand-in for the Anthropic Messages API (POST /v1/messages, JSON and SSE), so project 08/09
runs and CI exercise the escalation path through the real SDK without spending money.

Point the gateway's SDK at it with ANTHROPIC_BASE_URL=http://127.0.0.1:9100 and any API key.
Results produced against it are plumbing checks only and must never be reported as Claude numbers.

  python -m common.mock_anthropic --port 9100 --latency-ms 400
"""

import argparse
import asyncio
import json
import uuid

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, StreamingResponse


def create_app(latency_ms: float = 300, text: str = "Escalated answer. Answer: 42", fail_rate: float = 0.0) -> FastAPI:
    app = FastAPI()
    app.state.calls = []

    @app.post("/v1/messages")
    async def messages(request: Request):
        body = await request.json()
        app.state.calls.append(body)
        if body.get("temperature") is not None:
            return JSONResponse({"type": "error", "error": {"type": "invalid_request_error",
                                                            "message": "temperature is not supported"}}, 400)
        system = body.get("system") or []
        sys_text = "".join(b.get("text", "") for b in system) if isinstance(system, list) else system
        cached = any(isinstance(b, dict) and b.get("cache_control") for b in system) if isinstance(system, list) else False
        n_sys = len(sys_text) // 4
        n_msg = sum(len(str(m.get("content", ""))) for m in body["messages"]) // 4
        out_text = text
        wants_json = "JSON" in sys_text
        if wants_json:
            out_text = '{"answer": 42}'
        n_out = min(len(out_text) // 4 + 1, body["max_tokens"])
        usage = {"input_tokens": n_msg + (0 if cached else n_sys), "output_tokens": n_out,
                 "cache_read_input_tokens": n_sys if cached and len(app.state.calls) > 1 else 0,
                 "cache_creation_input_tokens": n_sys if cached and len(app.state.calls) == 1 else 0}
        msg_id = f"msg_{uuid.uuid4().hex[:20]}"
        await asyncio.sleep(latency_ms / 1000)
        if not body.get("stream"):
            return {"id": msg_id, "type": "message", "role": "assistant", "model": body["model"],
                    "content": [{"type": "text", "text": out_text}], "stop_reason": "end_turn",
                    "stop_sequence": None, "usage": usage}

        async def events():
            def ev(name, data):
                return f"event: {name}\ndata: {json.dumps(data)}\n\n"
            yield ev("message_start", {"type": "message_start", "message": {
                "id": msg_id, "type": "message", "role": "assistant", "model": body["model"], "content": [],
                "stop_reason": None, "stop_sequence": None, "usage": {**usage, "output_tokens": 1}}})
            yield ev("content_block_start", {"type": "content_block_start", "index": 0,
                                             "content_block": {"type": "text", "text": ""}})
            for piece in [out_text[i:i + 8] for i in range(0, len(out_text), 8)]:
                await asyncio.sleep(0.01)
                yield ev("content_block_delta", {"type": "content_block_delta", "index": 0,
                                                 "delta": {"type": "text_delta", "text": piece}})
            yield ev("content_block_stop", {"type": "content_block_stop", "index": 0})
            yield ev("message_delta", {"type": "message_delta", "delta": {"stop_reason": "end_turn", "stop_sequence": None},
                                       "usage": {"output_tokens": n_out}})
            yield ev("message_stop", {"type": "message_stop"})
        return StreamingResponse(events(), media_type="text/event-stream")

    return app


def main():
    import uvicorn
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=9100)
    ap.add_argument("--latency-ms", type=float, default=300)
    a = ap.parse_args()
    uvicorn.run(create_app(a.latency_ms), host="127.0.0.1", port=a.port, log_level="warning")


if __name__ == "__main__":
    main()

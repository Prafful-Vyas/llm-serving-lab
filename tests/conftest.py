import socket
import threading
import time

import pytest
import uvicorn

from common.mock_vllm import Engine, create_app


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


class ThreadServer(uvicorn.Server):
    def install_signal_handlers(self):
        pass


def start_mock(**engine_kwargs):
    port = free_port()
    engine = Engine(**engine_kwargs)
    server = ThreadServer(uvicorn.Config(create_app(engine), host="127.0.0.1", port=port, log_level="error"))
    threading.Thread(target=server.run, daemon=True).start()
    while not server.started:
        time.sleep(0.02)
    return f"http://127.0.0.1:{port}", engine, server


@pytest.fixture
def mock_engine():
    servers = []

    def make(**kw):
        root, engine, server = start_mock(**kw)
        servers.append(server)
        return root, engine
    yield make
    for s in servers:
        s.should_exit = True

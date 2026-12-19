"""Entry point for the desktop app's bundled server: python -m canopy.server --port 0

Binds to 127.0.0.1 only. With --port 0 it picks a free port and prints `CANOPY_PORT <n>` so the shell
knows where to point its window.
"""
from __future__ import annotations

import argparse
import socket
import sys


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=0)
    a = ap.parse_args()
    port = a.port or free_port()
    print(f"CANOPY_PORT {port}", flush=True)
    import uvicorn

    from canopy.api import app

    uvicorn.run(app, host="127.0.0.1", port=port, log_level="warning")


if __name__ == "__main__":
    sys.exit(main())

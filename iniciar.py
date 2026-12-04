#!/usr/bin/env python3
"""Lanzador de Fourier AI Lab (Generador Paramétrico de Datasets + IA Generativa PyTorch)."""

from __future__ import annotations

import socket
import sys
import threading
import webbrowser
from pathlib import Path

import uvicorn

ROOT_DIR = Path(__file__).resolve().parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))


def bind_free_socket(preferred: int = 4320) -> tuple[socket.socket, int]:
    candidates = (*range(preferred, preferred + 20), 0)
    last_err: OSError | None = None
    for port in candidates:
        sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        try:
            sock.bind(("127.0.0.1", port))
            sock.listen(128)
            sock.setblocking(False)
            return sock, int(sock.getsockname()[1])
        except OSError as exc:
            last_err = exc
            sock.close()
    raise RuntimeError(f"No se pudo abrir puerto local en 127.0.0.1: {last_err}")


def main() -> None:
    sock, port = bind_free_socket(4320)
    url = f"http://127.0.0.1:{port}/"
    print(f"Iniciando Fourier AI Lab en {url} ...")
    timer = threading.Timer(0.9, lambda: webbrowser.open(url))
    timer.daemon = True
    timer.start()
    try:
        config = uvicorn.Config("backend.server:app", host="127.0.0.1", port=port, log_level="warning")
        server = uvicorn.Server(config)
        server.run(sockets=[sock])
    finally:
        timer.cancel()
        try:
            sock.close()
        except OSError:
            pass


if __name__ == "__main__":
    main()

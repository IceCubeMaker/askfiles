"""Persistent Laya worker broker.

Owns the ``laya-worker`` subprocess and forwards newline-delimited JSON over a
Unix socket, so the model loads once and stays warm across ``askfiles ask``
invocations instead of reloading every time. Auto-started by the client
(``askfiles.worker``); exits after ``daemon_idle_seconds`` of no requests to
free the GPU. One broker per model signature.

Run directly only for debugging: ``python -m askfiles.daemon <socket-path>``.
"""
from __future__ import annotations

import json
import os
import socket
import sys
import threading
import time
from pathlib import Path

from .config import load_config
from .worker import _DirectWorker


def serve(sock_path: str) -> int:
    config = load_config()
    path = Path(sock_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        path.unlink()
    except FileNotFoundError:
        pass

    srv = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    srv.bind(str(path))
    srv.listen(8)

    worker = _DirectWorker(config)
    lock = threading.Lock()
    last = [time.time()]
    idle = max(60, config.daemon_idle_seconds)

    def reaper() -> None:
        while True:
            time.sleep(15)
            if time.time() - last[0] > idle:
                try:
                    worker.close()
                finally:
                    os._exit(0)

    threading.Thread(target=reaper, daemon=True).start()

    def handle(conn: socket.socket) -> None:
        nonlocal worker
        fp = conn.makefile("rwb")
        try:
            while True:
                line = fp.readline()
                if not line:
                    break
                last[0] = time.time()
                try:
                    req = json.loads(line)
                    if req.get("cmd") == "shutdown":
                        fp.write(b'{"ok": true}\n')
                        fp.flush()
                        try:
                            worker.close()   # release the GPU before exiting
                        finally:
                            os._exit(0)
                    with lock:
                        reply = worker.request(req)
                        if (not reply.get("ok")
                                and req.get("cmd") not in ("ping", "warmup")):
                            # A failed inference can leave the model in a bad
                            # state (e.g. a mixed-device error after a GPU OOM);
                            # reload it cleanly for the next request.
                            worker.close()
                            worker = _DirectWorker(config)
                except Exception as e:  # never let one request kill the broker
                    reply = {"ok": False, "error": f"{type(e).__name__}: {e}"}
                fp.write((json.dumps(reply) + "\n").encode())
                fp.flush()
                last[0] = time.time()
        except (BrokenPipeError, ConnectionResetError, OSError):
            pass
        finally:
            try:
                conn.close()
            except OSError:
                pass

    while True:
        try:
            conn, _ = srv.accept()
        except OSError:
            break
        threading.Thread(target=handle, args=(conn,), daemon=True).start()
    return 0


if __name__ == "__main__":
    raise SystemExit(serve(sys.argv[1]))

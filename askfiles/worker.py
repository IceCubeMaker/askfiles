"""Client for the Laya model.

A one-shot ``askfiles ask`` would otherwise start a fresh ``laya-worker`` and
pay the ~15-30s model load every time. Instead, requests go to a small
persistent broker (``askfiles.daemon``) that owns the worker and listens on a
Unix socket, so the model loads once and stays warm across invocations. The
broker exits after an idle period to free the GPU.

The broker is keyed on the model signature, so changing the model (or pointing
at a fine-tuned checkpoint) transparently starts a new one.
"""
from __future__ import annotations

import base64
import hashlib
import json
import os
import shutil
import socket
import subprocess
import sys
import time
from array import array
from pathlib import Path

from .config import DATA_DIR, Config


class WorkerError(RuntimeError):
    """The Laya worker could not run: not installed, crashed, or errored."""


def model_sig(config: Config) -> str:
    raw = (f"{config.model}|{config.subfolder}|{config.device}|"
           f"{(config.finetuned or '').strip()}|{config.reranker_model}")
    return hashlib.sha1(raw.encode()).hexdigest()[:12]


def socket_path(config: Config) -> Path:
    return DATA_DIR / f"worker-{model_sig(config)}.sock"


def _socket_alive(path: Path) -> bool:
    try:
        s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        s.settimeout(0.3)
        s.connect(str(path))
        s.close()
        return True
    except OSError:
        return False


def _spawn_daemon(path: Path) -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    log = open(DATA_DIR / "daemon.log", "ab")
    # Spawn via the askfiles entry point itself, so the broker runs in the same
    # wrapped environment (PATH/PYTHONPATH) as this process -- `python -m` would
    # use sys.executable, which under the Nix wrapper is the system Python.
    exe = shutil.which(sys.argv[0]) or sys.argv[0]
    subprocess.Popen(
        [exe, "daemon", "--serve", str(path)],
        stdin=subprocess.DEVNULL, stdout=log, stderr=log, cwd="/",
        start_new_session=True,  # survive this process
    )


def _wait_for_socket(path: Path, timeout: float = 30.0) -> None:
    deadline = time.time() + timeout
    while time.time() < deadline:
        if _socket_alive(path):
            return
        time.sleep(0.1)
    raise WorkerError("the askfiles worker daemon did not start (see daemon.log)")


class _DirectWorker:
    """Owns a real ``laya-worker`` subprocess. Used by the broker only."""

    def __init__(self, config: Config):
        self.config = config
        self._proc: subprocess.Popen | None = None

    def start(self) -> None:
        if self._proc is not None:
            return
        exe = shutil.which(self.config.worker)
        if exe is None and os.path.isabs(self.config.worker):
            exe = self.config.worker if os.path.exists(self.config.worker) else None
        if exe is None:
            raise WorkerError(
                f"Laya worker {self.config.worker!r} not found -- install it "
                "(NixOS: custom.askfiles.laya.enable = true) or set `worker` "
                "in askfiles' config to its path."
            )
        env = dict(os.environ)
        if self.config.finetuned:
            env["LAYA_MODEL"] = os.path.expanduser(self.config.finetuned)
            env["LAYA_SUBFOLDER"] = ""
        else:
            env["LAYA_MODEL"] = self.config.model
            env["LAYA_SUBFOLDER"] = self.config.subfolder or ""
        env["LAYA_DEVICE"] = self.config.device or ""
        env["RERANK_MODEL"] = self.config.reranker_model
        env["RERANK_DEVICE"] = self.config.reranker_device or ""
        env.setdefault("USE_TF", "0")
        env.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
        env.setdefault("TRANSFORMERS_VERBOSITY", "error")
        env.setdefault("PYTHONWARNINGS", "ignore::RuntimeWarning")
        env.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
        self._proc = subprocess.Popen(
            [exe], stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=None,
            text=True, bufsize=1, env=env, start_new_session=True,
        )

    def request(self, payload: dict) -> dict:
        self.start()
        proc = self._proc
        assert proc is not None and proc.stdin and proc.stdout
        try:
            proc.stdin.write(json.dumps(payload) + "\n")
            proc.stdin.flush()
            line = proc.stdout.readline()
        except (BrokenPipeError, ConnectionResetError) as e:
            raise WorkerError(f"laya-worker exited unexpectedly: {e}") from e
        if not line:
            raise WorkerError("laya-worker closed its output (see stderr).")
        return json.loads(line)

    def close(self) -> None:
        proc = self._proc
        self._proc = None
        if proc is None:
            return
        try:
            if proc.stdin and not proc.stdin.closed:
                proc.stdin.close()
            proc.wait(timeout=10)
        except BaseException:
            try:
                proc.kill()
            except BaseException:
                pass


class LayaWorker:
    """Client used by askfiles: forwards requests to the persistent broker."""

    def __init__(self, config: Config):
        self.config = config
        self._sock: socket.socket | None = None
        self._fp = None

    def _connect(self) -> None:
        if self._sock is not None:
            return
        path = socket_path(self.config)
        if not _socket_alive(path):
            _spawn_daemon(path)
            _wait_for_socket(path)
        s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        s.connect(str(path))
        self._sock = s
        self._fp = s.makefile("rwb")

    def request(self, payload: dict) -> dict:
        self._connect()
        try:
            self._fp.write((json.dumps(payload) + "\n").encode())
            self._fp.flush()
            line = self._fp.readline()
        except (BrokenPipeError, ConnectionResetError) as e:
            raise WorkerError(f"worker daemon connection lost: {e}") from e
        if not line:
            raise WorkerError("worker daemon closed the connection.")
        reply = json.loads(line)
        if not reply.get("ok"):
            raise WorkerError(f"laya-worker error: {reply.get('error', 'unknown error')}")
        return reply

    def ping(self) -> bool:
        return bool(self.request({"cmd": "ping"}).get("ready"))

    def warmup(self) -> None:
        """Ensure the model is loaded (the broker keeps it loaded)."""
        self.request({"cmd": "warmup"})

    def embed(self, texts: list[str]) -> tuple[list[array], int]:
        if not texts:
            return [], 0
        reply = self.request({
            "cmd": "embed",
            "texts": [str(t) for t in texts],
            "batch_size": self.config.embed_batch_size,
            "max_length": self.config.embed_max_length,
        })
        dim = int(reply.get("dim", 0))
        vectors: list[array] = []
        for b64 in reply.get("vectors_b64", []):
            arr = array("f")
            arr.frombytes(base64.b64decode(b64))
            vectors.append(arr)
        return vectors, dim

    def predict(self, state, questions: dict) -> dict:
        return self.request({"state": state, "questions": questions}).get("answers", {})

    def rerank(self, query: str, passages: list[str]) -> list[float]:
        """Score-only cross-encoder: relevance per passage, no generated text.

        Returns one float per passage (higher = more relevant), so callers can
        reorder candidates while still emitting the original source text.
        """
        if not passages:
            return []
        reply = self.request({
            "cmd": "rerank",
            "query": str(query),
            "passages": [str(p) for p in passages],
        })
        return [float(s) for s in reply.get("scores", [])]

    def close(self) -> None:
        """Detach from the broker. The broker (and the warm model) stays up."""
        if self._sock is not None:
            try:
                self._sock.close()
            except OSError:
                pass
            self._sock = None
            self._fp = None

    def __enter__(self) -> "LayaWorker":
        self._connect()
        return self

    def __exit__(self, *exc) -> None:
        self.close()


def stop_daemon(config: Config) -> bool:
    """Ask the broker for this model to shut down. Returns True if it was up."""
    path = socket_path(config)
    if not _socket_alive(path):
        return False
    try:
        s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        s.settimeout(5)
        s.connect(str(path))
        s.sendall(b'{"cmd": "shutdown"}\n')
        s.recv(256)
        s.close()
    except OSError:
        pass
    return True


def daemon_running(config: Config) -> bool:
    return _socket_alive(socket_path(config))

"""The only module that talks to the models, through llama.cpp's llama-server."""

from __future__ import annotations

import json
import os
import socket
import subprocess
import time
import urllib.error
import urllib.request
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
START_TIMEOUT = 180
REQUEST_TIMEOUT = 1800  # a long resume on CPU can take many minutes
EMBED_BATCH = 16
QUERY_PREFIX = (
    "Instruct: Given a recruiter's question, retrieve resume passages that answer it\nQuery:"
)
# Servers are local, so a system proxy must not intercept the calls.
_OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))


class LLMError(Exception):
    pass


def load_env(path: Path) -> None:
    """Read KEY=value lines; variables that are already set win."""
    if not path.is_file():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        key, separator, value = line.partition("=")
        if separator and not line.lstrip().startswith("#"):
            os.environ.setdefault(key.strip(), value.strip().strip("\"'"))


def _server_command(kind: str, model: Path, port: int) -> list[str]:
    command = [
        os.environ.get("LLAMA_SERVER") or "llama-server",
        "--model", str(model), "--host", "127.0.0.1", "--port", str(port), "--parallel", "1",
        "--cache-ram", "0",  # by default it keeps old prompts in up to 8 GB of memory
    ]
    if kind == "embed":
        # On CPU, so the chat model keeps all of the GPU memory.
        return command + [
            "--embeddings", "--pooling", "last", "--device", "none",
            "--ctx-size", "2048", "--batch-size", "2048", "--ubatch-size", "2048",
        ]
    return command + ["--ctx-size", os.environ.get("CTX_SIZE") or "8192"]


def _free_port() -> int:
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        return probe.getsockname()[1]


class LLM:
    """Starts each server on first use and stops it when the `with` block ends."""

    def __init__(self) -> None:
        load_env(ROOT / ".env")
        self.chat_model = os.environ.get("CHAT_MODEL") or "Qwen3.5-4B-Q4_K_M.gguf"
        self.embed_model = os.environ.get("EMBED_MODEL") or "Qwen3-Embedding-0.6B-Q8_0.gguf"
        self.ctx_size = int(os.environ.get("CTX_SIZE") or 8192)
        self._urls = {
            "chat": (os.environ.get("LLM_BASE_URL") or "").rstrip("/"),
            "embed": (os.environ.get("EMBED_BASE_URL") or "").rstrip("/"),
        }
        self._processes: dict[str, subprocess.Popen] = {}

    def __enter__(self) -> LLM:
        return self

    def __exit__(self, *exc_info) -> None:
        for process in self._processes.values():
            process.terminate()
        for process in self._processes.values():
            try:
                process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()

    def chat_json(self, system: str, user: str, schema: dict, max_tokens: int) -> dict:
        body = {
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            "temperature": 0,
            "seed": 0,
            "chat_template_kwargs": {"enable_thinking": False},
            "response_format": {
                "type": "json_schema",
                "json_schema": {"name": "result", "schema": schema},
            },
        }
        # Output is deterministic, so a retry only helps if it also gets more room.
        for limit in (max_tokens, 2 * max_tokens):
            reply = self._post("chat", "/v1/chat/completions", {**body, "max_tokens": limit})
            try:
                return json.loads(reply["choices"][0]["message"]["content"])
            except (ValueError, TypeError, KeyError, IndexError):
                continue
        raise LLMError(f"chat model gave no complete JSON within {limit} tokens")

    def embed(self, texts: list[str], query: bool = False) -> np.ndarray:
        if query:
            texts = [QUERY_PREFIX + text for text in texts]
        rows: list[list[float]] = []
        for start in range(0, len(texts), EMBED_BATCH):
            reply = self._post("embed", "/v1/embeddings", {"input": texts[start:start + EMBED_BATCH]})
            rows += [d["embedding"] for d in sorted(reply["data"], key=lambda d: d["index"])]
        vectors = np.asarray(rows, dtype=np.float32)
        return vectors / np.linalg.norm(vectors, axis=1, keepdims=True) if rows else vectors

    def count_tokens(self, text: str) -> int:
        return len(self._post("chat", "/tokenize", {"content": text})["tokens"])

    def _post(self, kind: str, path: str, body: dict, retry: bool = True) -> dict:
        request = urllib.request.Request(
            self._url(kind) + path,
            data=json.dumps(body).encode(),
            headers={"Content-Type": "application/json"},
        )
        try:
            with _OPENER.open(request, timeout=REQUEST_TIMEOUT) as response:
                return json.load(response)
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode(errors="replace")[:500]
            raise LLMError(f"{kind} model returned HTTP {exc.code}: {detail}") from exc
        except (OSError, ValueError) as exc:
            if retry and self._forget_crashed(kind):
                return self._post(kind, path, body, retry=False)
            raise LLMError(f"{kind} model request failed: {exc}") from exc

    def _forget_crashed(self, kind: str) -> bool:
        """True if our own server has died; the next request then starts a new one."""
        if kind not in self._processes:
            return False
        try:
            self._processes[kind].wait(timeout=5)  # the connection can break just before it exits
        except subprocess.TimeoutExpired:
            return False
        self._urls[kind] = ""
        return True

    def _url(self, kind: str) -> str:
        if not self._urls[kind]:
            self._urls[kind] = self._start(kind)
        return self._urls[kind]

    def _start(self, kind: str) -> str:
        name = self.chat_model if kind == "chat" else self.embed_model
        model = ROOT / (os.environ.get("MODEL_DIR") or "models") / name
        if not model.is_file():
            raise LLMError(f"model file not found: {model}")
        port = _free_port()
        log_path = ROOT / ".store" / "logs" / f"{kind}.log"
        log_path.parent.mkdir(parents=True, exist_ok=True)
        with open(log_path, "wb") as log:
            try:
                process = subprocess.Popen(
                    _server_command(kind, model, port), stdout=log, stderr=subprocess.STDOUT
                )
            except OSError as exc:
                raise LLMError(f"cannot run llama-server, check LLAMA_SERVER: {exc}") from exc
        self._processes[kind] = process

        url = f"http://127.0.0.1:{port}"
        deadline = time.monotonic() + START_TIMEOUT
        while time.monotonic() < deadline:
            if process.poll() is not None:
                tail = log_path.read_text(encoding="utf-8", errors="replace")[-500:]
                raise LLMError(f"{kind} server stopped at startup, see {log_path}: {tail}")
            try:
                with _OPENER.open(url + "/health", timeout=5):
                    return url
            except OSError:  # not listening yet, or 503 while the model loads
                time.sleep(0.3)
        raise LLMError(f"{kind} server not ready after {START_TIMEOUT} s, see {log_path}")

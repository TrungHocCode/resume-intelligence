import json
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import numpy as np
import pytest

import src.llm as llm_module
from src.llm import LLM, LLMError

SCHEMA = {
    "type": "object",
    "properties": {"name": {"type": "string"}},
    "required": ["name"],
    "additionalProperties": False,
}


@pytest.fixture
def stub(monkeypatch):
    """A fake llama-server; tests queue replies and read back the requests."""

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            server.requests.append((self.path, body))
            status, reply = server.replies.pop(0)
            data = json.dumps(reply).encode()
            self.send_response(status)
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def log_message(self, *args):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    server.requests, server.replies = [], []
    threading.Thread(target=server.serve_forever, daemon=True).start()
    url = f"http://127.0.0.1:{server.server_port}"
    monkeypatch.setenv("LLM_BASE_URL", url)
    monkeypatch.setenv("EMBED_BASE_URL", url)
    yield server
    server.shutdown()
    server.server_close()


def chat_reply(content, finish="stop"):
    return 200, {"choices": [{"message": {"content": content}, "finish_reason": finish}]}


def test_chat_json_returns_dict(stub):
    stub.replies = [chat_reply('{"name": "Maya"}')]
    with LLM() as llm:
        assert llm.chat_json("system", "user", SCHEMA, 100) == {"name": "Maya"}
    path, body = stub.requests[0]
    assert path == "/v1/chat/completions"
    assert body["temperature"] == 0
    assert body["response_format"]["json_schema"]["schema"] == SCHEMA


@pytest.mark.parametrize("value, sent", [("", True), ("off", False)])
def test_prompt_reuse_can_be_switched_off(stub, monkeypatch, value, sent):
    monkeypatch.setenv("REUSE_PROMPT", value)
    stub.replies = [chat_reply("{}")]
    with LLM() as llm:
        llm.chat_json("s", "u", SCHEMA, 100)
    assert stub.requests[0][1]["cache_prompt"] is sent


def test_truncated_json_is_retried_with_more_room(stub):
    stub.replies = [chat_reply('{"name": "Ma', "length"), chat_reply('{"name": "Maya"}')]
    with LLM() as llm:
        assert llm.chat_json("s", "u", SCHEMA, 100) == {"name": "Maya"}
    assert [body["max_tokens"] for _, body in stub.requests] == [100, 200]


def test_second_truncation_raises(stub):
    stub.replies = [chat_reply('{"na', "length"), chat_reply('{"na', "length")]
    with LLM() as llm, pytest.raises(LLMError):
        llm.chat_json("s", "u", SCHEMA, 100)


def test_server_error_message_is_reported(stub):
    stub.replies = [(400, {"error": {"message": "prompt exceeds context"}})]
    with LLM() as llm, pytest.raises(LLMError, match="prompt exceeds context"):
        llm.chat_json("s", "u", SCHEMA, 100)


def test_embeddings_are_normalized_and_in_order(stub):
    stub.replies = [(200, {"data": [
        {"index": 1, "embedding": [0.0, 2.0]},
        {"index": 0, "embedding": [3.0, 4.0]},
    ]})]
    with LLM() as llm:
        vectors = llm.embed(["a", "b"])
    assert vectors.dtype == np.float32
    np.testing.assert_allclose(vectors, [[0.6, 0.8], [0.0, 1.0]], atol=1e-6)


def test_only_queries_get_an_instruction(stub):
    reply = (200, {"data": [{"index": 0, "embedding": [1.0]}]})
    stub.replies = [reply, reply]
    with LLM() as llm:
        llm.embed(["who knows Python?"], query=True)
        llm.embed(["Python developer"])
    query, document = (body["input"][0] for _, body in stub.requests)
    assert query.startswith("Instruct: ") and query.endswith("\nQuery:who knows Python?")
    assert document == "Python developer"


def test_missing_model_names_the_path(monkeypatch, tmp_path):
    monkeypatch.setenv("LLM_BASE_URL", "")
    monkeypatch.setenv("MODEL_DIR", str(tmp_path))
    monkeypatch.setenv("CHAT_MODEL", "absent.gguf")
    with LLM() as llm, pytest.raises(LLMError, match="absent.gguf"):
        llm.chat_json("s", "u", SCHEMA, 100)


FAKE_SERVER = """
import http.server, sys
class H(http.server.BaseHTTPRequestHandler):
    def do_GET(self):
        self.send_response(200); self.end_headers()
    def do_POST(self):
        self.send_response(500); self.end_headers()
    def log_message(self, *a): pass
http.server.HTTPServer(("127.0.0.1", int(sys.argv[1])), H).serve_forever()
"""


@pytest.fixture
def local_model(monkeypatch, tmp_path):
    monkeypatch.setenv("LLM_BASE_URL", "")
    monkeypatch.setenv("MODEL_DIR", str(tmp_path))
    monkeypatch.setenv("CHAT_MODEL", "m.gguf")
    (tmp_path / "m.gguf").write_bytes(b"x")


def test_server_is_stopped_after_an_exception(monkeypatch, local_model):
    monkeypatch.setattr(
        llm_module, "_server_command",
        lambda kind, model, port, vision=None: [sys.executable, "-c", FAKE_SERVER, str(port)],
    )
    with pytest.raises(LLMError):
        with LLM() as llm:
            try:
                llm.chat_json("s", "u", SCHEMA, 100)
            finally:
                process = llm._processes["chat"]
                assert process.poll() is None
    assert process.poll() is not None


def test_server_that_dies_at_startup_is_reported(monkeypatch, local_model):
    monkeypatch.setattr(
        llm_module, "_server_command",
        lambda kind, model, port, vision=None: [sys.executable, "-c", "raise SystemExit('bad flag')"],
    )
    with LLM() as llm, pytest.raises(LLMError, match="bad flag"):
        llm.chat_json("s", "u", SCHEMA, 100)


CRASHES_ONCE = """
import http.server, json, os, sys
class H(http.server.BaseHTTPRequestHandler):
    def do_GET(self):
        self.send_response(200); self.end_headers()
    def do_POST(self):
        starts = open(sys.argv[2]).read()
        if len(starts) <= int(sys.argv[3]):
            os._exit(1)
        self.send_response(200); self.end_headers(); self.wfile.write(json.dumps({"tokens": [1]}).encode())
    def log_message(self, *a): pass
open(sys.argv[2], "a").write("x")
http.server.HTTPServer(("127.0.0.1", int(sys.argv[1])), H).serve_forever()
"""


@pytest.mark.parametrize("crashes", [1, 2])
def test_crashed_server_is_restarted_once_per_request(monkeypatch, local_model, tmp_path, crashes):
    starts = tmp_path / "starts"
    monkeypatch.setattr(
        llm_module, "_server_command",
        lambda kind, model, port, vision=None: [sys.executable, "-c", CRASHES_ONCE, str(port), str(starts), str(crashes)],
    )
    with LLM() as llm:
        if crashes == 2:
            with pytest.raises(LLMError):
                llm.count_tokens("a")
        assert llm.count_tokens("b") == 1
    assert len(starts.read_text()) == crashes + 1


def test_dotenv_does_not_override_real_environment(monkeypatch, tmp_path):
    env = tmp_path / ".env"
    env.write_text('# comment\nRI_TEST_A="from file"\nRI_TEST_B=from file\n', encoding="utf-8")
    monkeypatch.setenv("RI_TEST_A", "real")
    monkeypatch.setenv("RI_TEST_B", "x")
    monkeypatch.delenv("RI_TEST_B")
    llm_module.load_env(env)
    assert llm_module.os.environ["RI_TEST_A"] == "real"
    assert llm_module.os.environ["RI_TEST_B"] == "from file"


@pytest.mark.model
def test_real_chat_and_embeddings():
    with LLM() as llm:
        reply = llm.chat_json(
            "Extract the person's name exactly as written.",
            "Maya Lindqvist\nSenior Data Engineer, Oslo",
            SCHEMA, 100,
        )
        assert reply == {"name": "Maya Lindqvist"}
        assert 1 < llm.count_tokens("Senior Data Engineer") < 10
        query = llm.embed(["Python developer"], query=True)[0]
        engineer, chef = llm.embed(["software engineer", "pastry chef"])
        assert query @ engineer > query @ chef
        processes = list(llm._processes.values())
    assert len(processes) == 2 and all(p.poll() is not None for p in processes)


@pytest.fixture
def vision(monkeypatch, tmp_path):
    for name in ("Qwen3.5-4B-mmproj-F16.gguf",):
        (tmp_path / name).write_bytes(b"")
    monkeypatch.setattr(llm_module, "load_env", lambda path: None)
    monkeypatch.setattr(llm_module, "_has_gpu", lambda server: True)
    for key, value in {"MODEL_DIR": str(tmp_path), "VISION_FILE": "Qwen3.5-4B-mmproj-F16.gguf",
                       "CHAT_MODEL": "Qwen3.5-4B-Q4_K_M.gguf", "LLM_BASE_URL": ""}.items():
        monkeypatch.setenv(key, value)
    return monkeypatch


def test_images_are_read_with_a_gpu(vision):
    assert LLM().read_image


@pytest.mark.parametrize("key, value", [
    ("VISION_FILE", ""), ("VISION_FILE", "Qwen3.5-4B-mmproj-gone.gguf"),
    ("CHAT_MODEL", "Qwen3.5-0.8B-Q4_K_M.gguf"), ("LLM_BASE_URL", "http://127.0.0.1:1"),
])
def test_images_are_left_to_ocr_when_the_vision_part_does_not_fit(vision, key, value):
    vision.setenv(key, value)
    assert LLM().read_image is None


def test_images_are_left_to_ocr_without_a_gpu(vision):
    vision.setattr(llm_module, "_has_gpu", lambda server: False)
    assert LLM().read_image is None


@pytest.mark.parametrize("listed, expected", [
    ("Available devices:\n  CUDA0: NVIDIA GeForce RTX 4050 (6140 MiB, 5075 MiB free)\n", True),
    ("Available devices:\n", False), ("error: invalid argument: --list-devices\n", False),
])
def test_gpu_is_found_in_the_device_list(monkeypatch, listed, expected):
    run = lambda *args, **kwargs: type("Done", (), {"stdout": listed, "stderr": ""})  # noqa: E731
    monkeypatch.setattr(llm_module.subprocess, "run", run)
    assert llm_module._has_gpu.__wrapped__("llama-server") is expected

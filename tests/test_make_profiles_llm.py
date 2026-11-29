"""LLM stages of make_profiles.py against a fake llama-server (no real server or GPU needed)."""

import asyncio
import dataclasses
import json
from pathlib import Path

import pytest

openai = pytest.importorskip("openai")
httpx2 = pytest.importorskip("httpx2")

import make_profiles as mp

ROOT = Path(__file__).resolve().parent.parent
SETTINGS = mp.load_settings(ROOT / "configs" / "profile" / "qwen3-4b.json")


class FakeServer:
    """A stand-in for llama-server. Default answers: /apply-template renders a toy template that shows the
    messages and the thinking flag, /tokenize gives one token per whitespace-separated word. `routes`
    overrides a path with fn(body) -> httpx2.Response (or raises, like a dropped connection)."""

    def __init__(self, **routes):
        self.requests = []
        self.routes = routes

    def __call__(self, request):
        body = json.loads(request.content or b"null")
        self.requests.append((request.url.path, body, request.headers.get("authorization")))
        if request.url.path in self.routes:
            return self.routes[request.url.path](body)
        if request.url.path == "/apply-template":
            text = " ".join(f"<{m['role']}> {m['content']}" for m in body["messages"])
            return httpx2.Response(200, json={"prompt": f"{text} <think={body['chat_template_kwargs']['enable_thinking']}>"})
        if request.url.path == "/tokenize":
            return httpx2.Response(200, json={"tokens": list(range(len(body["content"].split())))})
        return httpx2.Response(404, json={"error": {"message": "File Not Found"}})

    def client(self, settings=SETTINGS):
        return mp.make_client(settings, http_client=httpx2.AsyncClient(transport=httpx2.MockTransport(self)))


def count(server: FakeServer, messages, settings=SETTINGS) -> int:
    async def go():
        client = server.client(settings)
        try:
            return await mp.count_prompt_tokens(client, settings, messages)
        finally:
            await client.close()
    return asyncio.run(go())


MESSAGES = mp.chat_messages("Be brief.", "'Book A' lists 'X' as its author.")


# ---------------------------------------------------------------- helpers

@pytest.mark.parametrize("base_url, root", [
    ("http://localhost:8080/v1", "http://localhost:8080"),
    ("http://localhost:8080/v1/", "http://localhost:8080"),
    ("http://10.0.0.5:9000", "http://10.0.0.5:9000"),
])
def test_server_root(base_url, root):
    assert mp.server_root(base_url) == root


def test_read_api_key(monkeypatch):
    monkeypatch.delenv("LLAMA_API_KEY", raising=False)
    assert mp.read_api_key(SETTINGS) == "no-key"
    monkeypatch.setenv("LLAMA_API_KEY", "secret")
    assert mp.read_api_key(SETTINGS) == "secret"


def test_make_client_turns_off_sdk_retries():
    client = mp.make_client(SETTINGS)
    assert client.max_retries == 0 and str(client.base_url).rstrip("/") == SETTINGS.base_url


def test_chat_messages():
    assert MESSAGES == [{"role": "system", "content": "Be brief."},
                        {"role": "user", "content": "'Book A' lists 'X' as its author."}]


@pytest.mark.parametrize("tokens, expected", [(7680, False), (7681, True), (100, False)])
def test_too_long_boundary(tokens, expected):
    # context_length 8192, max_tokens 512: 7680 input tokens is the most that fits
    assert mp.too_long(tokens, SETTINGS) is expected


# ---------------------------------------------------------------- token count

def test_count_renders_template_then_tokenizes(monkeypatch):
    monkeypatch.setenv("LLAMA_API_KEY", "secret")
    server = FakeServer()
    n = count(server, MESSAGES)
    (p1, b1, auth1), (p2, b2, auth2) = server.requests
    assert (p1, p2) == ("/apply-template", "/tokenize")
    assert b1 == {"messages": MESSAGES, "chat_template_kwargs": {"enable_thinking": False}}
    assert b2["add_special"] is True and b2["parse_special"] is True
    assert n == len(b2["content"].split())                  # counted the rendered prompt, not the raw text
    assert "<system> Be brief." in b2["content"] and b2["content"].endswith("<think=False>")
    assert auth1 == auth2 == "Bearer secret"


def test_count_passes_thinking_setting_through():
    server = FakeServer()
    count(server, MESSAGES, dataclasses.replace(SETTINGS, enable_thinking=True))
    assert server.requests[0][1]["chat_template_kwargs"] == {"enable_thinking": True}


def raise_(exc):
    def route(body):
        raise exc
    return route


@pytest.mark.parametrize("route", [
    lambda body: httpx2.Response(503, json={"error": {"message": "loading model"}}),
    lambda body: httpx2.Response(500, json={"error": {"message": "boom"}}),
    raise_(httpx2.ConnectError("connection refused")),
    raise_(httpx2.ReadTimeout("timed out")),
])
def test_count_transient_errors(route):
    with pytest.raises(mp.TransientError, match="/apply-template"):
        count(FakeServer(**{"/apply-template": route}), MESSAGES)


def test_count_not_a_llama_server():
    """e.g. Ollama: no /apply-template, so 404. Retrying cannot fix it."""
    with pytest.raises(mp.ServerError, match="HTTP 404.*llama.cpp"):
        count(FakeServer(**{"/apply-template": lambda body: httpx2.Response(404, json={"error": "not found"})}),
              MESSAGES)


def test_count_rejected_key_is_server_error():
    with pytest.raises(mp.ServerError, match="HTTP 401"):
        count(FakeServer(**{"/tokenize": lambda body: httpx2.Response(401, json={"error": "Invalid API Key"})}),
              MESSAGES)


@pytest.mark.parametrize("path, answer", [
    ("/apply-template", {}),
    ("/apply-template", {"prompt": None}),
    ("/tokenize", {"tokens": "1 2 3"}),
    ("/tokenize", ["not", "a", "dict"]),
])
def test_count_unexpected_answer_is_server_error(path, answer):
    with pytest.raises(mp.ServerError, match=f"{path} 응답에"):
        count(FakeServer(**{path: lambda body: httpx2.Response(200, json=answer)}), MESSAGES)

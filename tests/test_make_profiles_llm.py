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
    messages and the thinking flag, /tokenize gives one token per whitespace-separated word, and
    /v1/chat/completions answers with a short profile and reports the same prompt token count.
    `routes` overrides a path with fn(body) -> httpx2.Response (or raises, like a dropped connection).
    `chat` scripts the chat answers in order, fn(body, server) each; after the script, the default answer."""

    def __init__(self, chat=(), **routes):
        self.requests = []
        self.routes = routes
        self.chat = list(chat)

    @staticmethod
    def render(messages, kwargs) -> str:
        text = " ".join(f"<{m['role']}> {m['content']}" for m in messages)
        return f"{text} <think={kwargs['enable_thinking']}>"

    def prompt_tokens(self, body) -> int:
        return len(self.render(body["messages"], body["chat_template_kwargs"]).split())

    def __call__(self, request):
        path, body = request.url.path, json.loads(request.content or b"null")
        self.requests.append((path, body, request.headers.get("authorization")))
        if path in self.routes:
            return self.routes[path](body)
        if path == "/apply-template":
            return httpx2.Response(200, json={"prompt": self.render(body["messages"], body["chat_template_kwargs"])})
        if path == "/tokenize":
            return httpx2.Response(200, json={"tokens": list(range(len(body["content"].split())))})
        if path == "/v1/chat/completions":
            return (self.chat.pop(0) if self.chat else answer())(body, self)
        return httpx2.Response(404, json={"error": {"message": "File Not Found"}})

    def chat_bodies(self) -> list:
        return [body for path, body, _ in self.requests if path == "/v1/chat/completions"]

    def client(self, settings=SETTINGS):
        return mp.make_client(settings, http_client=httpx2.AsyncClient(transport=httpx2.MockTransport(self)))


def answer(content="'Book A' is a short novel.", finish="stop", token_offset=0, completion_tokens=6):
    """A chat answer. token_offset makes the server report a different prompt token count."""
    def reply(body, server):
        n = server.prompt_tokens(body) + token_offset
        return httpx2.Response(200, json={
            "id": "c1", "object": "chat.completion", "created": 0, "model": body["model"],
            "choices": [{"index": 0, "message": {"role": "assistant", "content": content}, "finish_reason": finish}],
            "usage": {"prompt_tokens": n, "completion_tokens": completion_tokens, "total_tokens": n + completion_tokens}})
    return reply


def status(code):
    return lambda body, server: httpx2.Response(code, json={"error": {"message": f"status {code}"}})


def fails(exc):
    def reply(body, server):
        raise exc
    return reply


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


# ---------------------------------------------------------------- one entity: generate()

RAW = "'Book A' lists 'X' as its author. Some users say: 'Loved it.'"


def gen(server: FakeServer, settings=SETTINGS):
    """Run generate() once; returns (outcome, waits). Waits are recorded instead of slept."""
    waits = []

    async def fake_sleep(seconds):
        waits.append(seconds)

    async def go():
        client = server.client(settings)
        try:
            return await mp.generate(client, settings, "Be brief.", RAW, sleep=fake_sleep)
        finally:
            await client.close()
    return asyncio.run(go()), waits


@pytest.mark.parametrize("raw, cleaned", [
    ("<think>\n\n</think>\n\n'Book A' is a novel.", "'Book A' is a novel."),
    ("  'Book A' is a novel.\n", "'Book A' is a novel."),
    ("<think>a</think>One.<think>b</think> Two.", "One. Two."),
    (None, ""),
])
def test_clean_answer(raw, cleaned):
    assert mp.clean_answer(raw) == cleaned


def test_generate_ok():
    server = FakeServer()
    out, waits = gen(server)
    assert (out.status, out.attempt, out.temperature, out.seed, out.finish_reason) == ("ok", 1, 0.0, 2020, "stop")
    assert out.text == "'Book A' is a short novel." and out.error is None and waits == []
    [body] = server.chat_bodies()
    assert out.prompt_tokens == server.prompt_tokens(body) and out.completion_tokens == 6
    assert body == {"model": "Qwen3-4B", "messages": mp.chat_messages("Be brief.", RAW), "max_tokens": 512,
                    "seed": 2020, "temperature": 0.0, "top_p": 0.001,
                    "chat_template_kwargs": {"enable_thinking": False}}


def test_generate_strips_empty_think_block():
    out, _ = gen(FakeServer(chat=[answer("<think>\n\n</think>\n\nA novel.")]))
    assert (out.status, out.text) == ("ok", "A novel.")


def test_generate_too_long_is_not_sent():
    server = FakeServer()
    out, _ = gen(server, dataclasses.replace(SETTINGS, context_length=20, max_tokens=10))
    assert out.status == "too_long" and out.attempt == 0 and out.prompt_tokens > 10
    assert "context_length 20" in out.error and server.chat_bodies() == []


@pytest.mark.parametrize("first", [answer(finish="length"), answer(""), answer("<think>only thinking</think>"),
                                   answer(finish="content_filter")])
def test_generate_content_failure_retried_at_retry_temperature(first):
    server = FakeServer(chat=[first])
    out, waits = gen(server)
    assert (out.status, out.attempt, out.temperature, out.seed) == ("ok", 2, 0.7, 2021)
    assert [b["temperature"] for b in server.chat_bodies()] == [0.0, 0.7]
    assert [b["seed"] for b in server.chat_bodies()] == [2020, 2021] and waits == []


def test_generate_content_failed_after_retries():
    server = FakeServer(chat=[answer("loop loop", finish="length")] * 3)
    out, _ = gen(server)
    assert (out.status, out.attempt, out.finish_reason) == ("content_failed", 3, "length")
    assert out.text == "loop loop" and "finish_reason=length" in out.error
    assert [b["seed"] for b in server.chat_bodies()] == [2020, 2021, 2022]


def test_generate_empty_answers_failed():
    out, _ = gen(FakeServer(chat=[answer("")] * 3))
    assert out.status == "content_failed" and "빈 응답" in out.error


def test_generate_transient_then_ok():
    server = FakeServer(chat=[status(503), fails(httpx2.ConnectError("refused"))])
    out, waits = gen(server)
    assert (out.status, out.attempt, out.transient_retries) == ("ok", 1, 2)
    assert waits == [1.0, 2.0] and len(server.chat_bodies()) == 3


def test_generate_transient_failed_after_retries():
    out, waits = gen(FakeServer(chat=[status(503)] * 6))
    assert (out.status, out.attempt, out.transient_retries) == ("transient_failed", 1, 5)
    assert waits == [1.0, 2.0, 4.0, 8.0, 16.0] and "HTTP 503" in out.error


def test_generate_transient_on_token_count():
    out, waits = gen(FakeServer(**{"/tokenize": lambda body: httpx2.Response(502, json={})}))
    assert (out.status, out.attempt, out.prompt_tokens) == ("transient_failed", 0, None)
    assert "/tokenize" in out.error and len(waits) == 5


def test_generate_backoff_is_capped():
    out, waits = gen(FakeServer(chat=[status(500)] * 9), dataclasses.replace(SETTINGS, transient_retries=8))
    assert out.status == "transient_failed" and waits == [1.0, 2.0, 4.0, 8.0, 16.0, 32.0, 60.0, 60.0]


def test_generate_token_mismatch_stops_everything():
    with pytest.raises(mp.TokenMismatch, match="사전 검사"):
        gen(FakeServer(chat=[answer(token_offset=1)]))


def test_generate_refused_request_stops_everything():
    with pytest.raises(mp.ServerError, match="HTTP 400"):
        gen(FakeServer(chat=[status(400)]))


def test_generate_answer_without_usage_stops_everything():
    def no_usage(body, server):
        return httpx2.Response(200, json={"id": "c", "object": "chat.completion", "created": 0, "model": "m",
                                          "choices": [{"index": 0, "finish_reason": "stop",
                                                       "message": {"role": "assistant", "content": "x"}}]})
    with pytest.raises(mp.ServerError, match="usage"):
        gen(FakeServer(chat=[no_usage]))


def test_outcome_as_dict_keys():
    out, _ = gen(FakeServer())
    assert list(out.as_dict()) == ["status", "attempt", "temperature", "seed", "finish_reason", "prompt_tokens",
                                   "completion_tokens", "transient_retries", "text", "error"]

"""LLM stages of make_profiles.py against a fake llama-server (no real server or GPU needed)."""

import asyncio
import dataclasses
import json
from pathlib import Path

import pytest

openai = pytest.importorskip("openai")
httpx2 = pytest.importorskip("httpx2")

import make_profiles as mp
import profiles.prompts as profiles_prompts  # noqa: E402  (where PROMPTS_DIR is read)
import profiles.llm_server as profiles_server  # noqa: E402  (where make_client is looked up)
import preprocess as pp
from dataset_fixtures import write_raw
from test_make_profiles import TOY_RAW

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
        self.vocab, self.words = {}, []        # word <-> token id, so /detokenize can give words back

    def token_ids(self, text: str) -> list:
        for word in text.split():
            if word not in self.vocab:
                self.vocab[word] = len(self.words)
                self.words.append(word)
        return [self.vocab[word] for word in text.split()]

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
            return httpx2.Response(200, json={"tokens": self.token_ids(body["content"])})
        if path == "/detokenize":
            return httpx2.Response(200, json={"content": " ".join(self.words[i] for i in body["tokens"])})
        if path == "/v1/chat/completions":
            return (self.chat.pop(0) if self.chat else answer())(body, self)
        if path == "/v1/models":
            return httpx2.Response(200, json={"object": "list", "data": [{"id": "Qwen3-4B", "object": "model"}]})
        if path == "/props":
            return httpx2.Response(200, json={"default_generation_settings": {"n_ctx": 8192}, "total_slots": 4,
                                              "model_path": "/models/Qwen3-4B-Q4_K_M.gguf"})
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


def gen(server: FakeServer, settings=SETTINGS, raw=RAW, spans=None):
    """Run generate() once; returns (outcome, waits). Waits are recorded instead of slept."""
    waits = []

    async def fake_sleep(seconds):
        waits.append(seconds)

    async def go():
        client = server.client(settings)
        try:
            return await mp.generate(client, settings, "Be brief.", raw, spans, sleep=fake_sleep)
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
    assert (out.status, out.attempt, out.temperature, out.top_p, out.seed, out.finish_reason) == \
        ("ok", 1, 0.0, 0.001, 2020, "stop")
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
    assert out.status == "too_long" and out.attempt == 0 and out.prompt_tokens > 10 and not out.trimmed
    assert "context_length 20" in out.error and "줄일 리뷰 없음" in out.error and server.chat_bodies() == []


@pytest.mark.parametrize("first", [answer(finish="length"), answer(""), answer("<think>only thinking</think>"),
                                   answer(finish="content_filter")])
def test_generate_content_failure_retried_with_retry_settings(first):
    """A retry changes temperature and top_p both: with top_p 0.001 only the likeliest token is left, and a
    higher temperature alone would repeat the first answer (design 6.5 ③)."""
    server = FakeServer(chat=[first])
    out, waits = gen(server)
    assert (out.status, out.attempt, out.temperature, out.top_p, out.seed) == ("ok", 2, 0.7, 0.8, 2021)
    assert [b["temperature"] for b in server.chat_bodies()] == [0.0, 0.7]
    assert [b["top_p"] for b in server.chat_bodies()] == [0.001, 0.8]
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
    assert list(out.as_dict()) == ["status", "attempt", "temperature", "top_p", "seed", "finish_reason",
                                   "prompt_tokens", "completion_tokens", "transient_retries", "trimmed", "reviews_dropped",
                                   "text", "error"]
    assert out.reviews_dropped is False                          # Claude only (design 6.7)


# ---------------------------------------------------------------- trimming reviews (design 6.4 rule 3)

SENTENCE = "'Book A' lists 'X' as its author."
REVIEWS = [" ".join(f"a{k}" for k in range(40)), "short and sweet", " ".join(f"b{k}" for k in range(30))]


def prompt_tokens_of(raw: str, prompt="Be brief.") -> int:
    """What the fake server counts for this raw profile."""
    return len(FakeServer.render(mp.chat_messages(prompt, raw), {"enable_thinking": False}).split())


@pytest.mark.parametrize("lengths, room, c", [
    ([40, 3, 30], 53, 25),     # 25 + 3 + 25
    ([40, 3, 30], 73, 40),     # everything fits: no review is cut
    ([40, 3, 30], 0, 0),
    ([40, 3, 30], -1, None),
    ([5], 4, 4),
])
def test_cut_size(lengths, room, c):
    assert mp.cut_size(lengths, room) == c


def test_replace_spans():
    assert mp.replace_spans("ab'cd'ef'gh'", [[3, 5], [9, 11]], ["X", "Y..."]) == "ab'X'ef'Y...'"
    assert mp.replace_spans("abc", [], []) == "abc"


def test_generate_trims_the_longest_reviews():
    text, spans = mp.assemble([SENTENCE], REVIEWS)
    full = prompt_tokens_of(text)
    settings = dataclasses.replace(SETTINGS, max_tokens=10, context_length=full - 20 + 10)   # 20 tokens too many
    server = FakeServer()
    out, _ = gen(server, settings, text, spans)
    assert (out.status, out.trimmed, out.prompt_tokens) == ("ok", True, full - 20)
    # 40 + 3 + 30 review tokens must shrink to 53: every review is cut to 25 tokens, the short one stays whole
    cut = [" ".join(REVIEWS[0].split()[:25]) + "...", REVIEWS[1], " ".join(REVIEWS[2].split()[:25]) + "..."]
    [body] = server.chat_bodies()
    assert body["messages"] == mp.chat_messages("Be brief.", mp.replace_spans(text, spans, cut))


def test_generate_trims_reviews_spread_over_user_lines():
    """A user raw profile has its reviews on several lines: the same cut, every line and item profile kept."""
    p = mp.Prep(meta={}, item_ids=["I1", "I2", "I3"], item_names=["A", "B", "C"], aux_ids=[], aux_names=[],
                user_ids=["U1"], relations=[], kg=[], item_reviews={})
    pairs = {0: [REVIEWS[0]], 1: [REVIEWS[1]], 2: [REVIEWS[2]]}
    text, spans = mp.user_raw_profile(p, 0, pairs, ["P one.", "P two.", "P three."], 2020, 5, "all")
    full = prompt_tokens_of(text)
    settings = dataclasses.replace(SETTINGS, max_tokens=10, context_length=full - 20 + 10)
    server = FakeServer()
    out, _ = gen(server, settings, text, spans)
    assert (out.status, out.trimmed, out.prompt_tokens) == ("ok", True, full - 20)
    cut = [" ".join(REVIEWS[0].split()[:25]) + "...", REVIEWS[1], " ".join(REVIEWS[2].split()[:25]) + "..."]
    sent = server.chat_bodies()[0]["messages"][1]["content"]
    assert sent == mp.replace_spans(text, spans, cut)
    assert [line.split(" User comments ")[0] for line in sent.splitlines()] == [
        "User's interacted items are:", "- P one.", "- P two.", "- P three."]


def test_generate_trim_recounts_until_it_fits():
    """When the joined text counts more tokens than its parts, the room shrinks and the cut is redone."""
    text, spans = mp.assemble([SENTENCE], REVIEWS)
    full = prompt_tokens_of(text)
    settings = dataclasses.replace(SETTINGS, max_tokens=10, context_length=full - 20 + 10)
    server = FakeServer(chat=[answer(token_offset=3)])
    server.routes["/tokenize"] = lambda body: httpx2.Response(200, json={"tokens": server.token_ids(body["content"])
                                                                         + [0] * (3 * ("..." in body["content"]
                                                                                       and body["add_special"]))})
    out, _ = gen(server, settings, text, spans)
    # round 1: c = 25 counts full - 20 + 3, too many by 3 -> round 2: c = 23 counts full - 24 + 3
    assert (out.status, out.trimmed, out.prompt_tokens) == ("ok", True, full - 21)
    assert sum(path == "/apply-template" for path, _, _ in server.requests) == 3


def test_generate_too_long_when_cutting_reviews_is_not_enough():
    text, spans = mp.assemble([SENTENCE], REVIEWS)
    server = FakeServer()
    out, _ = gen(server, dataclasses.replace(SETTINGS, max_tokens=10, context_length=15), text, spans)
    assert out.status == "too_long" and not out.trimmed and "리뷰를 줄여도" in out.error
    assert server.chat_bodies() == []


def test_detokenize_nothing_sends_nothing():
    server = FakeServer()

    async def go():
        client = server.client()
        try:
            return await mp.detokenize(client, SETTINGS, [])
        finally:
            await client.close()
    assert asyncio.run(go()) == "" and server.requests == []


# ---------------------------------------------------------------- stage helpers

def test_latest_log_lines(tmp_path):
    log = tmp_path / "log.jsonl"
    rows = [
        {"item_idx": 0, "raw_sha256": "h0", "status": "ok", "text": "first"},
        {"item_idx": 0, "raw_sha256": "h0", "status": "content_failed"},     # a success is never replaced
        {"item_idx": 1, "raw_sha256": "old", "status": "ok"},                # made from another raw profile
        {"item_idx": 1, "raw_sha256": "h1", "status": "too_long"},
        {"item_idx": 1, "raw_sha256": "h1", "status": "transient_failed"},   # the latest failure counts
        {"item_idx": 9, "raw_sha256": "h1", "status": "ok"},                 # no such entity
    ]
    log.write_text("".join(json.dumps(r) + "\n" for r in rows) + '{"item_idx": 2, "raw_', encoding="utf-8")
    latest = mp.latest_log_lines(log, "item_idx", ["h0", "h1", "h2"])
    assert latest == {0: rows[0], 1: rows[4]}
    assert mp.latest_log_lines(tmp_path / "none.jsonl", "item_idx", ["h0"]) == {}


def test_open_log_closes_a_cut_line(tmp_path):
    log = tmp_path / "llm" / "log.jsonl"
    log.parent.mkdir()
    log.write_text('{"a": 1}\n{"b": ', encoding="utf-8")
    with mp.open_log(log) as f:
        f.write('{"c": 3}\n')
    assert log.read_text(encoding="utf-8").splitlines() == ['{"a": 1}', '{"b": ', '{"c": 3}']
    with mp.open_log(tmp_path / "new" / "log.jsonl") as f:     # creates the folder and the file
        f.write("x\n")


@pytest.mark.parametrize("seconds, text", [(30, "1분 미만"), (150, "2분"), (3725, "1시간 2분")])
def test_format_duration(seconds, text):
    assert mp.format_duration(seconds) == text


def test_progress_line():
    assert mp.progress_line(100, 400, 2, 50.0) == "진행: 100 / 400 (25.0%), 실패 2, 남은 시간 약 2분"


def test_llm_stats():
    ok = {"status": "ok", "attempt": 2, "transient_retries": 1, "prompt_tokens": 100, "completion_tokens": 50,
          "trimmed": True, "text": "word " * 151}
    failed = {"status": "too_long", "attempt": 0, "transient_retries": 0, "prompt_tokens": 9000,
              "completion_tokens": None, "text": None}
    stats = mp.llm_stats({0: ok, 1: failed}, 3, "item")
    assert stats["ok"] == 1 and stats["failed"] == {"too_long": 1, "content_failed": 0, "transient_failed": 0}
    assert (stats["not_run"], stats["transient_retries"], stats["content_retries"], stats["over_word_limit"]) == (1, 1, 1, 1)
    assert stats["trimmed"] == 1
    old_line = {k: v for k, v in ok.items() if k != "trimmed"}                    # log lines from before trimming
    assert mp.llm_stats({0: old_line}, 1, "item")["trimmed"] == 0
    assert stats["reviews_dropped"] == 0                                          # lines from before reviews_dropped
    assert mp.llm_stats({0: {**ok, "reviews_dropped": True}}, 1, "item")["reviews_dropped"] == 1
    assert stats["prompt_tokens"]["max"] == 9000 and stats["words"]["median"] == 151


# ---------------------------------------------------------------- the item_llm stage

TOY_PROMPTS = {"item": "Summarize the item.", "aux": "Summarize the entity.", "user": "Summarize the user."}


@dataclasses.dataclass
class Stage:
    """A toy domain (4 items) behind a fake llama-server. Replace `server` to change how it answers."""
    domain: Path
    config: Path
    prompts: Path
    server: FakeServer

    @property
    def out(self) -> Path:
        return self.domain / "profile" / "v1_qwen3-4b"

    def cli(self, stage="item_llm") -> int:
        return mp.main([str(self.domain), "--prep", "v1", "--config", str(self.config), "--stage", stage])

    def set_config(self, **changes):
        self.config.write_text(json.dumps({**SETTINGS.as_dict(), **changes}), encoding="utf-8")

    def meta(self) -> dict:
        return json.loads((self.out / "meta.json").read_text(encoding="utf-8"))

    def record(self) -> dict:
        return self.meta()["stages"]["item_llm"]

    def jsonl(self, name: str) -> list:
        return [json.loads(line) for line in (self.out / name).read_text(encoding="utf-8").splitlines()]


def make_stage(tmp_path, monkeypatch, run_item_raw=True) -> Stage:
    domain = tmp_path / "toy"
    write_raw(domain / "raw", TOY_RAW)
    pp.preprocess(pp.Config(domain_dir=domain, version="v1", user_min_interactions=3))
    prompts = tmp_path / "prompts"
    prompts.mkdir()
    (prompts / "toy.json").write_text(json.dumps(TOY_PROMPTS), encoding="utf-8")
    monkeypatch.setattr(profiles_prompts, "PROMPTS_DIR", prompts)
    config = tmp_path / "configs" / "qwen3-4b.json"
    config.parent.mkdir()
    st = Stage(domain, config, prompts, FakeServer())
    st.set_config()
    real_make_client = profiles_server.make_client
    monkeypatch.setattr(profiles_server, "make_client", lambda settings, http_client=None: real_make_client(
        settings, httpx2.AsyncClient(transport=httpx2.MockTransport(lambda request: st.server(request)))))
    if run_item_raw:
        assert st.cli("item_raw") == 0
    return st


@pytest.fixture
def stage(tmp_path, monkeypatch) -> Stage:
    return make_stage(tmp_path, monkeypatch)


def test_item_llm_writes_log_final_profiles_and_meta(stage):
    assert stage.cli() == 0
    raw = stage.jsonl("raw/item_raw_profiles.jsonl")
    final = stage.jsonl("llm/item_llm_profiles.jsonl")
    assert [(r["item_idx"], r["item_id"]) for r in final] == [(r["item_idx"], r["item_id"]) for r in raw]
    assert list(final[0]) == ["item_idx", "item_id", "text"] and final[0]["text"] == "'Book A' is a short novel."

    lines = stage.jsonl("llm/item_llm_log.jsonl")
    assert sorted(line["item_idx"] for line in lines) == list(range(len(raw)))
    assert all(line["status"] == "ok" and line["raw_sha256"] == mp.text_hash(raw[line["item_idx"]]["text"])
               for line in lines)
    assert list(lines[0]) == ["item_idx", "raw_sha256", "status", "attempt", "temperature", "top_p", "seed",
                              "finish_reason", "prompt_tokens", "completion_tokens", "transient_retries", "trimmed",
                              "reviews_dropped", "text", "error", "time"]
    bodies = stage.server.chat_bodies()                          # one request per item: item prompt + raw profile
    assert sorted(b["messages"][1]["content"] for b in bodies) == sorted(r["text"] for r in raw)
    assert all(b["messages"] == mp.chat_messages("Summarize the item.", b["messages"][1]["content"]) for b in bodies)

    rec = stage.record()
    assert (rec["status"], rec["count"], rec["prompt"]) == ("done", len(raw), "Summarize the item.")
    assert list(rec["config"]) == list(mp.STAGE_CONFIG_KEYS["item_llm"])
    assert rec["inputs"] == {"raw/item_raw_profiles.jsonl": mp.file_hash(stage.out / "raw/item_raw_profiles.jsonl")}
    assert rec["output"] == mp.file_hash(stage.out / "llm/item_llm_profiles.jsonl")
    assert rec["env"]["server"] == {"models": ["Qwen3-4B"], "model_path": "/models/Qwen3-4B-Q4_K_M.gguf",
                                    "total_slots": 4, "n_ctx": 8192}
    assert rec["env"]["openai"] == openai.__version__ and "git_commit" in rec["env"]
    assert rec["stats"]["ok"] == len(raw) and sum(rec["stats"]["failed"].values()) == 0
    log = (stage.out / "profile.log").read_text(encoding="utf-8")
    assert "[item_llm] 시작" in log and "(서버 슬롯 4)" in log and "[item_llm] 완료: 4개" in log


def test_item_llm_needs_item_raw(tmp_path, monkeypatch, capsys):
    st = make_stage(tmp_path, monkeypatch, run_item_raw=False)
    assert st.cli() == 3
    assert "item_raw 단계가 끝나지 않았습니다" in capsys.readouterr().out


def test_item_llm_rerun_skips(stage, capsys):
    assert stage.cli() == 0
    sent = len(stage.server.chat_bodies())
    assert stage.cli() == 0
    assert "이미 완료되어 건너뜁니다" in capsys.readouterr().out and len(stage.server.chat_bodies()) == sent


def test_item_llm_ignores_keys_of_other_stages(stage, capsys):
    """Keys of later stages (aux_item_cap) and keys that only change how the server is reached do not
    invalidate a finished item_llm."""
    assert stage.cli() == 0
    stage.set_config(aux_item_cap=3, user_item_cap=3, concurrency=2, transient_retries=1)
    capsys.readouterr()
    assert stage.cli() == 0
    assert "이미 완료되어 건너뜁니다" in capsys.readouterr().out


def test_item_llm_failures_leave_it_incomplete_and_a_rerun_retries_only_them(stage, capsys):
    stage.set_config(concurrency=1, transient_retries=0)       # one by one, no waiting
    stage.server = FakeServer(chat=[status(503), answer(), status(503), answer()])
    assert stage.cli() == 4
    out = capsys.readouterr().out
    assert "미완료" in out and "transient_failed 2" in out and "item_idx 0 (I1): transient_failed" in out
    assert not (stage.out / "llm/item_llm_profiles.jsonl").exists()
    rec = stage.record()
    assert rec["status"] == "incomplete" and rec["stats"]["ok"] == 2 and rec["stats"]["failed"]["transient_failed"] == 2

    stage.server = FakeServer()
    assert stage.cli() == 0
    assert len(stage.server.chat_bodies()) == 2                # only the two failures are sent again
    assert len(stage.jsonl("llm/item_llm_profiles.jsonl")) == 4 and len(stage.jsonl("llm/item_llm_log.jsonl")) == 6
    assert stage.record()["status"] == "done"


def test_item_llm_too_long_inputs_are_not_sent(stage, capsys):
    stage.set_config(context_length=11, max_tokens=10)
    assert stage.cli() == 4
    assert stage.record()["stats"]["failed"]["too_long"] == 4 and stage.server.chat_bodies() == []
    assert "too_long" in capsys.readouterr().out


def test_item_llm_trims_reviews_of_long_inputs(stage):
    rows = stage.jsonl("raw/item_raw_profiles.jsonl")
    full = [prompt_tokens_of(r["text"], TOY_PROMPTS["item"]) for r in rows]
    bare = [prompt_tokens_of(mp.replace_spans(r["text"], r["review_spans"], ["..."] * len(r["review_spans"])),
                             TOY_PROMPTS["item"]) for r in rows]
    limit = max(bare)                                   # every item fits once its reviews are cut short
    long_ones = sum(f > limit for f in full)
    assert long_ones > 0                                # and some only fit that way
    stage.set_config(context_length=limit + 10, max_tokens=10)
    assert stage.cli() == 0
    assert sum(line["trimmed"] for line in stage.jsonl("llm/item_llm_log.jsonl")) == long_ones
    assert stage.record()["stats"]["trimmed"] == long_ones


def test_item_llm_warns_when_raw_profiles_have_no_spans(stage):
    raw = stage.out / "raw/item_raw_profiles.jsonl"
    rows = [{k: v for k, v in r.items() if k != "review_spans"} for r in stage.jsonl("raw/item_raw_profiles.jsonl")]
    raw.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    meta = stage.meta()
    meta["stages"]["item_raw"]["output"] = mp.file_hash(raw)       # as if item_raw had written this older format
    (stage.out / "meta.json").write_text(json.dumps(meta), encoding="utf-8")
    assert stage.cli() == 0
    assert "review_spans가 없어" in (stage.out / "profile.log").read_text(encoding="utf-8")


def test_item_llm_content_failures(stage):
    stage.set_config(concurrency=1)
    stage.server = FakeServer(chat=[answer("loop", finish="length")] * 12)
    assert stage.cli() == 4
    stats = stage.record()["stats"]
    assert stats["failed"]["content_failed"] == 4 and stats["content_retries"] == 8


def test_item_llm_token_mismatch_exit_5(stage, capsys):
    stage.server = FakeServer(chat=[answer(token_offset=1)] * 4)
    assert stage.cli() == 5
    assert "서버 오류" in capsys.readouterr().out and stage.record()["status"] == "incomplete"
    assert not (stage.out / "llm/item_llm_profiles.jsonl").exists()


def test_item_llm_wrong_model_exit_5(stage, capsys):
    stage.set_config(model="Other-8B")
    assert stage.cli() == 5
    assert "--alias Other-8B" in capsys.readouterr().out and stage.server.chat_bodies() == []


def test_item_llm_server_context_too_small_exit_5(stage, capsys):
    stage.server = FakeServer(**{"/props": lambda body: httpx2.Response(
        200, json={"default_generation_settings": {"n_ctx": 4096}, "total_slots": 2})})
    assert stage.cli() == 5
    assert "슬롯당 문맥 길이 4096" in capsys.readouterr().out


def test_item_llm_without_props_still_runs(stage):
    stage.server = FakeServer(**{"/props": lambda body: httpx2.Response(404, json={})})
    assert stage.cli() == 0
    assert stage.record()["env"]["server"]["n_ctx"] is None


def test_item_llm_server_down_exit_5(stage, capsys):
    stage.server = FakeServer(**{"/v1/models": raise_(httpx2.ConnectError("refused"))})
    assert stage.cli() == 5
    assert "서버에 연결할 수 없습니다" in capsys.readouterr().out


def test_item_llm_missing_prompts_exit_2(stage, capsys):
    (stage.prompts / "toy.json").unlink()
    assert stage.cli() == 2
    assert "프롬프트 파일이 없습니다" in capsys.readouterr().out


def test_item_llm_config_change_while_incomplete_stops(stage, capsys):
    stage.set_config(concurrency=1, transient_retries=0)
    stage.server = FakeServer(chat=[status(503)])
    assert stage.cli() == 4
    stage.set_config(concurrency=1, transient_retries=0, temperature=0.5)
    capsys.readouterr()
    assert stage.cli() == 3
    out = capsys.readouterr().out
    assert "진행 중이지만" in out and "설정 temperature: 기록 0.0, 지금 0.5" in out


def drop_recorded_key(stage: Stage, key: str):
    """As if item_llm had been recorded before `key` existed."""
    meta = stage.meta()
    del meta["stages"]["item_llm"]["config"][key]
    (stage.out / "meta.json").write_text(json.dumps(meta), encoding="utf-8")


def test_item_llm_retry_keys_do_not_matter_without_retried_successes(stage, capsys):
    assert stage.cli() == 0                                     # every item on the first attempt
    stage.set_config(content_retries=1, retry_temperature=0.5, retry_top_p=1.0)
    capsys.readouterr()
    assert stage.cli() == 0
    assert "이미 완료되어 건너뜁니다" in capsys.readouterr().out


def test_item_llm_retry_key_change_after_a_retried_success_stops(stage, capsys):
    stage.server = FakeServer(chat=[answer(finish="length")])  # one item needs a retry
    assert stage.cli() == 0 and stage.record()["stats"]["content_retries"] == 1
    stage.set_config(retry_top_p=1.0)
    assert stage.cli() == 3
    assert "설정 retry_top_p: 기록 0.8, 지금 1.0" in capsys.readouterr().out


def test_item_llm_done_before_retry_top_p_existed_stays_valid(stage, capsys):
    assert stage.cli() == 0
    drop_recorded_key(stage, "retry_top_p")
    capsys.readouterr()
    assert stage.cli() == 0
    assert "이미 완료되어 건너뜁니다" in capsys.readouterr().out


def test_item_llm_incomplete_before_retry_top_p_existed_resumes(stage):
    """The book aux case: a content failure left with the old retries; rerun with retry_top_p set."""
    stage.set_config(concurrency=1)
    stage.server = FakeServer(chat=[answer("loop", finish="length")] * 3)
    assert stage.cli() == 4
    drop_recorded_key(stage, "retry_top_p")
    stage.server = FakeServer()
    assert stage.cli() == 0
    assert len(stage.server.chat_bodies()) == 1                # only the failed item is sent again
    rec = stage.record()
    assert rec["status"] == "done" and rec["config"]["retry_top_p"] == 0.8


def test_item_llm_retry_key_change_while_incomplete_after_a_retried_success_stops(stage, capsys):
    stage.set_config(concurrency=1, transient_retries=0)
    stage.server = FakeServer(chat=[answer(finish="length"), answer(), status(503)])   # item 0 retried, item 1 fails
    assert stage.cli() == 4
    stage.set_config(concurrency=1, transient_retries=0, retry_temperature=0.5)
    capsys.readouterr()
    assert stage.cli() == 3
    out = capsys.readouterr().out
    assert "진행 중이지만" in out and "설정 retry_temperature: 기록 0.7, 지금 0.5" in out


def test_item_llm_prompt_change_after_done_stops(stage, capsys):
    assert stage.cli() == 0
    (stage.prompts / "toy.json").write_text(json.dumps({**TOY_PROMPTS, "item": "Other."}), encoding="utf-8")
    assert stage.cli() == 3
    assert "프롬프트가 기록과 다릅니다" in capsys.readouterr().out


def test_item_llm_raw_changed_after_item_raw_stops(stage, capsys):
    raw = stage.out / "raw/item_raw_profiles.jsonl"
    raw.write_text(raw.read_text(encoding="utf-8").replace("Some users say", "Users say"), encoding="utf-8")
    assert stage.cli() == 3
    assert "item_raw 기록 이후 바뀌었습니다" in capsys.readouterr().out


def test_item_llm_final_file_without_done_record_stops(stage, capsys):
    stage.set_config(concurrency=1, transient_retries=0)
    stage.server = FakeServer(chat=[status(503)])
    assert stage.cli() == 4
    (stage.out / "llm/item_llm_profiles.jsonl").write_text("", encoding="utf-8")
    assert stage.cli() == 3
    assert "완료 기록이 없습니다" in capsys.readouterr().out


def test_item_llm_log_without_record_stops(stage, capsys):
    (stage.out / "llm").mkdir()
    (stage.out / "llm/item_llm_log.jsonl").write_text("", encoding="utf-8")
    assert stage.cli() == 3
    assert "기록이 없습니다" in capsys.readouterr().out


# ---------------------------------------------------------------- the aux_llm stage (same code as item_llm)

@pytest.fixture
def aux_stage(stage) -> Stage:
    """The toy domain with item_llm and aux_raw done (2 aux)."""
    assert stage.cli() == 0 and stage.cli("aux_raw") == 0
    stage.server = FakeServer()
    return stage


def test_aux_llm_writes_log_final_profiles_and_meta(aux_stage):
    assert aux_stage.cli("aux_llm") == 0
    raw = aux_stage.jsonl("raw/aux_raw_profiles.jsonl")
    final = aux_stage.jsonl("llm/aux_llm_profiles.jsonl")
    assert [(r["aux_idx"], r["aux_id"]) for r in final] == [(0, "A1"), (1, "A2")]
    assert list(final[0]) == ["aux_idx", "aux_id", "text"]

    lines = aux_stage.jsonl("llm/aux_llm_log.jsonl")
    assert sorted(line["aux_idx"] for line in lines) == [0, 1]
    assert all(line["status"] == "ok" and not line["trimmed"] and
               line["raw_sha256"] == mp.text_hash(raw[line["aux_idx"]]["text"]) for line in lines)
    bodies = aux_stage.server.chat_bodies()                      # the aux prompt + the aux raw profile
    assert sorted(b["messages"][1]["content"] for b in bodies) == sorted(r["text"] for r in raw)
    assert all(b["messages"][0]["content"] == "Summarize the entity." for b in bodies)

    meta = aux_stage.meta()
    rec = meta["stages"]["aux_llm"]
    assert (rec["status"], rec["count"], rec["prompt"]) == ("done", 2, "Summarize the entity.")
    assert list(rec["config"]) == list(mp.LLM_CONFIG_KEYS)
    assert rec["inputs"] == {"raw/aux_raw_profiles.jsonl": mp.file_hash(aux_stage.out / "raw/aux_raw_profiles.jsonl")}
    assert rec["output"] == mp.file_hash(aux_stage.out / "llm/aux_llm_profiles.jsonl")
    assert meta["stages"]["item_llm"]["status"] == "done"       # the item stages are left as they were
    log = (aux_stage.out / "profile.log").read_text(encoding="utf-8")
    assert "[aux_llm] 완료: 2개" in log and "단어 제한(150)" in log
    assert "review_spans가 없어" not in log                      # aux profiles have no reviews, nothing to warn about


def test_aux_llm_needs_aux_raw(stage, capsys):
    assert stage.cli() == 0                                      # item_llm done, aux_raw not run
    assert stage.cli("aux_llm") == 3
    assert "aux_raw 단계가 끝나지 않았습니다" in capsys.readouterr().out


def test_aux_llm_too_long_has_no_reviews_to_trim(aux_stage, capsys):
    aux_stage.set_config(context_length=30, max_tokens=10)
    assert aux_stage.cli("aux_llm") == 4
    stats = aux_stage.meta()["stages"]["aux_llm"]["stats"]
    assert stats["failed"]["too_long"] == 2 and aux_stage.server.chat_bodies() == []
    out = capsys.readouterr().out
    assert "aux_idx 0 (A1): too_long" in out and "줄일 리뷰 없음" in out


def test_aux_llm_rerun_skips(aux_stage, capsys):
    assert aux_stage.cli("aux_llm") == 0
    sent = len(aux_stage.server.chat_bodies())
    assert aux_stage.cli("aux_llm") == 0
    assert "이미 완료되어 건너뜁니다" in capsys.readouterr().out and len(aux_stage.server.chat_bodies()) == sent


# ---------------------------------------------------------------- the user_llm stage (same code as item_llm)

@pytest.fixture
def user_stage(stage) -> Stage:
    """The toy domain with item_llm and user_raw done (3 users)."""
    assert stage.cli() == 0 and stage.cli("user_raw") == 0
    stage.server = FakeServer()
    return stage


def test_user_llm_writes_log_final_profiles_and_meta(user_stage):
    assert user_stage.cli("user_llm") == 0
    raw = user_stage.jsonl("raw/user_raw_profiles.jsonl")
    final = user_stage.jsonl("llm/user_llm_profiles.jsonl")
    assert [(r["user_idx"], r["user_id"]) for r in final] == [(0, "U1"), (1, "U2"), (2, "U3")]
    assert list(final[0]) == ["user_idx", "user_id", "text"]

    lines = user_stage.jsonl("llm/user_llm_log.jsonl")
    assert sorted(line["user_idx"] for line in lines) == [0, 1, 2]
    assert all(line["status"] == "ok" and line["raw_sha256"] == mp.text_hash(raw[line["user_idx"]]["text"])
               for line in lines)
    bodies = user_stage.server.chat_bodies()                     # the user prompt + the user raw profile
    assert sorted(b["messages"][1]["content"] for b in bodies) == sorted(r["text"] for r in raw)
    assert all(b["messages"][0]["content"] == "Summarize the user." for b in bodies)

    meta = user_stage.meta()
    rec = meta["stages"]["user_llm"]
    assert (rec["status"], rec["count"], rec["prompt"]) == ("done", 3, "Summarize the user.")
    assert list(rec["config"]) == list(mp.LLM_CONFIG_KEYS)
    assert rec["inputs"] == {"raw/user_raw_profiles.jsonl": mp.file_hash(user_stage.out / "raw/user_raw_profiles.jsonl")}
    assert rec["output"] == mp.file_hash(user_stage.out / "llm/user_llm_profiles.jsonl")
    log = (user_stage.out / "profile.log").read_text(encoding="utf-8")
    assert "[user_llm] 완료: 3개" in log and "단어 제한(100)" in log and "review_spans가 없어" not in log


def test_user_llm_needs_user_raw(stage, capsys):
    assert stage.cli() == 0                                      # item_llm done, user_raw not run
    assert stage.cli("user_llm") == 3
    assert "user_raw 단계가 끝나지 않았습니다" in capsys.readouterr().out


def test_user_llm_trims_the_reviews_of_a_long_user(user_stage):
    raw = {r["user_id"]: r for r in user_stage.jsonl("raw/user_raw_profiles.jsonl")}
    u3 = raw["U3"]                                               # two lines, one review each ("u3 on i3", "u3 on i4")
    full = prompt_tokens_of(u3["text"], "Summarize the user.")
    user_stage.set_config(context_length=full - 2 + 10, max_tokens=10)   # U3 is 2 tokens too long
    assert user_stage.cli("user_llm") == 0
    line = next(l for l in user_stage.jsonl("llm/user_llm_log.jsonl") if l["user_idx"] == u3["user_idx"])
    assert (line["status"], line["trimmed"], line["prompt_tokens"]) == ("ok", True, full - 2)
    sent = next(b["messages"][1]["content"] for b in user_stage.server.chat_bodies()
                if b["messages"][1]["content"].count("\n- ") == 2)
    assert sent == mp.replace_spans(u3["text"], u3["review_spans"], ["u3 on...", "u3 on..."])
    assert user_stage.meta()["stages"]["user_llm"]["stats"]["trimmed"] >= 1


def test_user_llm_warns_when_raw_profiles_have_no_spans(user_stage):
    raw = user_stage.out / "raw/user_raw_profiles.jsonl"
    rows = [{k: v for k, v in r.items() if k != "review_spans"} for r in user_stage.jsonl("raw/user_raw_profiles.jsonl")]
    raw.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    meta = user_stage.meta()
    meta["stages"]["user_raw"]["output"] = mp.file_hash(raw)
    (user_stage.out / "meta.json").write_text(json.dumps(meta), encoding="utf-8")
    assert user_stage.cli("user_llm") == 0
    assert "review_spans가 없어" in (user_stage.out / "profile.log").read_text(encoding="utf-8")


# ---------------------------------------------------------------- --stage all (generalization design 4.2)

def started_stages(stage: Stage) -> list:
    """Stage names in the order their "시작" lines appear in profile.log."""
    lines = (stage.out / "profile.log").read_text(encoding="utf-8").splitlines()
    return [line.split("[")[1].split("]")[0] for line in lines if "] 시작" in line]


def test_all_builds_every_profile_from_prep(tmp_path, monkeypatch, capsys):
    st = make_stage(tmp_path, monkeypatch, run_item_raw=False)
    assert st.cli("all") == 0
    assert started_stages(st) == list(mp.ALL_STAGES)
    meta = st.meta()
    assert {s: meta["stages"][s]["status"] for s in mp.ALL_STAGES} == dict.fromkeys(mp.ALL_STAGES, "done")
    assert [len(st.jsonl(f"llm/{kind}_llm_profiles.jsonl")) for kind in ("item", "aux", "user")] == [4, 2, 3]
    assert "[all] 6단계가 모두 끝났습니다" in capsys.readouterr().out


def test_all_rerun_skips_every_stage_without_the_server(tmp_path, monkeypatch, capsys):
    """Finished LLM stages are skipped before reaching the server, so a rerun works with it off (the
    pipeline asks to turn it off before the embeddings, generalization design 5.2)."""
    st = make_stage(tmp_path, monkeypatch, run_item_raw=False)
    assert st.cli("all") == 0
    before = st.meta()
    capsys.readouterr()
    st.server = FakeServer(**{path: raise_(httpx2.ConnectError("refused"))
                              for path in ("/v1/models", "/props", "/apply-template", "/tokenize", "/v1/chat/completions")})
    assert st.cli("all") == 0
    assert capsys.readouterr().out.count("이미 완료되어 건너뜁니다") == 6
    assert st.server.requests == [] and st.meta() == before


def test_all_stops_at_an_incomplete_stage_and_a_rerun_goes_on(tmp_path, monkeypatch, capsys):
    st = make_stage(tmp_path, monkeypatch, run_item_raw=False)
    server = FakeServer()

    def chat(body):   # aux answers are cut off (finish_reason length), so aux_llm stays incomplete
        finish = "length" if body["messages"][0]["content"] == TOY_PROMPTS["aux"] else "stop"
        return answer(finish=finish)(body, server)
    server.routes["/v1/chat/completions"] = chat
    st.server = server
    assert st.cli("all") == 4
    assert "[all] aux_llm에서 멈췄습니다 (종료 코드 4)" in capsys.readouterr().out
    meta = st.meta()
    assert meta["stages"]["aux_llm"]["status"] == "incomplete"
    assert "user_raw" not in meta["stages"] and "user_llm" not in meta["stages"]

    st.server = FakeServer()
    assert st.cli("all") == 0
    systems = [body["messages"][0]["content"] for body in st.server.chat_bodies()]
    assert TOY_PROMPTS["item"] not in systems                    # item_llm was done: nothing sent again
    assert systems.count(TOY_PROMPTS["aux"]) == 2 and systems.count(TOY_PROMPTS["user"]) == 3
    assert all(st.meta()["stages"][s]["status"] == "done" for s in mp.ALL_STAGES)


def test_all_without_domain_file_creates_nothing(tmp_path, monkeypatch, capsys):
    st = make_stage(tmp_path, monkeypatch, run_item_raw=False)
    (st.prompts / "toy.json").unlink()
    assert st.cli("all") == 2
    assert "프롬프트 파일이 없습니다" in capsys.readouterr().out and not st.out.exists()

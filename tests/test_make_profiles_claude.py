"""LLM stages of make_profiles.py with the Claude API (LLM profile design 6.7), against a fake API behind
the real anthropic SDK (no network, no key needed)."""

import asyncio
import dataclasses
import json
from pathlib import Path

import pytest

anthropic = pytest.importorskip("anthropic")
httpx2 = pytest.importorskip("httpx2")

import make_profiles as mp
import profiles.prompts as profiles_prompts  # noqa: E402  (where PROMPTS_DIR is read)
import profiles.llm_server as profiles_server  # noqa: E402  (where make_client is looked up)
import preprocess as pp
from dataset_fixtures import write_raw
from test_make_profiles import TOY_RAW

ROOT = Path(__file__).resolve().parent.parent
CLAUDE = mp.load_settings(ROOT / "configs" / "profile" / "claude-haiku-5-5.json")
TOY_PROMPTS = {"item": "Summarize the item.", "aux": "Summarize the entity.", "user": "Summarize the user."}


class FakeClaude:
    """A stand-in for the Claude API. /v1/messages answers with a short profile; /v1/models/<id> describes the
    model. `routes` overrides a path with fn(body) -> httpx2.Response (or raises, like a dropped connection).
    `messages` scripts the /v1/messages answers in order, fn(body) each; after the script, the default answer."""

    def __init__(self, messages=(), **routes):
        self.requests = []
        self.routes = routes
        self.messages = list(messages)

    def __call__(self, request):
        path, body = request.url.path, json.loads(request.content or b"null")
        self.requests.append((path, body, request.headers))
        if path in self.routes:
            return self.routes[path](body)
        if path == "/v1/messages":
            return (self.messages.pop(0) if self.messages else reply())(body)
        if path.startswith("/v1/models/"):
            return httpx2.Response(200, json={"id": path.rsplit("/", 1)[1], "type": "model",
                                              "display_name": "Claude Haiku 5.5", "created_at": "2026-01-01T00:00:00Z"})
        return httpx2.Response(404, json={"type": "error", "error": {"type": "not_found_error", "message": "nope"}})

    def bodies(self) -> list:
        return [body for path, body, _ in self.requests if path == "/v1/messages"]

    def client(self, settings=CLAUDE):
        return mp.make_client(settings, http_client=httpx2.AsyncClient(transport=httpx2.MockTransport(self)))


def reply(text="'Book A' is a short novel.", stop="end_turn", input_tokens=50, output_tokens=8):
    def answer(body):
        content = [] if text is None else [{"type": "text", "text": text}]
        return httpx2.Response(200, json={
            "id": "msg_1", "type": "message", "role": "assistant", "model": body["model"], "content": content,
            "stop_reason": stop, "stop_sequence": None,
            "usage": {"input_tokens": input_tokens, "output_tokens": output_tokens}})
    return answer


def status(code):
    return lambda body: httpx2.Response(code, json={"type": "error", "error": {"type": "x", "message": f"status {code}"}})


def raise_(exc):
    def fail(body):
        raise exc
    return fail


@pytest.fixture(autouse=True)
def keys(monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key")
    monkeypatch.setenv("ANTHROPIC_WORKSPACE_ID", "wrkspc_test")


def generate(fake: FakeClaude, settings=CLAUDE, prompt="Be brief.", raw="'Book A' lists 'X' as its author.", spans=None):
    async def go():
        client = fake.client(settings)
        try:
            return await mp.generate(client, settings, prompt, raw, spans, sleep=lambda s: asyncio.sleep(0))
        finally:
            await client.close()
    return asyncio.run(go())


# ---------------------------------------------------------------- config

def test_repo_claude_config():
    assert CLAUDE.claude and CLAUDE.model == "claude-haiku-5-5"
    assert (CLAUDE.thinking, CLAUDE.effort, CLAUDE.workspace_env) == ("disabled", "low", "ANTHROPIC_WORKSPACE_ID")
    assert list(CLAUDE.as_dict()) == list(mp.CLAUDE_CONFIG_KEYS)
    assert CLAUDE.base_url is CLAUDE.temperature is CLAUDE.context_length is None


def test_llama_config_is_not_claude():
    s = mp.load_settings(ROOT / "configs" / "profile" / "qwen3-4b.json")
    assert not s.claude and s.backend is None and list(s.as_dict()) == list(mp.CONFIG_KEYS)


@pytest.mark.parametrize("change, message", [
    ({"backend": "openai"}, "backend의 값은 'claude'"),
    ({"base_url": "http://x"}, "알 수 없는 키가 있습니다: base_url"),
    ({"temperature": 0.0}, "알 수 없는 키가 있습니다: temperature"),
    ({"workspace_env": None}, "빠진 키가 있습니다: workspace_env"),
    ({"thinking": "enabled"}, "thinking의 값은 disabled, adaptive"),
    ({"effort": "huge"}, "effort의 값은 low, medium"),
    ({"workspace_env": "1BAD"}, "workspace_env는 환경변수 이름"),
    ({"model": " "}, "model의 값이 비어 있습니다"),
    ({"max_tokens": 0}, "max_tokens의 값은 1 이상"),
    ({"content_retries": -1}, "content_retries의 값은 0 이상"),
])
def test_claude_config_errors(tmp_path, change, message):
    data = {**CLAUDE.as_dict(), **change}
    data = {k: v for k, v in data.items() if v is not None}
    path = tmp_path / "c.json"
    path.write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(ValueError, match=message):
        mp.load_settings(path)


def test_stage_config_of_claude_llm_stages():
    assert mp.stage_config("item_llm", CLAUDE) == {"backend": "claude", "model": "claude-haiku-5-5",
                                                   "thinking": "disabled", "effort": "low", "max_tokens": 1024,
                                                   "content_retries": 2}
    assert mp.stage_config("item_raw", CLAUDE) == {"seed": 2020, "item_review_cap": 5}


def test_require_llm_package_needs_the_key(monkeypatch):
    mp.require_llm_package(CLAUDE)
    monkeypatch.delenv("ANTHROPIC_API_KEY")
    with pytest.raises(ValueError, match="환경변수 ANTHROPIC_API_KEY에 Claude API 키가 없습니다"):
        mp.require_llm_package(CLAUDE)


# ---------------------------------------------------------------- one entity

def test_request_body_and_headers():
    fake = FakeClaude()
    out = generate(fake)
    assert out.status == "ok"
    [(path, body, headers)] = fake.requests
    assert body == {"model": "claude-haiku-5-5", "max_tokens": 1024, "system": "Be brief.",
                    "messages": [{"role": "user", "content": "'Book A' lists 'X' as its author."}],
                    "thinking": {"type": "disabled"}, "output_config": {"effort": "low"}}
    assert headers["authorization"] == "Bearer test-key" and headers["anthropic-workspace-id"] == "wrkspc_test"


def test_no_workspace_header_without_a_workspace(monkeypatch):
    monkeypatch.setenv("ANTHROPIC_WORKSPACE_ID", "")
    fake = FakeClaude()
    generate(fake)
    assert "anthropic-workspace-id" not in fake.requests[0][2]


def test_ok_outcome_takes_the_usage_counts():
    out = generate(FakeClaude(messages=[reply(text="  A short novel.\n", input_tokens=77, output_tokens=5)]))
    assert out.as_dict() == {"status": "ok", "attempt": 1, "temperature": None, "top_p": None, "seed": None,
                             "finish_reason": "end_turn", "prompt_tokens": 77, "completion_tokens": 5,
                             "transient_retries": 0, "trimmed": False, "reviews_dropped": False, "text": "A short novel.",
                             "error": None}


@pytest.mark.parametrize("first", [reply(stop="max_tokens"), reply(text="  "), reply(text=None),
                                   reply(stop="refusal")])
def test_content_failure_is_sent_again_unchanged(first):
    fake = FakeClaude(messages=[first])
    out = generate(fake)
    assert (out.status, out.attempt) == ("ok", 2)
    assert fake.bodies()[0] == fake.bodies()[1]


def test_content_failed_after_the_retries():
    fake = FakeClaude(messages=[reply(stop="max_tokens")] * 3)
    out = generate(fake)
    assert (out.status, out.attempt, out.finish_reason) == ("content_failed", 3, "max_tokens")
    assert "stop_reason=max_tokens" in out.error and len(fake.bodies()) == 3


SENTENCES = "'Book A' lists 'X' as its author."
WITH_REVIEWS, SPANS = mp.assemble([SENTENCES], ["a', 'b", "c"])


def test_refused_to_the_end_goes_once_more_without_reviews():
    fake = FakeClaude(messages=[reply(stop="refusal")] * 3)
    out = generate(fake, raw=WITH_REVIEWS, spans=SPANS)
    assert (out.status, out.attempt, out.reviews_dropped, out.finish_reason) == ("ok", 4, True, "end_turn")
    assert [body["messages"][0]["content"] for body in fake.bodies()] == [WITH_REVIEWS] * 3 + [SENTENCES]


@pytest.mark.parametrize("answers, raw, spans", [
    ([reply(stop="refusal")] * 3, WITH_REVIEWS, None),                                   # no review_spans
    ([reply(stop="refusal")] * 3, SENTENCES, []),                                        # no reviews
    ([reply(stop="refusal")] * 3, *mp.assemble([], ["only a review"])),                  # nothing left without them
    ([reply(stop="refusal")] * 2 + [reply(stop="max_tokens")], WITH_REVIEWS, SPANS),     # the last is no refusal
])
def test_no_attempt_without_reviews(answers, raw, spans):
    fake = FakeClaude(messages=answers)
    out = generate(fake, raw=raw, spans=spans)
    assert (out.status, out.attempt, out.reviews_dropped) == ("content_failed", 3, False)
    assert len(fake.bodies()) == 3 and out.error.startswith("재시도 2번 후에도 내용 실패")


def test_refused_also_without_reviews():
    out = generate(FakeClaude(messages=[reply(stop="refusal")] * 4), raw=WITH_REVIEWS, spans=SPANS)
    assert (out.status, out.attempt, out.reviews_dropped) == ("content_failed", 4, True)
    assert out.error == "재시도 2번, 리뷰를 뺀 시도 후에도 내용 실패: stop_reason=refusal"


@pytest.mark.parametrize("fail", [status(429), status(529), status(500), raise_(httpx2.ConnectError("refused"))])
def test_transient_errors_are_retried(fail):
    out = generate(FakeClaude(messages=[fail, fail, reply()]))
    assert (out.status, out.transient_retries, out.attempt) == ("ok", 2, 1)


def test_transient_failed_after_the_retries():
    settings = dataclasses.replace(CLAUDE, transient_retries=1)
    out = generate(FakeClaude(messages=[status(529)] * 2), settings)
    assert (out.status, out.transient_retries) == ("transient_failed", 1) and "HTTP 529" in out.error


@pytest.mark.parametrize("code", [400, 401, 403, 404])
def test_refused_requests_stop_the_stage(code):
    with pytest.raises(mp.ServerError, match=f"HTTP {code}"):
        generate(FakeClaude(messages=[status(code)]))


def server_info(fake: FakeClaude):
    async def go():
        client = fake.client()
        try:
            return await mp.server_info(client, CLAUDE)
        finally:
            await client.close()
    return asyncio.run(go())


def test_server_info_checks_the_model():
    fake = FakeClaude()
    assert server_info(fake) == {"api": "claude", "models": ["claude-haiku-5-5"], "display_name": "Claude Haiku 5.5",
                                 "total_slots": None}
    assert fake.requests[0][0] == "/v1/models/claude-haiku-5-5"


@pytest.mark.parametrize("route, message", [
    (status(404), "HTTP 404"),
    (status(401), "HTTP 401"),
    (raise_(httpx2.ConnectError("refused")), "Claude API에 연결할 수 없습니다"),
])
def test_server_info_failures_stop(route, message):
    with pytest.raises(mp.ServerError, match=message):
        server_info(FakeClaude(**{"/v1/models/claude-haiku-5-5": route}))


# ---------------------------------------------------------------- stages

@dataclasses.dataclass
class Stage:
    """A toy domain (4 items) behind the fake Claude API. Replace `api` to change how it answers."""
    domain: Path
    config: Path
    api: FakeClaude

    @property
    def out(self) -> Path:
        return self.domain / "profile" / "v1_claude-haiku-5-5"

    def cli(self, stage="item_llm") -> int:
        return mp.main([str(self.domain), "--prep", "v1", "--config", str(self.config), "--stage", stage])

    def set_config(self, **changes):
        self.config.write_text(json.dumps({**CLAUDE.as_dict(), **changes}), encoding="utf-8")

    def meta(self) -> dict:
        return json.loads((self.out / "meta.json").read_text(encoding="utf-8"))

    def jsonl(self, name: str) -> list:
        return [json.loads(line) for line in (self.out / name).read_text(encoding="utf-8").splitlines()]


@pytest.fixture
def stage(tmp_path, monkeypatch) -> Stage:
    domain = tmp_path / "toy"
    write_raw(domain / "raw", TOY_RAW)
    pp.preprocess(pp.Config(domain_dir=domain, version="v1", user_min_interactions=3))
    prompts = tmp_path / "prompts"
    prompts.mkdir()
    (prompts / "toy.json").write_text(json.dumps(TOY_PROMPTS), encoding="utf-8")
    monkeypatch.setattr(profiles_prompts, "PROMPTS_DIR", prompts)
    config = tmp_path / "configs" / "claude-haiku-5-5.json"
    config.parent.mkdir()
    st = Stage(domain, config, FakeClaude())
    st.set_config()
    real_make_client = profiles_server.make_client
    monkeypatch.setattr(profiles_server, "make_client", lambda settings, http_client=None: real_make_client(
        settings, httpx2.AsyncClient(transport=httpx2.MockTransport(lambda request: st.api(request)))))
    return st


def test_all_stages_with_the_claude_api(stage, capsys):
    assert stage.cli("all") == 0
    assert [len(stage.jsonl(f"llm/{kind}_llm_profiles.jsonl")) for kind in ("item", "aux", "user")] == [4, 2, 3]
    systems = [body["system"] for body in stage.api.bodies()]
    assert [systems.count(TOY_PROMPTS[k]) for k in ("item", "aux", "user")] == [4, 2, 3]

    rec = stage.meta()["stages"]["item_llm"]
    assert rec["config"] == mp.stage_config("item_llm", CLAUDE) and list(rec["config"]) == list(mp.CLAUDE_LLM_CONFIG_KEYS)
    assert rec["env"]["anthropic"] == anthropic.__version__ and "openai" not in rec["env"]
    assert rec["env"]["server"]["api"] == "claude" and rec["stats"]["prompt_tokens"]["max"] == 50
    lines = stage.jsonl("llm/item_llm_log.jsonl")
    assert all(line["finish_reason"] == "end_turn" and line["temperature"] is None for line in lines)
    assert "주의" not in (stage.out / "profile.log").read_text(encoding="utf-8")   # no review_spans warning


def test_rerun_skips_and_access_keys_do_not_matter(stage, capsys, monkeypatch):
    assert stage.cli("all") == 0
    sent = len(stage.api.requests)
    monkeypatch.setenv("OTHER_KEY", "another-key")
    stage.set_config(concurrency=2, transient_retries=1, api_key_env="OTHER_KEY", workspace_env="OTHER_WS")
    capsys.readouterr()
    assert stage.cli("all") == 0
    assert capsys.readouterr().out.count("이미 완료되어 건너뜁니다") == 6 and len(stage.api.requests) == sent


@pytest.mark.parametrize("key, value", [("model", "claude-sonnet-5-5"), ("effort", "medium"), ("max_tokens", 512)])
def test_a_finished_stage_made_with_other_model_settings_stops(stage, capsys, key, value):
    assert stage.cli("item_raw") == 0 and stage.cli() == 0
    stage.set_config(**{key: value})
    capsys.readouterr()
    assert stage.cli() == 3
    assert f"설정 {key}" in capsys.readouterr().out


def test_failures_leave_the_stage_incomplete_and_a_rerun_retries_them(stage, capsys):
    stage.set_config(concurrency=1, transient_retries=0, content_retries=0)
    assert stage.cli("item_raw") == 0
    stage.api = FakeClaude(messages=[status(529), reply(), reply(stop="max_tokens"), reply()])
    assert stage.cli() == 4
    out = capsys.readouterr().out
    assert "transient_failed 1" in out and "content_failed 1" in out
    stage.api = FakeClaude()
    assert stage.cli() == 0 and len(stage.api.bodies()) == 2


def test_refused_reviews_are_dropped_in_the_item_and_user_stages(stage, capsys):
    """Every request that still carries reviews is refused: items and users with reviews succeed without them,
    and the log lines, the stats and profile.log say so. Aux raw profiles have no reviews."""
    def answer(body):
        content = body["messages"][0]["content"]
        refused = mp.REVIEW_HEAD in content or mp.USER_COMMENTS in content
        return reply(stop="refusal" if refused else "end_turn")(body)
    stage.api = FakeClaude(**{"/v1/messages": answer})
    assert stage.cli("all") == 0

    stages = stage.meta()["stages"]
    for kind, n in (("item", 4), ("aux", 2), ("user", 3)):
        raw = stage.jsonl(f"raw/{kind}_raw_profiles.jsonl")
        with_reviews = {row[f"{kind}_idx"] for row in raw if row.get("review_spans")}
        lines = stage.jsonl(f"llm/{kind}_llm_log.jsonl")
        assert len(lines) == n and stages[f"{kind}_llm"]["stats"]["reviews_dropped"] == len(with_reviews)
        assert {line[f"{kind}_idx"] for line in lines if line["reviews_dropped"]} == with_reviews
        assert all(line["attempt"] == (4 if line["reviews_dropped"] else 1) for line in lines)
    assert "리뷰를 뺀 것 3" in (stage.out / "profile.log").read_text(encoding="utf-8")   # the three users


def test_missing_key_is_a_config_error(stage, capsys, monkeypatch):
    monkeypatch.delenv("ANTHROPIC_API_KEY")
    assert stage.cli("all") == 2
    assert "ANTHROPIC_API_KEY에 Claude API 키가 없습니다" in capsys.readouterr().out and not stage.out.exists()


def test_refused_key_stops_with_exit_5(stage, capsys):
    assert stage.cli("item_raw") == 0
    stage.api = FakeClaude(**{"/v1/models/claude-haiku-5-5": status(401)})
    assert stage.cli() == 5
    assert "서버 오류" in capsys.readouterr().out and stage.api.bodies() == []

"""LLM 서버와 클라이언트, 토큰 세기, 리뷰 줄이기 (설계서 6장) (make_profiles.py를 나눈 것, 10-4 D)."""

import os

from profiles.raw import REVIEW_HEAD, USER_COMMENTS
from profiles.settings import Settings

# ---------------------------------------------------------------- LLM server: client, token count, pre-check

# The LLM stages talk to llama.cpp's llama-server: chat through its OpenAI-compatible API (/v1), token
# counting through its own endpoints beside /v1. One openai client does both. openai is imported inside
# the functions so that the raw-profile stages keep running on the standard library alone.

SERVER_TIMEOUT = 600.0   # seconds per request to the server


class TransientError(Exception):
    """Connection error, timeout or 5xx: worth retrying (design 6.5 ②)."""


class ServerError(Exception):
    """The server refused the request or answered in an unexpected shape: retrying will not help, so the
    stage stops (wrong server, base_url, API key or context length)."""


def server_root(base_url: str) -> str:
    """llama-server's own endpoints (/apply-template, /tokenize) sit beside /v1, not under it."""
    url = base_url.rstrip("/")
    return url[:-3] if url.endswith("/v1") else url


def read_api_key(settings: Settings) -> str:
    """Design 6.6: the key comes only from the environment. A local server accepts any value."""
    return os.environ.get(settings.api_key_env) or "no-key"


def make_client(settings: Settings, http_client=None):
    """One client per run. The SDK's own retries are off; design 6.5 retries are done by hand."""
    if settings.claude:
        return make_claude_client(settings, http_client)
    import openai
    return openai.AsyncOpenAI(api_key=read_api_key(settings), base_url=settings.base_url, max_retries=0,
                              timeout=SERVER_TIMEOUT, http_client=http_client)


def make_claude_client(settings: Settings, http_client=None):
    """Design 6.7. The key and the workspace ID come only from the environment. A workspace ID, when set, is
    sent as the anthropic-workspace-id header, which a key not tied to one workspace needs."""
    import anthropic
    workspace = os.environ.get(settings.workspace_env)
    headers = {"anthropic-workspace-id": workspace} if workspace else None
    return anthropic.AsyncAnthropic(api_key=os.environ.get(settings.api_key_env), max_retries=0,
                                    timeout=SERVER_TIMEOUT, default_headers=headers, http_client=http_client)


def llm_package(settings: Settings) -> str:
    return "anthropic" if settings.claude else "openai"


def require_llm_package(settings: Settings):
    """The LLM stages need the backend's client package; the Claude API also its key in the environment
    (design 6.6, 6.7). Raises ValueError."""
    name = llm_package(settings)
    try:
        __import__(name)
    except ImportError:
        raise ValueError(f"LLM 단계에는 {name} 패키지가 필요합니다: pip install -r requirements.txt") from None
    if settings.claude and not os.environ.get(settings.api_key_env):
        raise ValueError(f"환경변수 {settings.api_key_env}에 Claude API 키가 없습니다 (README 「Claude API」)")


def llm_package_version(settings: Settings) -> dict:
    """{package: version} of the backend's client, for meta.json."""
    name = llm_package(settings)
    return {name: __import__(name).__version__}


async def guarded(request, what: str):
    """Await one server request and sort its errors into TransientError / ServerError."""
    import openai
    try:
        return await request
    except openai.APIConnectionError as e:   # refused, reset, timeout (APITimeoutError is a subclass)
        raise TransientError(f"{what}: {type(e).__name__}: {e}") from None
    except openai.APIStatusError as e:
        if e.status_code >= 500:
            raise TransientError(f"{what}: HTTP {e.status_code}") from None
        raise ServerError(f"{what}: HTTP {e.status_code} {e.message} "
                          f"(llama.cpp 서버인지, base_url·API 키·문맥 길이 설정을 확인하세요)") from None


async def guarded_claude(request, what: str):
    """guarded for the Claude API (design 6.7): connection errors, timeouts, 429 (rate limit) and 5xx
    (529 overloaded included) are transient; any other refusal stops the stage."""
    import anthropic
    try:
        return await request
    except anthropic.APIConnectionError as e:   # APITimeoutError is a subclass
        raise TransientError(f"{what}: {type(e).__name__}: {e}") from None
    except anthropic.APIStatusError as e:
        if e.status_code == 429 or e.status_code >= 500:
            raise TransientError(f"{what}: HTTP {e.status_code}") from None
        raise ServerError(f"{what}: HTTP {e.status_code} {e.message} "
                          f"(API 키, 워크스페이스, 모델 이름을 확인하세요)") from None


def chat_messages(prompt: str, raw_profile: str) -> list:
    """Design 6.2: the kind's prompt as the system message, the raw profile as the user message."""
    return [{"role": "system", "content": prompt}, {"role": "user", "content": raw_profile}]


def template_kwargs(settings: Settings) -> dict:
    """chat_template_kwargs for llama-server. The token count and the chat request must use the same
    ones, or the counted prompt is not the prompt that is sent."""
    return {"enable_thinking": settings.enable_thinking}


def answer_field(answer, key: str, typ, what: str):
    value = answer.get(key) if isinstance(answer, dict) else None
    if not isinstance(value, typ):
        raise ServerError(f"{what} 응답에 {key}가 없습니다: {str(answer)[:200]}")
    return value


async def count_prompt_tokens(client, settings: Settings, messages: list) -> int:
    """Design 6.4 rule 1: input tokens as the server will see them, chat template included. The server
    renders its own template (/apply-template) and tokenizes the result (/tokenize, with the special
    tokens the chat endpoint adds), so no local tokenizer is needed."""
    root = server_root(settings.base_url)
    body = {"messages": messages, "chat_template_kwargs": template_kwargs(settings)}
    rendered = await guarded(client.post(f"{root}/apply-template", cast_to=object, body=body), "/apply-template")
    prompt = answer_field(rendered, "prompt", str, "/apply-template")
    body = {"content": prompt, "add_special": True, "parse_special": True}
    tokenized = await guarded(client.post(f"{root}/tokenize", cast_to=object, body=body), "/tokenize")
    return len(answer_field(tokenized, "tokens", list, "/tokenize"))


def too_long(prompt_tokens: int, settings: Settings) -> bool:
    """Design 6.4 rule 1: input + max_tokens must fit in the context. An input that does not fit is not
    sent as it is: its reviews are trimmed (rule 3, trim_reviews) or it fails as too_long."""
    return prompt_tokens + settings.max_tokens > settings.context_length


TRIM_MARK = "..."   # ends a cut review (design 6.4 rule 3)
TRIM_ROUNDS = 5     # recounts after cutting; the joined text tokenizes a little differently from its parts


async def tokenize(client, settings: Settings, text: str) -> list:
    """Token ids of a piece of text on the server (no special tokens added)."""
    body = {"content": text, "add_special": False, "parse_special": True}
    answer = await guarded(client.post(f"{server_root(settings.base_url)}/tokenize", cast_to=object, body=body),
                           "/tokenize")
    return answer_field(answer, "tokens", list, "/tokenize")


async def detokenize(client, settings: Settings, tokens: list) -> str:
    """The text of token ids. A character split at the end comes back as U+FFFD and is dropped."""
    if not tokens:
        return ""
    answer = await guarded(client.post(f"{server_root(settings.base_url)}/detokenize", cast_to=object,
                                       body={"tokens": tokens}), "/detokenize")
    return answer_field(answer, "content", str, "/detokenize").rstrip("�")


def cut_size(lengths: list, room: int):
    """Design 6.4 rule 3: the largest c with sum(min(length, c)) <= room, or None when even c = 0 does not fit."""
    if room < 0:
        return None
    low, high = 0, max(lengths)
    while low < high:
        mid = (low + high + 1) // 2
        if sum(min(n, mid) for n in lengths) <= room:
            low = mid
        else:
            high = mid - 1
    return low


def replace_spans(text: str, spans: list, replacements: list) -> str:
    """text with each [start, end) span (in order, not overlapping) replaced."""
    out, pos = [], 0
    for (start, end), new in zip(spans, replacements):
        out += [text[pos:start], new]
        pos = end
    return "".join(out + [text[pos:]])


async def trim_reviews(client, settings: Settings, prompt: str, raw_profile: str, spans: list, prompt_tokens: int):
    """Design 6.4 rule 3: keep every review, but cut the reviews longer than a token cap c to their first c
    tokens and end them with "...". c is the largest cap with sum(min(review tokens, c)) within the room
    left for reviews. Token counts and cuts come from the server's tokenizer, so the result is always the
    same. The cut profile is counted again, and the room shrunk while it still does not fit.
    Returns (cut raw profile, its prompt tokens), or None when the profile does not fit even with c = 0."""
    limit = settings.context_length - settings.max_tokens
    reviews = [raw_profile[start:end] for start, end in spans]
    ids = [await tokenize(client, settings, review) for review in reviews]
    lengths = [len(x) for x in ids]
    room = sum(lengths) - (prompt_tokens - limit)
    for _ in range(TRIM_ROUNDS):
        c = cut_size(lengths, room)
        if c is None:
            return None
        cut = [await detokenize(client, settings, x[:c]) + TRIM_MARK if len(x) > c else review
               for x, review in zip(ids, reviews)]
        text = replace_spans(raw_profile, spans, cut)
        n = await count_prompt_tokens(client, settings, chat_messages(prompt, text))
        if n <= limit:
            return text, n
        room -= n - limit
    return None


REVIEW_HEADS = (" " + REVIEW_HEAD, REVIEW_HEAD, USER_COMMENTS)   # what append_reviews follows, longest first


def drop_reviews(text: str, spans: list) -> str:
    """Design 6.7: the raw profile without its reviews, sent once more when Claude refused it. Each run of
    reviews written by append_reviews (`'<r1>', '<r2>'`) goes together with the head before it: an item's
    " Some users say: " or a user line's " User comments ". The rest reads as if the entity had no reviews."""
    cuts = []
    for start, end in spans:
        start, end = start - 1, end + 1                       # with the quotes
        if cuts and text[cuts[-1][1]:start] == ", ":
            cuts[-1][1] = end                                 # the next review of the same run
            continue
        head = next((h for h in REVIEW_HEADS if text[:start].endswith(h)), None)
        if head is None:
            raise ValueError("review_spans가 원시 프로필의 리뷰 위치와 맞지 않습니다: "
                             f"{text[max(start - 30, 0):start + 1]!r}")
        cuts.append([start - len(head), end])
    return replace_spans(text, cuts, [""] * len(cuts))

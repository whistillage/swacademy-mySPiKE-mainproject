"""LLM 한 개체의 프로필 만들기 (설계서 6.2~6.7) (make_profiles.py를 나눈 것, 10-4 D)."""

import asyncio
import re
from dataclasses import asdict, dataclass

from profiles.llm_server import (
    ServerError,
    TransientError,
    chat_messages,
    count_prompt_tokens,
    drop_reviews,
    guarded,
    guarded_claude,
    template_kwargs,
    too_long,
    trim_reviews,
)
from profiles.settings import Settings

# ---------------------------------------------------------------- LLM: one entity (design 6.3, 6.5)

THINK_BLOCK = re.compile(r"<think>.*?</think>", re.S)
BACKOFF_CAP = 60.0   # seconds; transient retries wait 1, 2, 4, ... seconds, at most this


class TokenMismatch(ServerError):
    """Design 6.4 rule 2: the server counted other prompt tokens than the pre-check, so its settings
    (chat template, context) are not what the pre-check assumed. The whole stage stops."""


def clean_answer(text) -> str:
    """Design 6.3: drop <think>...</think> blocks and outer whitespace. Nothing else is touched."""
    return THINK_BLOCK.sub("", text or "").strip()


@dataclass(frozen=True)
class Outcome:
    """One entity's result. The stage writes it as one log line (design 8.4)."""
    status: str                 # ok / content_failed / transient_failed / too_long
    attempt: int                # content attempts sent (1 = the first); 0 when nothing was sent
    temperature: float | None   # of the last attempt
    top_p: float | None         # of the last attempt
    seed: int | None            # of the last attempt: seed + attempt - 1, so retries do not repeat themselves
    finish_reason: str | None
    prompt_tokens: int | None   # pre-check count; equals the server's count for every answer received
    completion_tokens: int | None
    transient_retries: int      # retries after connection errors / timeouts / 5xx, over the whole entity
    trimmed: bool               # reviews were cut to fit the context (design 6.4 rule 3)
    reviews_dropped: bool       # the last attempt went without reviews, after Claude refused (design 6.7)
    text: str | None            # the cleaned answer (also kept for content failures, to see what went wrong)
    error: str | None

    def as_dict(self) -> dict:
        return asdict(self)


async def generate(client, settings: Settings, prompt: str, raw_profile: str, review_spans=None,
                   sleep=asyncio.sleep) -> Outcome:
    """Design 6.3-6.5 for one entity: pre-check, request, post-check, retries.

    - too long (6.4 rule 1): reviews trimmed to fit (rule 3, needs review_spans); if that cannot make it
      fit, not sent, status too_long
    - connection error / timeout / 5xx (6.5 ②): up to transient_retries retries with growing waits, then
      transient_failed; a rerun picks the entity up again
    - empty answer or finish_reason other than "stop" (6.5 ③): up to content_retries more attempts at
      retry_temperature and retry_top_p, then content_failed
    - prompt token mismatch (6.4 rule 2) or a refused request: TokenMismatch / ServerError, the stage stops

    A Claude API config goes to generate_claude (design 6.7).
    """
    if settings.claude:
        return await generate_claude(client, settings, prompt, raw_profile, review_spans, sleep)
    messages = chat_messages(prompt, raw_profile)
    retries = 0

    async def with_retries(make_request):
        nonlocal retries
        for n in range(settings.transient_retries + 1):
            try:
                return await make_request()
            except TransientError:
                if n == settings.transient_retries:
                    raise
                retries += 1
                await sleep(min(2.0 ** n, BACKOFF_CAP))

    def outcome(status, **fields) -> Outcome:
        empty = dict(attempt=0, temperature=None, top_p=None, seed=None, finish_reason=None, prompt_tokens=None,
                     completion_tokens=None, trimmed=False, reviews_dropped=False, text=None, error=None)
        return Outcome(status=status, transient_retries=retries, **{**empty, **fields})

    trimmed = False
    try:
        tokens = await with_retries(lambda: count_prompt_tokens(client, settings, messages))
        if too_long(tokens, settings):
            cut = None
            if review_spans:
                cut = await with_retries(lambda: trim_reviews(client, settings, prompt, raw_profile, review_spans,
                                                              tokens))
            if cut is None:
                why = "리뷰를 줄여도 들어가지 않음" if review_spans else "줄일 리뷰 없음"
                return outcome("too_long", prompt_tokens=tokens, error=f"입력 {tokens} + max_tokens "
                               f"{settings.max_tokens} > context_length {settings.context_length}, {why}")
            messages, tokens, trimmed = chat_messages(prompt, cut[0]), cut[1], True
    except TransientError as e:
        return outcome("transient_failed", error=str(e))

    for attempt in range(1, settings.content_retries + 2):
        if attempt == 1:
            temperature, top_p = settings.temperature, settings.top_p
        else:
            temperature, top_p = settings.retry_temperature, settings.retry_top_p
        seed = settings.seed + attempt - 1
        sent = dict(attempt=attempt, temperature=temperature, top_p=top_p, seed=seed, prompt_tokens=tokens,
                    trimmed=trimmed)
        try:
            response = await with_retries(lambda: guarded(client.chat.completions.create(
                model=settings.model, messages=messages, temperature=temperature, top_p=top_p,
                max_tokens=settings.max_tokens, seed=seed,
                extra_body={"chat_template_kwargs": template_kwargs(settings)}), "/v1/chat/completions"))
        except TransientError as e:
            return outcome("transient_failed", error=str(e), **sent)

        if not response.choices or response.choices[0].message is None or response.usage is None:
            raise ServerError(f"/v1/chat/completions 응답에 choices 또는 usage가 없습니다: {str(response)[:200]}")
        choice, usage = response.choices[0], response.usage
        if usage.prompt_tokens != tokens:
            raise TokenMismatch(f"서버가 센 입력 토큰 {usage.prompt_tokens}개가 사전 검사의 {tokens}개와 다릅니다. "
                                f"서버의 대화 형식(--jinja, chat_template_kwargs)과 문맥 길이 설정을 확인하세요")
        text = clean_answer(choice.message.content)
        answer = dict(finish_reason=choice.finish_reason, completion_tokens=usage.completion_tokens, text=text, **sent)
        if choice.finish_reason == "stop" and text:
            return outcome("ok", **answer)
    reason = "빈 응답" if not text else f"finish_reason={choice.finish_reason}"
    return outcome("content_failed", error=f"재시도 {settings.content_retries}번 후에도 내용 실패: {reason}", **answer)


def claude_request(settings: Settings, prompt: str, raw_profile: str) -> dict:
    """Design 6.7: as 6.2, the kind's prompt as the system prompt and the raw profile as the user message.
    No temperature, top_p or seed: current Claude models take none."""
    return dict(model=settings.model, max_tokens=settings.max_tokens, system=prompt,
                messages=[{"role": "user", "content": raw_profile}],
                thinking={"type": settings.thinking}, output_config={"effort": settings.effort})


async def generate_claude(client, settings: Settings, prompt: str, raw_profile: str, review_spans=None,
                          sleep=asyncio.sleep) -> Outcome:
    """Design 6.7 for one entity, as generate but without the token pre-check (a Claude context holds any raw
    profile many times over, so nothing is trimmed) and without sampling settings (a content retry sends the
    same request again). stop_reason end_turn with text is a success; max_tokens, refusal or an empty answer
    is a content failure. prompt_tokens and completion_tokens are the API's usage counts.
    When the last of those attempts is a refusal and the raw profile has reviews (review_spans), one more
    attempt goes without the reviews (drop_reviews), and the outcome says reviews_dropped."""
    retries = 0

    async def with_retries(make_request):
        nonlocal retries
        for n in range(settings.transient_retries + 1):
            try:
                return await make_request()
            except TransientError:
                if n == settings.transient_retries:
                    raise
                retries += 1
                await sleep(min(2.0 ** n, BACKOFF_CAP))

    def outcome(status, **fields) -> Outcome:
        empty = dict(attempt=0, temperature=None, top_p=None, seed=None, finish_reason=None, prompt_tokens=None,
                     completion_tokens=None, trimmed=False, reviews_dropped=False, text=None, error=None)
        return Outcome(status=status, transient_retries=retries, **{**empty, **fields})

    request, dropped = claude_request(settings, prompt, raw_profile), False
    for attempt in range(1, settings.content_retries + 3):
        if attempt == settings.content_retries + 2:   # one more without the reviews, only after a refusal
            refused = answer["finish_reason"] == "refusal" and review_spans
            rest = drop_reviews(raw_profile, review_spans) if refused else ""
            if not rest:
                break
            request, dropped = claude_request(settings, prompt, rest), True
        try:
            response = await with_retries(lambda: guarded_claude(client.messages.create(**request), "/v1/messages"))
        except TransientError as e:
            return outcome("transient_failed", attempt=attempt, reviews_dropped=dropped, error=str(e))
        text = "".join(block.text for block in response.content if block.type == "text").strip()
        answer = dict(attempt=attempt, finish_reason=response.stop_reason, prompt_tokens=response.usage.input_tokens,
                      completion_tokens=response.usage.output_tokens, reviews_dropped=dropped, text=text)
        if response.stop_reason == "end_turn" and text:
            return outcome("ok", **answer)
    reason = "빈 응답" if not answer["text"] else f"stop_reason={answer['finish_reason']}"
    after = f"재시도 {settings.content_retries}번" + (", 리뷰를 뺀 시도" if dropped else "")
    return outcome("content_failed", error=f"{after} 후에도 내용 실패: {reason}", **answer)

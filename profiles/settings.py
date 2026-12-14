"""스테이지 목록, 설정 파일 (LLM 프로필 설계서 9장) (make_profiles.py를 나눈 것, 10-4 D)."""

import json
import re
from dataclasses import dataclass
from pathlib import Path

# ---------------------------------------------------------------- stages

# Generalization design 4.2: --stage all runs the six stages in this order (aux and user both need item_llm)
ALL_STAGES = ("item_raw", "item_llm", "aux_raw", "aux_llm", "user_raw", "user_llm")
STAGES = (*ALL_STAGES, "all")

# stage -> function(run). Filled in as stages are implemented.
STAGE_RUNNERS = {}


# ---------------------------------------------------------------- config file

# Design chapter 9. Every key is required; unknown keys are an error (a typo must not fall back
# silently to some default). Keys are added here as the stages that use them are implemented.
CONFIG_KEYS = {
    "seed": int,                 # random selection seed (design 4.3), also the LLM seed (6.3)
    "item_review_cap": int,      # max reviews in an item raw profile (design 5.1)
    "aux_item_cap": int,         # max linked items in an aux raw profile (design 5.2)
    "user_item_cap": int,        # max train items in a user raw profile (design 5.4)
    "user_review_mode": str,     # which own reviews of a pair a user raw profile takes (design 5.4)
    # vehicle_market rolling design 4.1, 4.2, 3.5. Each has a value that keeps the profiles as they were
    # (OPTION_DEFAULTS); a stage records them only when they differ from it, so older records stay valid
    "selection": str,            # random (design 4.3) or recent: newest reviews / items first
    "user_window_days": int,     # a user's items and reviews within this many days of the user's own last review; 0 all
    "item_kg_sentences": bool,   # false: item raw profiles without the knowledge-graph sentences (ablation)
    "user_context": bool,        # true: <domain>/user_context.csv's text in front of each user raw profile
    # LLM stages (design chapter 6), served by llama.cpp's llama-server (OpenAI-compatible API)
    "model": str,                # model name in requests and meta.json
    "base_url": str,             # e.g. http://localhost:8080/v1
    "api_key_env": str,          # name of the environment variable holding the API key, never the key
    "context_length": int,       # tokens per request, input + output; the server's context per slot
    "enable_thinking": bool,     # Qwen3 thinking mode; off (design 6.3)
    "temperature": float,        # design 6.3
    "top_p": float,
    "max_tokens": int,           # output cap; an answer that hits it is a failure (design 6.5)
    "concurrency": int,          # requests in flight; the server's parallel slots (design 6.6)
    "transient_retries": int,    # connection errors, timeouts, 5xx (design 6.5 ②)
    "content_retries": int,      # empty or cut-off answers (design 6.5 ③)
    "retry_temperature": float,  # temperature of content retries
    "retry_top_p": float,        # top_p of content retries. Must leave room to sample: with top_p 0.001 only the
                                 # likeliest token is kept, and the retry repeats the first answer (design 6.5 ③)
}
AT_LEAST_0 = ("item_review_cap", "user_window_days", "temperature", "transient_retries", "content_retries",
              "retry_temperature")
AT_LEAST_1 = ("aux_item_cap", "user_item_cap",          # an aux / user profile needs an item
              "context_length", "max_tokens", "concurrency")
# all: every own review of the pair, in list order. none: no own reviews (vehicle_market rolling design 3.5,
# the ablation without reviews). Other modes such as the latest review would be added here, so the key itself
# never has to be added later (improvements 4.11).
USER_REVIEW_MODES = ("all", "none")
SELECTIONS = ("random", "recent")
OPTION_DEFAULTS = {"selection": "random", "user_window_days": 0, "item_kg_sentences": True, "user_context": False}

METHOD_NAME = re.compile(r"[a-z0-9-]+")   # design 8.1: '_' separates prep version and method
# vehicle_market rolling design 3.4: --domain-file <name> reads prompts/<name>.json instead of the folder's own
# name (many derived folders share one file). The folder name rule; a leading '_' would pick _sample.json.
DOMAIN_FILE_NAME = re.compile(r"[a-z0-9][a-z0-9_]*")
ENV_NAME = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")

# Design 6.7: a config with "backend": "claude" asks the Claude API instead of llama-server. It has its own
# keys: no server address, context or sampling (current Claude models take no temperature, top_p or seed),
# but the workspace and the thinking settings. The raw-profile keys are the same.
CLAUDE = "claude"
CLAUDE_CONFIG_KEYS = {
    "backend": str,              # "claude"
    "seed": int,                 # random selection seed of the raw profiles (design 4.3); not sent to Claude
    "item_review_cap": int,
    "aux_item_cap": int,
    "user_item_cap": int,
    "user_review_mode": str,
    "selection": str,
    "user_window_days": int,
    "item_kg_sentences": bool,
    "user_context": bool,
    "model": str,                # Claude model ID, e.g. claude-haiku-5-5
    "api_key_env": str,          # name of the environment variable holding the API key, never the key
    "workspace_env": str,        # name of the environment variable holding the workspace ID; its value may be
                                 # empty for a key that belongs to one workspace (sent as anthropic-workspace-id)
    "thinking": str,             # "disabled" or "adaptive"
    "effort": str,               # output_config.effort
    "max_tokens": int,           # output cap; an answer that hits it is a failure (design 6.5)
    "concurrency": int,          # requests in flight (design 6.6)
    "transient_retries": int,    # connection errors, timeouts, 429, 5xx (design 6.5 ②)
    "content_retries": int,      # empty, cut-off or refused answers, sent again as they were (design 6.5 ③)
}
CLAUDE_THINKING = ("disabled", "adaptive")
CLAUDE_EFFORTS = ("low", "medium", "high", "xhigh", "max")
CLAUDE_AT_LEAST_0 = ("item_review_cap", "user_window_days", "transient_retries", "content_retries")
CLAUDE_AT_LEAST_1 = ("aux_item_cap", "user_item_cap", "max_tokens", "concurrency")


@dataclass(frozen=True)
class Settings:
    """Contents of configs/profile/<method>.json. The fields of the other backend stay None."""
    seed: int
    item_review_cap: int
    aux_item_cap: int
    user_item_cap: int
    user_review_mode: str
    selection: str
    user_window_days: int
    item_kg_sentences: bool
    user_context: bool
    model: str
    api_key_env: str
    max_tokens: int
    concurrency: int
    transient_retries: int
    content_retries: int
    # llama-server
    base_url: str | None = None
    context_length: int | None = None
    enable_thinking: bool | None = None
    temperature: float | None = None
    top_p: float | None = None
    retry_temperature: float | None = None
    retry_top_p: float | None = None
    # Claude API (design 6.7)
    backend: str | None = None
    workspace_env: str | None = None
    thinking: str | None = None
    effort: str | None = None

    @property
    def claude(self) -> bool:
        return self.backend == CLAUDE

    def as_dict(self) -> dict:
        return {k: getattr(self, k) for k in (CLAUDE_CONFIG_KEYS if self.claude else CONFIG_KEYS)}


def type_ok(value, typ) -> bool:
    """JSON value types. true / false is not a number (bool is an int subclass in Python), and a float
    key also takes an integer such as 0."""
    if typ is bool:
        return isinstance(value, bool)
    if isinstance(value, bool):
        return False
    if typ is float:
        return isinstance(value, (int, float))
    return isinstance(value, typ)


def load_settings(path: Path) -> Settings:
    """Read and check a config file. Raises ValueError with a message for the user."""
    try:
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
    except FileNotFoundError:
        raise ValueError(f"설정 파일이 없습니다: {path}") from None
    except json.JSONDecodeError as e:
        raise ValueError(f"설정 파일이 올바른 JSON이 아닙니다: {path} ({e})") from None
    if not isinstance(data, dict):
        raise ValueError(f"설정 파일은 JSON 객체여야 합니다: {path}")
    if "backend" in data:
        if data["backend"] != CLAUDE:
            raise ValueError(f"설정 키 backend의 값은 {CLAUDE!r}여야 합니다 "
                             f"(llama-server 설정에는 backend를 쓰지 않습니다): {data['backend']!r}")
        return claude_settings(data)

    data = checked_keys(data, CONFIG_KEYS)
    checked_ranges(data, AT_LEAST_0, AT_LEAST_1)
    for key in ("top_p", "retry_top_p"):
        if not 0 < data[key] <= 1:
            raise ValueError(f"설정 키 {key}의 값은 0보다 크고 1 이하여야 합니다: {data[key]}")
    if data["max_tokens"] >= data["context_length"]:
        raise ValueError(f"max_tokens({data['max_tokens']})는 context_length({data['context_length']})보다 "
                         f"작아야 합니다")
    for key in ("model", "base_url", "api_key_env"):
        if not data[key].strip():
            raise ValueError(f"설정 키 {key}의 값이 비어 있습니다")
    if not data["base_url"].startswith(("http://", "https://")):
        raise ValueError(f"base_url은 http:// 또는 https://로 시작해야 합니다: {data['base_url']}")
    if not ENV_NAME.fullmatch(data["api_key_env"]):
        raise ValueError(f"api_key_env는 환경변수 이름이어야 합니다 (영문, 숫자, '_'): {data['api_key_env']}")
    return Settings(**data)


def checked_keys(data: dict, keys: dict) -> dict:
    """Every key present, no unknown key, each value of its type. Returns data with float keys as floats."""
    unknown = sorted(set(data) - set(keys))
    missing = [k for k in keys if k not in data]
    if unknown:
        raise ValueError(f"설정 파일에 알 수 없는 키가 있습니다: {', '.join(unknown)}")
    if missing:
        raise ValueError(f"설정 파일에 빠진 키가 있습니다: {', '.join(missing)}")
    for key, typ in keys.items():
        if not type_ok(data[key], typ):
            raise ValueError(f"설정 키 {key}의 값은 {typ.__name__}이어야 합니다: {data[key]!r}")
    return {k: float(v) if keys[k] is float else v for k, v in data.items()}


def checked_ranges(data: dict, at_least_0, at_least_1):
    for low, keys in ((0, at_least_0), (1, at_least_1)):
        for key in keys:
            if data[key] < low:
                raise ValueError(f"설정 키 {key}의 값은 {low} 이상이어야 합니다: {data[key]}")
    if data["user_review_mode"] not in USER_REVIEW_MODES:
        raise ValueError(f"설정 키 user_review_mode의 값은 {', '.join(USER_REVIEW_MODES)} 중 하나여야 합니다: "
                         f"{data['user_review_mode']!r}")
    if data["selection"] not in SELECTIONS:
        raise ValueError(f"설정 키 selection의 값은 {', '.join(SELECTIONS)} 중 하나여야 합니다: {data['selection']!r}")
    if not data["item_kg_sentences"] and data["item_review_cap"] == 0:
        raise ValueError("item_kg_sentences가 false이고 item_review_cap이 0이면 아이템 원시 프로필이 비습니다")


def claude_settings(data: dict) -> Settings:
    """Design 6.7: a Claude API config. Raises ValueError with a message for the user."""
    data = checked_keys(data, CLAUDE_CONFIG_KEYS)
    checked_ranges(data, CLAUDE_AT_LEAST_0, CLAUDE_AT_LEAST_1)
    if not data["model"].strip():
        raise ValueError("설정 키 model의 값이 비어 있습니다")
    for key in ("api_key_env", "workspace_env"):
        if not ENV_NAME.fullmatch(data[key]):
            raise ValueError(f"{key}는 환경변수 이름이어야 합니다 (영문, 숫자, '_'): {data[key]}")
    if data["thinking"] not in CLAUDE_THINKING:
        raise ValueError(f"설정 키 thinking의 값은 {', '.join(CLAUDE_THINKING)} 중 하나여야 합니다: {data['thinking']!r}")
    if data["effort"] not in CLAUDE_EFFORTS:
        raise ValueError(f"설정 키 effort의 값은 {', '.join(CLAUDE_EFFORTS)} 중 하나여야 합니다: {data['effort']!r}")
    return Settings(**data)


LLM_STAGES = {"item_llm": "item", "aux_llm": "aux", "user_llm": "user"}   # stage -> entity kind

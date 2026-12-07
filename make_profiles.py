"""Build profiles from a prep version: prep/<version>/ -> profile/<version>_<method>/ (LLM profile design v1.3).

    python make_profiles.py data/<domain> --prep v1 --config configs/profile/<method>.json --stage <stage>

    <stage> = item_raw | item_llm | aux_raw | aux_llm | user_raw | user_llm | all

The command line takes only paths and the stage; every other setting lives in the config file
(design chapter 9). The output folder name is <prep version>_<config file name> (design 8.1).

all runs the six stages in the order above and stops at the first one that does not succeed
(generalization design 4.2). The text embeddings are a separate step, make_embeddings.py (embedding design).

Output (design chapter 8), <kind> = item | aux | user:
    profile/<version>_<method>/raw/item_raw_profiles.jsonl   {"item_idx", "item_id", "text", "review_spans"} per line
    profile/<version>_<method>/raw/aux_raw_profiles.jsonl    {"aux_idx", "aux_id", "text"} per line
    profile/<version>_<method>/raw/user_raw_profiles.jsonl   {"user_idx", "user_id", "text", "review_spans"} per line
    profile/<version>_<method>/llm/<kind>_llm_log.jsonl      one line per LLM answer or failure, appended
    profile/<version>_<method>/llm/<kind>_llm_profiles.jsonl {"<kind>_idx", "<kind>_id", "text"}, when all succeeded
    profile/<version>_<method>/meta.json                     prep hash, per-stage config / inputs / stats
    profile/<version>_<method>/profile.log                   progress lines

A finished stage (its output file exists) is skipped after checking it still matches the prep,
the config keys it used, its input files (and its prompt, or aux_raw's aux_items_word); the code never
deletes anything (design chapter 10). An unfinished LLM stage resumes from its log.

Standard library only (Python 3.10+) for the raw-profile stages. The LLM stages need openai and a
llama.cpp llama-server (OpenAI-compatible API), or, with a config of "backend": "claude", the anthropic
package and the Claude API (design 6.7).
"""

import argparse
import asyncio
import csv
import hashlib
import json
import math
import os
import random
import re
import subprocess
import sys
import time
from dataclasses import asdict, dataclass, field, replace
from datetime import datetime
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


# ---------------------------------------------------------------- prompts

PROMPTS_DIR = Path(__file__).resolve().parent / "prompts"
PROMPT_KINDS = ("item", "aux", "user")   # design 7.1: {"item": ..., "aux": ..., "user": ...}
AUX_ITEMS_WORD = "aux_items_word"        # generalization design 4.1: optional, the word for items in the aux head
DEFAULT_AUX_ITEMS_WORD = "works"         # the authors' word, used when the domain file has none
INPUT_LANGUAGE = "input_language"        # generalization design 7.2: optional, the language of the data
INPUT_LANGUAGES = ("en", "ko")           # "ko": Korean reviews / names are allowed (Claude profile configs only)
DEFAULT_INPUT_LANGUAGE = "en"


def load_prompts(domain: str, prompts_dir: Path | None = None) -> dict:
    """Design 7.1: prompts/<domain>.json, picked by the domain folder name. There is no default prompt,
    so a missing file is a config error. Texts are used exactly as written (nothing is stripped).
    Generalization design 4.1: the file may also hold aux_items_word, one line without outer spaces.
    Generalization design 7.2: and input_language, one of INPUT_LANGUAGES.
    Returns the three prompts, plus aux_items_word and input_language when the file has them.
    Raises ValueError with a message for the user."""
    path = (prompts_dir or PROMPTS_DIR) / f"{domain}.json"
    try:
        with open(path, encoding="utf-8-sig") as f:   # tolerate a BOM from Windows editors
            data = json.load(f)
    except FileNotFoundError:
        raise ValueError(f"프롬프트 파일이 없습니다: {path} (prompts/_sample.json을 보고 작성하세요)") from None
    except json.JSONDecodeError as e:
        raise ValueError(f"프롬프트 파일이 올바른 JSON이 아닙니다: {path} ({e})") from None
    if not isinstance(data, dict):
        raise ValueError(f"프롬프트 파일은 JSON 객체여야 합니다: {path}")

    unknown = sorted(set(data) - set(PROMPT_KINDS) - {AUX_ITEMS_WORD, INPUT_LANGUAGE})
    missing = [k for k in PROMPT_KINDS if k not in data]
    if unknown:
        raise ValueError(f"프롬프트 파일에 알 수 없는 키가 있습니다: {', '.join(unknown)} ({path})")
    if missing:
        raise ValueError(f"프롬프트 파일에 빠진 키가 있습니다: {', '.join(missing)} ({path})")
    for kind in PROMPT_KINDS:
        if not isinstance(data[kind], str) or not data[kind].strip():
            raise ValueError(f"프롬프트 {kind}는 비어 있지 않은 문자열이어야 합니다 ({path})")
    if AUX_ITEMS_WORD in data:
        word = data[AUX_ITEMS_WORD]
        if not isinstance(word, str) or not word or word != word.strip() or word.splitlines() != [word]:
            raise ValueError(f"{AUX_ITEMS_WORD}는 앞뒤 공백 없는 한 줄의 비어 있지 않은 문자열이어야 합니다 ({path})")
    if INPUT_LANGUAGE in data and data[INPUT_LANGUAGE] not in INPUT_LANGUAGES:
        raise ValueError(f"{INPUT_LANGUAGE}는 {' 또는 '.join(map(repr, INPUT_LANGUAGES))}이어야 합니다: "
                         f"{data[INPUT_LANGUAGE]!r} ({path})")
    return {k: data[k] for k in (*PROMPT_KINDS, AUX_ITEMS_WORD, INPUT_LANGUAGE) if k in data}


def aux_items_word(prompts: dict) -> str:
    """Generalization design 4.1: the domain file's word for items in the aux head, or the authors' "works"."""
    return prompts.get(AUX_ITEMS_WORD, DEFAULT_AUX_ITEMS_WORD)


def input_language(prompts: dict) -> str:
    """Generalization design 7.2: the language of the domain's data, "en" unless the domain file says "ko"."""
    return prompts.get(INPUT_LANGUAGE, DEFAULT_INPUT_LANGUAGE)


# ---------------------------------------------------------------- prep input

class PrepError(Exception):
    """prep/<version>/ is missing a file or is inconsistent (exit code 3)."""


@dataclass(frozen=True)
class Relation:
    name: str
    head_type: str          # "item" or "aux"
    tail_type: str
    sentence: str           # {head} ... {tails}
    reverse_sentence: str   # {tail} ... {head}


@dataclass
class Prep:
    """What the raw profiles need from prep/<version>/. Lists are indexed by *_idx."""
    meta: dict
    item_ids: list          # item_idx -> item_id
    item_names: list        # item_idx -> name
    aux_ids: list           # aux_idx -> aux_id
    aux_names: list         # aux_idx -> name
    user_ids: list          # user_idx -> user_id
    relations: list         # rel_idx -> Relation
    kg: list                # [(head node_idx, rel_idx, tail node_idx)] as in kg.csv
    item_reviews: dict      # item_idx -> [(user_idx, [review text, ...])], train pairs only
    # (user_idx, item_idx) -> [timestamp or None, ...] of the train pair's reviews, in item_reviews' order
    # (vehicle_market rolling design 4.1: selection recent, user_window_days)
    pair_times: dict = field(default_factory=dict)

    @property
    def n_items(self) -> int:
        return len(self.item_ids)

    def is_item(self, node: int) -> bool:
        return node < self.n_items

    def node_name(self, node: int) -> str:
        return self.item_names[node] if self.is_item(node) else self.aux_names[node - self.n_items]


def read_csv_rows(path: Path) -> list:
    try:
        with open(path, encoding="utf-8", newline="") as f:
            return list(csv.DictReader(f))
    except FileNotFoundError:
        raise PrepError(f"prep 파일이 없습니다: {path}") from None


def check_indexed(rows: list, idx_key: str, expected: int, path: Path):
    """Rows must be in *_idx order 0..n-1 and their number must match meta.json."""
    if len(rows) != expected:
        raise PrepError(f"{path.name}: 행 수 {len(rows)}가 meta.json의 개수 {expected}와 다릅니다")
    for pos, row in enumerate(rows):
        if int(row[idx_key]) != pos:
            raise PrepError(f"{path.name}: {pos + 2}행의 {idx_key}가 {row[idx_key]}입니다 ({pos}이어야 함)")


def load_prep(prep_dir: Path) -> Prep:
    """Read prep/<version>/ with light consistency checks (counts, contiguous *_idx, node and
    relation ranges, every train pair present in interactions.jsonl). Keeps only the review text
    of train pairs: valid / test reviews must not reach the profiles (design 1.4, 5.1)."""
    try:
        with open(prep_dir / "meta.json", encoding="utf-8") as f:
            meta = json.load(f)
    except FileNotFoundError:
        raise PrepError(f"prep 파일이 없습니다: {prep_dir / 'meta.json'}") from None
    n_items, n_aux = meta["n_items"], meta["n_aux"]

    items = read_csv_rows(prep_dir / "item_list.csv")
    check_indexed(items, "item_idx", n_items, prep_dir / "item_list.csv")
    auxs = read_csv_rows(prep_dir / "aux_list.csv")
    check_indexed(auxs, "aux_idx", n_aux, prep_dir / "aux_list.csv")
    if any(int(r["node_idx"]) != int(r["item_idx"]) for r in items) or \
            any(int(r["node_idx"]) != n_items + int(r["aux_idx"]) for r in auxs):
        raise PrepError("item_list.csv / aux_list.csv: node_idx가 규칙(아이템 먼저, aux는 아이템 수 + aux_idx)과 다릅니다")
    users = read_csv_rows(prep_dir / "user_list.csv")
    check_indexed(users, "user_idx", meta["n_users"], prep_dir / "user_list.csv")
    rels = read_csv_rows(prep_dir / "relation_list.csv")
    check_indexed(rels, "rel_idx", meta["n_relations"], prep_dir / "relation_list.csv")
    relations = [Relation(r["relation"], r["head_type"], r["tail_type"], r["sentence"], r["reverse_sentence"])
                 for r in rels]

    n_nodes = n_items + n_aux
    kg = [(int(r["head"]), int(r["relation"]), int(r["tail"])) for r in read_csv_rows(prep_dir / "kg.csv")]
    for h, rel, t in kg:
        if not (0 <= h < n_nodes and 0 <= t < n_nodes and 0 <= rel < len(relations)):
            raise PrepError(f"kg.csv: 범위를 벗어난 값이 있습니다 ({h}, {rel}, {t})")

    train = set()
    try:
        with open(prep_dir / "train.txt", encoding="utf-8") as f:
            for line in f:
                u, *its = map(int, line.split())
                if not 0 <= u < len(users) or any(not 0 <= i < n_items for i in its):
                    raise PrepError(f"train.txt: 범위를 벗어난 번호가 있습니다 (user_idx {u})")
                train.update((u, i) for i in its)
    except FileNotFoundError:
        raise PrepError(f"prep 파일이 없습니다: {prep_dir / 'train.txt'}") from None

    item_reviews, pair_times, found = {}, {}, 0
    try:
        with open(prep_dir / "interactions.jsonl", encoding="utf-8") as f:
            for line in f:
                row = json.loads(line)
                u, i = row["user_idx"], row["item_idx"]
                if (u, i) in train:
                    found += 1
                    item_reviews.setdefault(i, []).append((u, [r["text"] for r in row["reviews"]]))
                    pair_times[(u, i)] = [r.get("timestamp") for r in row["reviews"]]
    except FileNotFoundError:
        raise PrepError(f"prep 파일이 없습니다: {prep_dir / 'interactions.jsonl'}") from None
    if found != len(train):
        raise PrepError(f"interactions.jsonl: train 쌍 {len(train) - found}개가 없습니다")

    return Prep(meta=meta,
                item_ids=[r["item_id"] for r in items], item_names=[r["name"] for r in items],
                aux_ids=[r["aux_id"] for r in auxs], aux_names=[r["name"] for r in auxs],
                user_ids=[r["user_id"] for r in users],
                relations=relations, kg=kg, item_reviews=item_reviews, pair_times=pair_times)


# ---------------------------------------------------------------- sentences and sampling

def quote(name: str) -> str:
    """Design 4.1: names in single quotes. Quotes inside the name are kept as they are."""
    return f"'{name}'"


def join_names(quoted: list) -> str:
    """'A' / 'A', and 'B' / 'A', 'B', and 'C' (design 4.1: the author's format, comma even for two)."""
    if len(quoted) == 1:
        return quoted[0]
    return ", ".join(quoted[:-1]) + ", and " + quoted[-1]


def fill(template: str, **values: str) -> str:
    """Fill {head} / {tails} / {tail} and end with one '.'. A '.' already at the end of the template
    (validate_dataset only warns about it) is dropped first so it never doubles.
    str.replace, not str.format: other braces in a template must not break it."""
    text = template.rstrip()
    if text.endswith("."):
        text = text[:-1].rstrip()
    for key, value in values.items():
        text = text.replace("{" + key + "}", value)
    return text + "."


def name_order(prep: Prep, node: int) -> tuple:
    """Sort key: name by Unicode code point (design 4.1), node_idx breaks ties between equal names."""
    return prep.node_name(node), node


def forward_sentences(prep: Prep, head: int, edges: list) -> list:
    """Sentences for triples with this head: one per relation, its tails joined (design 4.1).
    edges: [(rel_idx, tail node_idx)]. Relations in rel_idx order, tails in name order."""
    by_rel = {}
    for rel, tail in edges:
        by_rel.setdefault(rel, []).append(tail)
    head_name = quote(prep.node_name(head))
    return [fill(prep.relations[rel].sentence, head=head_name,
                 tails=join_names([quote(prep.node_name(t)) for t in sorted(tails, key=lambda n: name_order(prep, n))]))
            for rel, tails in sorted(by_rel.items())]


def reverse_sentences(prep: Prep, tail: int, edges: list) -> list:
    """Sentences for triples with this tail: one per triple (design 4.1).
    edges: [(head node_idx, rel_idx)]. Relations in rel_idx order, heads in name order."""
    tail_name = quote(prep.node_name(tail))
    return [fill(prep.relations[rel].reverse_sentence, tail=tail_name, head=quote(prep.node_name(head)))
            for head, rel in sorted(edges, key=lambda e: (e[1], name_order(prep, e[0])))]


def entity_rng(seed: int, kind: str, entity_id: str) -> random.Random:
    """Design 4.3: one generator per entity, seeded by the string "<seed>:<kind>:<original ID>".
    A str seed does not depend on PYTHONHASHSEED, the processing order or other entities."""
    return random.Random(f"{seed}:{kind}:{entity_id}")


def pick(candidates: list, cap: int, rng: random.Random) -> list:
    """Design 4.3: candidates come already sorted. Up to `cap` of them: all, in that order, when
    there are no more than `cap`; otherwise rng.sample, in the order sample returns."""
    if len(candidates) <= cap:
        return list(candidates)
    return rng.sample(candidates, cap)


def times_of(prep: Prep, user: int, item: int, n: int) -> list:
    """The timestamps of a train pair's n reviews (vehicle_market rolling design 4.1). The newest-first
    selection and the user window need one for every review."""
    times = prep.pair_times.get((user, item), [])
    if not n or len(times) != n or any(isinstance(t, bool) or not isinstance(t, (int, float)) for t in times):
        raise PrepError(f"user {prep.user_ids[user]}, item {prep.item_ids[item]}: 리뷰 시각(timestamp)이 없어 "
                        f"최근 순(selection recent)이나 기간(user_window_days)으로 고를 수 없습니다")
    return times


def newest_first(times: list, rng: random.Random) -> list:
    """Vehicle_market rolling design 4.1: the positions of `times`, newest first. Equal times come in an order
    shuffled by the entity's own generator (design 4.3), so a tie never favours the IDs that sort first."""
    order = list(range(len(times)))
    rng.shuffle(order)
    return sorted(order, key=lambda k: -times[k])


# ---------------------------------------------------------------- item raw profiles

def review_units(prep: Prep, item: int) -> list:
    """Design 5.1: every review on a train pair of this item is one candidate, sorted by
    (the reviewer's user_id, position in that pair's reviews list). Only the text is used."""
    pairs = sorted(prep.item_reviews.get(item, []), key=lambda e: prep.user_ids[e[0]])
    return [text for _, texts in pairs for text in texts]


def review_unit_times(prep: Prep, item: int) -> list:
    """The timestamps of review_units(prep, item), in the same order."""
    pairs = sorted(prep.item_reviews.get(item, []), key=lambda e: prep.user_ids[e[0]])
    return [t for user, texts in pairs for t in times_of(prep, user, item, len(texts))]


REVIEW_HEAD = "Some users say: "


def item_raw_parts(prep: Prep, item: int, forward: list, reverse: list, seed: int, review_cap: int,
                   selection: str = "random", kg_sentences: bool = True) -> tuple:
    """Design 5.1: the sentences (forward, then reverse) and the picked reviews of one item.
    forward: [(rel_idx, tail)] of triples with this item as head (item -> aux, item -> item).
    reverse: [(head item, rel_idx)] of item -> item triples with this item as tail.
    Vehicle_market rolling design 4.1: selection recent takes the review_cap newest reviews, newest first.
    3.5: kg_sentences False leaves the sentences out (the ablation without the knowledge graph)."""
    sentences = []
    if kg_sentences:
        sentences = forward_sentences(prep, item, forward) + reverse_sentences(prep, item, reverse)
    rng = entity_rng(seed, "item", prep.item_ids[item])
    units = review_units(prep, item)
    if selection == "recent":
        reviews = [units[k] for k in newest_first(review_unit_times(prep, item), rng)[:review_cap]] if units else []
    else:
        reviews = pick(units, review_cap, rng)
    if not sentences and not reviews:
        if not kg_sentences:
            raise PrepError(f"item {prep.item_ids[item]}: 지식 그래프 문장을 빼면(item_kg_sentences false) train "
                            f"리뷰가 없어 프로필을 만들 수 없습니다")
        # every item is in at least one triple (spec required condition 1, preprocessing 5.5)
        raise PrepError(f"item {prep.item_ids[item]}: 트리플도 train 리뷰도 없어 프로필을 만들 수 없습니다")
    return sentences, reviews


def append_reviews(text: str, reviews: list, spans: list) -> str:
    """text + `'<r1>', '<r2>'`. Reviews are used as they are: no cutting, quotes kept. Each review's
    [start, end) inside its quotes is appended to spans (review_spans, for design 6.4 rule 3)."""
    for k, review in enumerate(reviews):
        text += (", " if k else "") + "'"
        spans.append([len(text), len(text) + len(review)])
        text += review + "'"
    return text


def assemble(sentences: list, reviews: list) -> tuple:
    """Design 5.1 layout: the sentences, then `Some users say: '<r1>', '<r2>'`, joined by one space.
    Returns the text and its review_spans, so the LLM stage can trim reviews (design 6.4 rule 3)."""
    text = " ".join(sentences)
    spans = []
    if reviews:
        text = append_reviews(text + (" " if text else "") + REVIEW_HEAD, reviews, spans)
    return text, spans


def item_raw_profile(prep: Prep, item: int, forward: list, reverse: list, seed: int, review_cap: int,
                     selection: str = "random", kg_sentences: bool = True) -> str:
    """Design 5.1: one item's raw profile text."""
    return assemble(*item_raw_parts(prep, item, forward, reverse, seed, review_cap, selection, kg_sentences))[0]


def build_item_raw_profiles(prep: Prep, seed: int, review_cap: int, with_spans: bool = False,
                            selection: str = "random", kg_sentences: bool = True) -> list:
    """Item raw profile texts, or (text, review_spans) pairs with with_spans, indexed by item_idx."""
    forward = [[] for _ in range(prep.n_items)]
    reverse = [[] for _ in range(prep.n_items)]
    for head, rel, tail in prep.kg:
        if prep.is_item(head):
            forward[head].append((rel, tail))
            if prep.is_item(tail):
                reverse[tail].append((head, rel))
    profiles = [assemble(*item_raw_parts(prep, i, forward[i], reverse[i], seed, review_cap, selection, kg_sentences))
                for i in range(prep.n_items)]
    return profiles if with_spans else [text for text, _ in profiles]


# ---------------------------------------------------------------- aux raw profiles

def aux_head(prep: Prep, aux: int, items_word: str = DEFAULT_AUX_ITEMS_WORD) -> str:
    """Design 5.2: the author's head sentence. items_word comes from the domain file (generalization
    design 4.1); its default "works" keeps the authors' sentence."""
    return f"Entity name {quote(prep.aux_names[aux])} is associated with the following {items_word}:"


def aux_edges(prep: Prep) -> tuple:
    """Per aux_idx: links {item: [rel_idx, ...]} from item -> aux triples with this aux as tail, forward
    [(rel_idx, tail aux node)] and reverse [(head aux node, rel_idx)] from aux -> aux triples.
    aux -> item triples are not allowed by the spec and are not read."""
    n_aux = len(prep.aux_names)
    links = [{} for _ in range(n_aux)]
    forward = [[] for _ in range(n_aux)]
    reverse = [[] for _ in range(n_aux)]
    for head, rel, tail in prep.kg:
        if prep.is_item(tail):
            continue
        aux = tail - prep.n_items
        if prep.is_item(head):
            links[aux].setdefault(head, []).append(rel)
        else:
            forward[head - prep.n_items].append((rel, tail))
            reverse[aux].append((head, rel))
    return links, forward, reverse


def aux_raw_profile(prep: Prep, aux: int, links: dict, forward: list, reverse: list, item_profiles: list,
                    seed: int, item_cap: int, items_word: str = DEFAULT_AUX_ITEMS_WORD) -> str:
    """Design 5.2 / 5.3: one aux's raw profile.

    - the head sentence (with items_word, generalization design 4.1), then one line per picked item:
      "- " + the reverse sentences of every relation
      linking that item to this aux (rel_idx order) + " " + the item's LLM profile, used as it is
    - items: the distinct items pointing to this aux, sorted by item_id; at most item_cap of them, picked
      with the aux's own generator (design 4.3)
    - aux -> aux sentences, forward (this aux as head) then reverse (as tail), as one paragraph on a last line
    links: {item: [rel_idx]}; forward: [(rel_idx, tail aux node)]; reverse: [(head aux node, rel_idx)]."""
    node = prep.n_items + aux
    candidates = sorted(links, key=lambda item: prep.item_ids[item])
    if not candidates:
        # every aux is the tail of an item -> aux triple (spec required condition 2, preprocessing 5.4)
        raise PrepError(f"aux {prep.aux_ids[aux]}: 연결된 아이템이 없어 프로필을 만들 수 없습니다")
    lines = [aux_head(prep, aux, items_word)]
    for item in pick(candidates, item_cap, entity_rng(seed, "aux", prep.aux_ids[aux])):
        sentences = reverse_sentences(prep, node, [(item, rel) for rel in links[item]])
        lines.append("- " + " ".join(sentences) + " " + item_profiles[item])
    aux_sentences = forward_sentences(prep, node, forward) + reverse_sentences(prep, node, reverse)
    if aux_sentences:
        lines.append(" ".join(aux_sentences))
    return "\n".join(lines)


def build_aux_raw_profiles(prep: Prep, item_profiles: list, seed: int, item_cap: int,
                           items_word: str = DEFAULT_AUX_ITEMS_WORD) -> list:
    """Aux raw profile texts indexed by aux_idx. item_profiles: the item LLM profile texts by item_idx."""
    links, forward, reverse = aux_edges(prep)
    return [aux_raw_profile(prep, a, links[a], forward[a], reverse[a], item_profiles, seed, item_cap, items_word)
            for a in range(len(prep.aux_names))]


# ---------------------------------------------------------------- user raw profiles

USER_HEAD = "User's interacted items are:"   # design 5.4, the author's phrases (improvements 4.9)
USER_COMMENTS = " User comments "


def user_pairs(prep: Prep) -> list:
    """Per user_idx: {item: [own review text, ...]} of the user's train pairs. prep.item_reviews holds every
    train pair and only those (load_prep), so valid / test items never reach a user profile (design 5.4)."""
    pairs = [{} for _ in prep.user_ids]
    for item, entries in prep.item_reviews.items():
        for user, texts in entries:
            pairs[user][item] = texts
    return pairs


def user_reviews(texts: list, mode: str) -> list:
    """Design 5.4 user_review_mode. all: every own review of the pair, in list order. none: no reviews
    (vehicle_market rolling design 3.5)."""
    if mode == "all":
        return list(texts)
    if mode == "none":
        return []
    raise ValueError(f"user_review_mode {mode!r}는 구현되지 않았습니다")   # load_settings allows only USER_REVIEW_MODES


DAY = 86400   # seconds; user_window_days counts in days of the timestamps (Unix seconds)


def user_selection(prep: Prep, user: int, pairs: dict, seed: int, item_cap: int, selection: str = "random",
                   window_days: int = 0) -> tuple:
    """Which train items a user raw profile shows, in order, with which own reviews of each.
    Returns ([(item, [review text, ...])], number of candidate items before the cap).

    - random (design 5.4): the train items sorted by item_id; at most item_cap, picked with the user's own
      generator (design 4.3); each pair's reviews in list order
    - window_days > 0 (vehicle_market rolling design 4.1): only reviews within window_days before the user's
      own last review count, and only items with such a review. The window ends at each user's last review,
      not at the data's: a user without recent activity (an old quarter user) keeps its last activity
    - recent (4.1): the items newest first (by their newest review counted); ties in an order shuffled by the
      user's generator; at most item_cap; each pair's reviews oldest first, so they read as a timeline
    pairs: {item: [own review text, ...]}."""
    candidates = sorted(pairs, key=lambda item: prep.item_ids[item])
    if not candidates:
        # every user keeps train items after the 5-interaction filter and the split (preprocessing 5.3, 6)
        raise PrepError(f"user {prep.user_ids[user]}: train 아이템이 없어 프로필을 만들 수 없습니다")
    kept = {item: list(range(len(pairs[item]))) for item in candidates}    # positions of the reviews counted
    times = {}
    if selection == "recent" or window_days:
        times = {item: times_of(prep, user, item, len(pairs[item])) for item in candidates}
    if window_days:
        start = max(max(t) for t in times.values()) - window_days * DAY
        kept = {item: [k for k in kept[item] if times[item][k] > start] for item in candidates}
        candidates = [item for item in candidates if kept[item]]
    rng = entity_rng(seed, "user", prep.user_ids[user])
    if selection == "recent":
        newest = [max(times[item][k] for k in kept[item]) for item in candidates]
        picked = [candidates[k] for k in newest_first(newest, rng)[:item_cap]]
        kept = {item: sorted(kept[item], key=lambda k: times[item][k]) for item in picked}
    else:
        picked = pick(candidates, item_cap, rng)
    return [(item, [pairs[item][k] for k in kept[item]]) for item in picked], len(candidates)


def user_raw_profile(prep: Prep, user: int, pairs: dict, item_profiles: list, seed: int, item_cap: int,
                     review_mode: str, selection: str = "random", window_days: int = 0, context: str = "") -> tuple:
    """Design 5.4: one user's raw profile and its review_spans.

    - the head line, then one line per item user_selection picks: "- " + the item's LLM profile (as it is) +
      " User comments '<r1>', '<r2>'" with the user's own reviews of that pair; no reviews, no comments part.
      No item name and no user ID line (design 5.4)
    - context (vehicle_market rolling design 4.2): when not empty, its own lines in front of the head line
    pairs: {item: [own review text, ...]}."""
    shown, _ = user_selection(prep, user, pairs, seed, item_cap, selection, window_days)
    text, spans = (context + "\n" if context else "") + USER_HEAD, []
    for item, texts in shown:
        text += "\n- " + item_profiles[item]
        reviews = user_reviews(texts, review_mode)
        if reviews:
            text = append_reviews(text + USER_COMMENTS, reviews, spans)
    return text, spans


def build_user_raw_profiles(prep: Prep, item_profiles: list, seed: int, item_cap: int, review_mode: str,
                            selection: str = "random", window_days: int = 0, contexts: list | None = None) -> list:
    """(text, review_spans) of every user, indexed by user_idx. contexts: load_user_context's texts."""
    pairs = user_pairs(prep)
    return [user_raw_profile(prep, u, pairs[u], item_profiles, seed, item_cap, review_mode, selection, window_days,
                             contexts[u] if contexts else "")
            for u in range(len(prep.user_ids))]


USER_CONTEXT_FILE = "user_context.csv"   # vehicle_market rolling design 4.2: <domain>/user_context.csv


def load_user_context(path: Path, prep: Prep) -> list:
    """Vehicle_market rolling design 4.2: user_id,text -> the text by user_idx, put in front of the user raw
    profile. Every prep user needs a row (an empty text puts nothing in front); rows of users the prep left
    out are not used. Raises PrepError."""
    try:
        with open(path, encoding="utf-8", newline="") as f:
            reader = csv.DictReader(f)
            if reader.fieldnames != ["user_id", "text"]:
                raise PrepError(f"{path.name}의 헤더는 user_id,text여야 합니다: {reader.fieldnames}")
            texts = {}
            for row in reader:
                if row["user_id"] in texts:
                    raise PrepError(f"{path.name}에 같은 user_id가 두 번 있습니다: {row['user_id']}")
                texts[row["user_id"]] = row["text"]
    except FileNotFoundError:
        raise PrepError(f"사용자 문맥 파일이 없습니다 (user_context true): {path}") from None
    missing = [u for u in prep.user_ids if u not in texts]
    if missing:
        raise PrepError(f"{path.name}에 없는 사용자 {len(missing):,}명: {', '.join(missing[:5])}"
                        + (" ..." if len(missing) > 5 else ""))
    return [texts[u] for u in prep.user_ids]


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


# ---------------------------------------------------------------- output and tracking

class TrackingError(Exception):
    """The profile folder does not match the current prep / config / files (exit code 3)."""


# Config keys each stage depends on. Only these are recorded and compared for the stage, so adding
# keys for later stages to the config file does not invalidate finished stages.
# LLM stages: the keys that change what the model writes. base_url, api_key_env, concurrency and
# transient_retries only change how the server is reached, so moving the server or tuning them keeps the
# stage valid.
LLM_CONFIG_KEYS = ("seed", "model", "context_length", "enable_thinking", "temperature", "top_p", "max_tokens",
                   "content_retries", "retry_temperature", "retry_top_p")
# The LLM keys that only shape content retries (design 6.5 ③). An answer accepted on the first attempt does
# not depend on them, so they are compared only when some success of the stage came from a retry. This
# also keeps a stage recorded before retry_top_p existed valid, as long as it never needed a retry.
RETRY_KEYS = ("content_retries", "retry_temperature", "retry_top_p")
STAGE_CONFIG_KEYS = {
    "item_raw": ("seed", "item_review_cap", "selection", "item_kg_sentences"),
    "item_llm": LLM_CONFIG_KEYS,
    "aux_raw": ("seed", "aux_item_cap"),
    "aux_llm": LLM_CONFIG_KEYS,
    "user_raw": ("seed", "user_item_cap", "user_review_mode", "selection", "user_window_days", "user_context"),
    "user_llm": LLM_CONFIG_KEYS,
}
# Design 6.7: the Claude API keys that change what the model writes. api_key_env, workspace_env, concurrency
# and transient_retries only change how the API is reached, and seed is not sent to Claude.
CLAUDE_LLM_CONFIG_KEYS = ("backend", "model", "thinking", "effort", "max_tokens", "content_retries")


def stage_config(stage: str, settings: Settings) -> dict:
    """The config values a stage depends on, recorded and compared (design chapter 10). A key of
    OPTION_DEFAULTS at its default is left out, as in the records made before the key existed."""
    keys = CLAUDE_LLM_CONFIG_KEYS if settings.claude and stage in LLM_STAGES else STAGE_CONFIG_KEYS[stage]
    values = settings.as_dict()
    return {k: values[k] for k in keys if not (k in OPTION_DEFAULTS and values[k] == OPTION_DEFAULTS[k])}

ITEM_RAW_INPUTS = ("item_list.csv", "aux_list.csv", "user_list.csv", "relation_list.csv", "kg.csv",
                   "train.txt", "interactions.jsonl")
ITEM_RAW_FILE = Path("raw") / "item_raw_profiles.jsonl"
AUX_RAW_INPUTS = ("item_list.csv", "aux_list.csv", "relation_list.csv", "kg.csv")   # plus the item LLM profiles
AUX_RAW_FILE = Path("raw") / "aux_raw_profiles.jsonl"
USER_RAW_INPUTS = ("item_list.csv", "user_list.csv", "train.txt", "interactions.jsonl")   # plus the item LLM profiles
USER_RAW_FILE = Path("raw") / "user_raw_profiles.jsonl"
ITEM_LLM_FILE = Path("llm") / "item_llm_profiles.jsonl"


def file_hash(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return "sha256:" + h.hexdigest()


def now() -> str:
    return datetime.now().astimezone().isoformat(timespec="seconds")


def git_info() -> dict:
    """Commit of this code and whether it has uncommitted changes; None when git is not available."""
    repo = Path(__file__).resolve().parent
    try:
        commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=repo, capture_output=True, text=True,
                                check=True).stdout.strip()
        dirty = subprocess.run(["git", "status", "--porcelain"], cwd=repo, capture_output=True, text=True,
                               check=True).stdout.strip() != ""
    except (OSError, subprocess.CalledProcessError):
        return {"git_commit": None, "git_dirty": None}
    return {"git_commit": commit, "git_dirty": dirty}


def percentiles(values: list) -> dict:
    """Nearest-rank median / 90% / 99% / max of a non-empty list."""
    v = sorted(values)
    at = lambda q: v[max(0, math.ceil(q * len(v)) - 1)]
    return {"median": at(0.5), "p90": at(0.9), "p99": at(0.99), "max": v[-1]}


def write_atomic(path: Path, text: str):
    """Write to a temporary file next to `path`, then rename: `path` is never half-written."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp")
    with open(tmp, "w", encoding="utf-8", newline="\n") as f:
        f.write(text)
    tmp.replace(path)


class Log:
    """Progress lines on the screen and in profile.log (design 6.6)."""

    def __init__(self, path: Path, stage: str):
        self.path, self.stage = path, stage

    def __call__(self, message: str):
        print(f"[{self.stage}] {message}")
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with open(self.path, "a", encoding="utf-8", newline="\n") as f:
            f.write(f"{now()} [{self.stage}] {message}\n")


def open_meta(run: "Run") -> dict:
    """Read profile meta.json, or start a new one. Stops when the prep it was made from changed
    (design chapter 10): a new prep version gets a new folder; the same version must not change."""
    prep_hash = file_hash(run.prep_dir / "meta.json")
    path = run.out_dir / "meta.json"
    prompts_file = f"{run.domain_file}.json" if run.domain_file else None   # recorded only with --domain-file
    if not path.exists():
        meta = {"domain": run.domain_dir.name, "prep_version": run.prep_version, "prep_meta_sha256": prep_hash,
                "config_file": run.config_path.name, "stages": {}}
        if prompts_file:
            meta["prompts_file"] = prompts_file
        return meta
    with open(path, encoding="utf-8") as f:
        meta = json.load(f)
    if meta.get("prep_meta_sha256") != prep_hash:
        raise TrackingError(f"prep이 바뀌었습니다: {run.prep_dir / 'meta.json'}의 해시가 {path}의 기록과 다릅니다. "
                            f"새 prep이면 새 버전으로 만들고 그 버전으로 실행하세요")
    if meta.get("prompts_file") != prompts_file:
        recorded = meta.get("prompts_file") or f"{run.domain_dir.name}.json (폴더 이름)"
        raise TrackingError(f"도메인 파일이 기록과 다릅니다: 기록 {recorded}, 지금 {prompts_file or f'{run.domain_dir.name}.json (폴더 이름)'}. "
                            f"같은 프로필 폴더는 같은 도메인 파일로 이어서 만듭니다")
    return meta


def save_meta(run: "Run", meta: dict):
    write_atomic(run.out_dir / "meta.json", json.dumps(meta, ensure_ascii=False, indent=2) + "\n")


DOMAIN_FILE_DEFAULTS = {AUX_ITEMS_WORD: DEFAULT_AUX_ITEMS_WORD}


def shown_domain_value(values: dict, key: str) -> str:
    return repr(values[key]) if key in values else f"{DOMAIN_FILE_DEFAULTS[key]!r} (기본값)"


def stage_differences(record: dict, config: dict, inputs=None, prompt=None, retried=True, domain_file=None) -> list:
    """What differs between a stage record and the current run: config keys of the stage, input hashes,
    the prompt (LLM stages), domain file values (aux_raw: generalization design 4.1; a value left at its
    default is not recorded, so a record without it means the default). inputs / prompt / domain_file None:
    not compared. retried False: no success of the stage came from a content retry, so RETRY_KEYS are not
    compared."""
    problems = []
    if domain_file is not None:
        recorded = record.get("domain_file", {})
        for key in sorted(set(domain_file) | set(recorded)):
            if recorded.get(key) != domain_file.get(key):
                problems.append(f"도메인 파일 {key}: 기록 {shown_domain_value(recorded, key)}, "
                                f"지금 {shown_domain_value(domain_file, key)}")
    keys = set(config) | set(record.get("config", {}))
    if not retried:
        keys -= set(RETRY_KEYS)
    for key in sorted(keys):
        recorded, now_ = (c.get(key, OPTION_DEFAULTS.get(key)) for c in (record.get("config", {}), config))
        if recorded != now_:
            problems.append(f"설정 {key}: 기록 {recorded!r}, 지금 {now_!r}")
    for name in sorted(set(inputs or {}) | (set(record.get("inputs", {})) if inputs is not None else set())):
        if record.get("inputs", {}).get(name) != inputs.get(name):
            problems.append(f"입력 파일 {name}의 해시가 다릅니다")
    if prompt is not None and record.get("prompt") != prompt:
        problems.append("프롬프트가 기록과 다릅니다")
    return problems


def check_finished_stage(stage: str, record, config: dict, inputs: dict, output: Path, prompt=None,
                         retried=True, domain_file=None):
    """Design chapter 10: a finished stage is skipped only if it still matches what it was made from."""
    if not record or record.get("status") != "done":
        raise TrackingError(f"{output}이 있지만 meta.json에 {stage} 완료 기록이 없습니다 "
                            f"(실행이 중간에 끊긴 것으로 보입니다). 파일을 지우고 다시 실행하세요")
    problems = stage_differences(record, config, inputs, prompt, retried, domain_file)
    if record.get("output") != file_hash(output):
        problems.append(f"출력 파일 {output.name}이 기록 이후 바뀌었습니다")
    if problems:
        raise TrackingError(f"{stage}이 이미 있지만 지금과 맞지 않습니다:\n  - " + "\n  - ".join(problems) +
                            "\n설정을 바꾸려면 새 이름의 설정 파일을 만들고, 다시 만들려면 출력 파일을 직접 지우세요")


def item_raw_stats(prep: Prep, texts: list, review_cap: int) -> dict:
    used = [min(len(review_units(prep, i)), review_cap) for i in range(prep.n_items)]
    return {
        "items_without_reviews": sum(1 for n in used if n == 0),
        "reviews_used": sum(used),
        "reviews_per_item": percentiles(used),
        "words": percentiles([len(t.split()) for t in texts]),
    }


def run_item_raw(run: "Run"):
    """Stage item_raw: prep -> raw/item_raw_profiles.jsonl, recorded in meta.json."""
    stage, output = "item_raw", run.out_dir / ITEM_RAW_FILE
    log = Log(run.out_dir / "profile.log", stage)
    meta = open_meta(run)
    config = stage_config(stage, run.settings)
    inputs = {f"prep/{run.prep_version}/{name}": file_hash(run.prep_dir / name) for name in ITEM_RAW_INPUTS}

    if output.exists():
        check_finished_stage(stage, meta["stages"].get(stage), config, inputs, output)
        log(f"이미 완료되어 건너뜁니다: {output}")
        return

    record = {"status": "incomplete", "started": now(), "finished": None, "config": config, "inputs": inputs,
              "env": git_info()}
    meta["stages"][stage] = record
    save_meta(run, meta)
    log(f"시작: {run.prep_dir} -> {output}")

    prep = load_prep(run.prep_dir)
    s = run.settings
    profiles = build_item_raw_profiles(prep, s.seed, s.item_review_cap, with_spans=True, selection=s.selection,
                                       kg_sentences=s.item_kg_sentences)
    write_atomic(output, "".join(
        json.dumps({"item_idx": i, "item_id": prep.item_ids[i], "text": t, "review_spans": spans},
                   ensure_ascii=False) + "\n"
        for i, (t, spans) in enumerate(profiles)))
    texts = [t for t, _ in profiles]

    stats = item_raw_stats(prep, texts, run.settings.item_review_cap)
    record.update(status="done", finished=now(), count=len(texts), output=file_hash(output), stats=stats)
    save_meta(run, meta)
    log(f"완료: {len(texts):,}개, 리뷰 없는 아이템 {stats['items_without_reviews']:,}개, "
        f"단어 수 중앙값 {stats['words']['median']:,} / 최대 {stats['words']['max']:,}")


STAGE_RUNNERS["item_raw"] = run_item_raw


def finished_source(meta: dict, source: str, path: Path) -> str:
    """Design 3 (completeness rule): the stage this one reads must be done, its output still the recorded
    one. Returns the output's hash."""
    record = meta["stages"].get(source)
    if not record or record.get("status") != "done" or not path.exists():
        raise TrackingError(f"{source} 단계가 끝나지 않았습니다. 먼저 --stage {source}를 실행하세요 (설계서 3장 완전성 규칙)")
    digest = file_hash(path)
    if record.get("output") != digest:
        raise TrackingError(f"{path}이 {source} 기록 이후 바뀌었습니다. 지우고 {source}부터 다시 만드세요")
    return digest


def read_item_llm_profiles(path: Path, prep: Prep) -> list:
    """Item LLM profile texts by item_idx. The file must hold exactly the prep's items, in order."""
    with open(path, encoding="utf-8") as f:
        rows = [json.loads(line) for line in f]
    if [row.get("item_idx") for row in rows] != list(range(prep.n_items)) or \
            [row.get("item_id") for row in rows] != prep.item_ids:
        raise TrackingError(f"{path}의 아이템이 prep의 아이템 {prep.n_items:,}개와 맞지 않습니다")
    return [row["text"] for row in rows]


def aux_raw_stats(links: list, forward: list, reverse: list, texts: list, item_cap: int) -> dict:
    """Design 8.5: how many items each aux links to (before the cap), how many were sampled, sentences."""
    sizes = [len(items) for items in links]
    return {
        "items_per_aux": percentiles(sizes),
        "aux_sampled": sum(n > item_cap for n in sizes),
        "items_used": sum(min(n, item_cap) for n in sizes),
        # forward sentences: one per relation; reverse: one per triple (design 4.1)
        "aux_aux_sentences": sum(len({rel for rel, _ in f}) + len(r) for f, r in zip(forward, reverse)),
        "words": percentiles([len(t.split()) for t in texts]),
    }


def run_raw_from_item_llm(run: "Run", stage: str, output_file: Path, prep_inputs: tuple, build, domain_file=None,
                          domain_inputs: tuple = ()):
    """aux_raw / user_raw: prep + llm/item_llm_profiles.jsonl -> one raw profile file, recorded in meta.json.
    item_llm must be done (design 3, completeness rule). build(prep, item_profiles) returns the file's
    lines (dicts), the stats and the finish message. domain_file: the domain file values the stage uses
    that are not at their defaults (aux_raw, generalization design 4.1); recorded only when not empty.
    domain_inputs: files of the domain folder the stage also reads (user_raw: user_context.csv)."""
    output = run.out_dir / output_file
    log = Log(run.out_dir / "profile.log", stage)
    meta = open_meta(run)
    item_llm = run.out_dir / ITEM_LLM_FILE
    item_llm_hash = finished_source(meta, "item_llm", item_llm)
    config = stage_config(stage, run.settings)
    inputs = {f"prep/{run.prep_version}/{name}": file_hash(run.prep_dir / name) for name in prep_inputs}
    inputs[ITEM_LLM_FILE.as_posix()] = item_llm_hash
    for name in domain_inputs:
        if not (run.domain_dir / name).is_file():
            raise PrepError(f"도메인 폴더에 {name}이 없습니다: {run.domain_dir / name}")
        inputs[name] = file_hash(run.domain_dir / name)

    if output.exists():
        check_finished_stage(stage, meta["stages"].get(stage), config, inputs, output, domain_file=domain_file)
        log(f"이미 완료되어 건너뜁니다: {output}")
        return

    record = {"status": "incomplete", "started": now(), "finished": None, "config": config, "inputs": inputs,
              "env": git_info()}
    if domain_file:
        record["domain_file"] = domain_file
    meta["stages"][stage] = record
    save_meta(run, meta)
    log(f"시작: {run.prep_dir} + {item_llm} -> {output}")

    prep = load_prep(run.prep_dir)
    rows, stats, message = build(prep, read_item_llm_profiles(item_llm, prep))
    write_atomic(output, "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows))
    record.update(status="done", finished=now(), count=len(rows), output=file_hash(output), stats=stats)
    save_meta(run, meta)
    log(message)


def run_aux_raw(run: "Run"):
    """Stage aux_raw: prep + llm/item_llm_profiles.jsonl -> raw/aux_raw_profiles.jsonl (design 5.2, 5.3).
    The head sentence takes aux_items_word from the domain file (generalization design 4.1)."""
    word = aux_items_word(load_prompts(run.prompts_name))
    domain_file = {} if word == DEFAULT_AUX_ITEMS_WORD else {AUX_ITEMS_WORD: word}

    def build(prep: Prep, item_profiles: list):
        links, forward, reverse = aux_edges(prep)
        cap = run.settings.aux_item_cap
        texts = [aux_raw_profile(prep, a, links[a], forward[a], reverse[a], item_profiles, run.settings.seed, cap,
                                 word)
                 for a in range(len(prep.aux_names))]
        stats = aux_raw_stats(links, forward, reverse, texts, cap)
        rows = [{"aux_idx": a, "aux_id": prep.aux_ids[a], "text": t} for a, t in enumerate(texts)]
        return rows, stats, (f"완료: {len(texts):,}개, 연결 아이템이 {cap}개를 넘어 무작위로 고른 aux "
                             f"{stats['aux_sampled']:,}개, 단어 수 중앙값 {stats['words']['median']:,} / "
                             f"최대 {stats['words']['max']:,}")
    run_raw_from_item_llm(run, "aux_raw", AUX_RAW_FILE, AUX_RAW_INPUTS, build, domain_file)


def user_raw_stats(sizes: list, profiles: list, item_cap: int, contexts: list | None = None) -> dict:
    """Design 8.5: how many candidate items each user has before the cap (its train items; with
    user_window_days those within the window), how many were capped, reviews used; with user_context, how many
    users have a context text."""
    stats = {
        "items_per_user": percentiles(sizes),
        "users_sampled": sum(n > item_cap for n in sizes),
        "items_used": sum(min(n, item_cap) for n in sizes),
        "reviews_used": sum(len(spans) for _, spans in profiles),
        "words": percentiles([len(text.split()) for text, _ in profiles]),
    }
    if contexts is not None:
        stats["users_with_context"] = sum(1 for c in contexts if c)
    return stats


def run_user_raw(run: "Run"):
    """Stage user_raw: prep + llm/item_llm_profiles.jsonl (+ user_context.csv) -> raw/user_raw_profiles.jsonl
    (design 5.4, vehicle_market rolling design 4.1, 4.2)."""
    s = run.settings

    def build(prep: Prep, item_profiles: list):
        pairs = user_pairs(prep)
        contexts = load_user_context(run.domain_dir / USER_CONTEXT_FILE, prep) if s.user_context else None
        profiles = build_user_raw_profiles(prep, item_profiles, s.seed, s.user_item_cap, s.user_review_mode,
                                           s.selection, s.user_window_days, contexts)
        sizes = [user_selection(prep, u, pairs[u], s.seed, s.user_item_cap, s.selection, s.user_window_days)[1]
                 for u in range(len(prep.user_ids))]
        stats = user_raw_stats(sizes, profiles, s.user_item_cap, contexts)
        rows = [{"user_idx": u, "user_id": prep.user_ids[u], "text": text, "review_spans": spans}
                for u, (text, spans) in enumerate(profiles)]
        how = "무작위로 고른" if s.selection == "random" else "최근 것만 남긴"
        within = f" (최근 {s.user_window_days}일 안)" if s.user_window_days else ""
        return rows, stats, (f"완료: {len(rows):,}개, train 아이템이{within} {s.user_item_cap}개를 넘어 {how} 사용자 "
                             f"{stats['users_sampled']:,}명, 단어 수 중앙값 {stats['words']['median']:,} / "
                             f"최대 {stats['words']['max']:,}")
    run_raw_from_item_llm(run, "user_raw", USER_RAW_FILE, USER_RAW_INPUTS, build,
                          domain_inputs=(USER_CONTEXT_FILE,) if s.user_context else ())


STAGE_RUNNERS["aux_raw"] = run_aux_raw
STAGE_RUNNERS["user_raw"] = run_user_raw


# ---------------------------------------------------------------- LLM stages: run, log, resume (design 6.6)

LLM_STAGES = {"item_llm": "item", "aux_llm": "aux", "user_llm": "user"}   # stage -> entity kind
REVIEW_KINDS = ("item", "user")                       # kinds whose raw profiles carry review_spans (design 8.2)
WORD_LIMITS = {"item": 150, "aux": 150, "user": 100}  # design 7.1; the limits are written in the prompts
FAILED_STATUSES = ("too_long", "content_failed", "transient_failed")
PROGRESS_EVERY = 60.0                                 # seconds between progress lines
FAILURES_SHOWN = 20                                   # failed entities listed at the end of a run


class StageIncomplete(Exception):
    """Some entities have no profile; the stage stays incomplete (exit code 4). A rerun retries them."""


def text_hash(text: str) -> str:
    return "sha256:" + hashlib.sha256(text.encode("utf-8")).hexdigest()


def latest_log_lines(path: Path, idx_key: str, raw_hashes: list) -> dict:
    """Design 6.6: per entity, the latest log line made from its current raw profile. A success is never
    replaced. Lines made from another raw profile (raw_sha256 differs) do not count, and neither does a
    line cut off by a crash."""
    latest = {}
    if not path.exists():
        return latest
    with open(path, encoding="utf-8") as f:
        for text in f:
            try:
                line = json.loads(text)
            except json.JSONDecodeError:
                continue
            i = line.get(idx_key) if isinstance(line, dict) else None
            if not isinstance(i, int) or not 0 <= i < len(raw_hashes) or line.get("raw_sha256") != raw_hashes[i]:
                continue
            if latest.get(i, {}).get("status") != "ok":
                latest[i] = line
    return latest


def open_log(path: Path):
    """Append mode. A line cut off by a crash is closed with a newline first, so new lines stay whole."""
    path.parent.mkdir(parents=True, exist_ok=True)
    cut = False
    if path.exists() and path.stat().st_size > 0:
        with open(path, "rb") as f:
            f.seek(-1, os.SEEK_END)
            cut = f.read(1) != b"\n"
    f = open(path, "a", encoding="utf-8", newline="\n")
    if cut:
        f.write("\n")
    return f


def format_duration(seconds: float) -> str:
    if seconds >= 3600:
        return f"{int(seconds // 3600)}시간 {int(seconds % 3600 // 60)}분"
    return f"{int(seconds // 60)}분" if seconds >= 60 else "1분 미만"


def progress_line(done: int, total: int, failed: int, elapsed: float) -> str:
    left = elapsed / done * (total - done) if done else 0.0
    return f"진행: {done:,} / {total:,} ({done / total:.1%}), 실패 {failed:,}, 남은 시간 약 {format_duration(left)}"


def llm_stats(latest: dict, n: int, kind: str) -> dict:
    """Design 8.5 LLM statistics over the entities' current lines."""
    lines = list(latest.values())
    ok = [line for line in lines if line["status"] == "ok"]
    counted = [line["prompt_tokens"] for line in lines if isinstance(line.get("prompt_tokens"), int)]
    words = [len(line["text"].split()) for line in ok]
    return {
        "ok": len(ok),
        "failed": {s: sum(line["status"] == s for line in lines) for s in FAILED_STATUSES},
        "not_run": n - len(lines),
        "trimmed": sum(bool(line.get("trimmed")) for line in ok),
        "reviews_dropped": sum(bool(line.get("reviews_dropped")) for line in ok),
        "transient_retries": sum(line["transient_retries"] for line in lines),
        "content_retries": sum(max(line["attempt"] - 1, 0) for line in lines),
        "over_word_limit": sum(w > WORD_LIMITS[kind] for w in words),
        "prompt_tokens": percentiles(counted) if counted else None,
        "completion_tokens": percentiles([line["completion_tokens"] for line in ok]) if ok else None,
        "words": percentiles(words) if words else None,
    }


async def server_info(client, settings: Settings) -> dict:
    """What the server runs, checked before any request: the model must be the config's model (llama-server
    names it by --alias), and the context of one slot must hold context_length tokens. /props is
    llama-server's; when it is missing nothing more is checked. Claude API: claude_server_info."""
    if settings.claude:
        return await claude_server_info(client, settings)
    try:
        models = await guarded(client.get("/models", cast_to=object), "/v1/models")
        try:
            props = await guarded(client.get(f"{server_root(settings.base_url)}/props", cast_to=object), "/props")
        except ServerError:
            props = None
    except TransientError as e:
        raise ServerError(f"서버에 연결할 수 없습니다 ({settings.base_url}): {e}") from None
    ids = [m.get("id") for m in models.get("data", []) if isinstance(m, dict)] if isinstance(models, dict) else []
    if settings.model not in ids:
        raise ServerError(f"서버의 모델 {ids}에 설정의 model '{settings.model}'이 없습니다 "
                          f"(llama-server를 --alias {settings.model}로 띄우세요)")
    props = props if isinstance(props, dict) else {}
    generation = props.get("default_generation_settings")
    info = {"models": ids, "model_path": props.get("model_path"), "total_slots": props.get("total_slots"),
            "n_ctx": generation.get("n_ctx") if isinstance(generation, dict) else None}
    if isinstance(info["n_ctx"], int) and info["n_ctx"] < settings.context_length:
        raise ServerError(f"서버의 슬롯당 문맥 길이 {info['n_ctx']}가 설정의 context_length {settings.context_length}"
                          f"보다 작습니다 (llama-server -c를 --parallel 수 × {settings.context_length} 이상으로)")
    return info


async def claude_server_info(client, settings: Settings) -> dict:
    """Design 6.7: one free request (the model's entry in /v1/models) checks the key, the workspace and the
    model before any profile request. A refusal stops the stage like a wrong llama-server does."""
    try:
        model = await guarded_claude(client.models.retrieve(settings.model), "/v1/models")
    except TransientError as e:
        raise ServerError(f"Claude API에 연결할 수 없습니다: {e}") from None
    return {"api": "claude", "models": [model.id], "display_name": model.display_name, "total_slots": None}


async def run_requests(client, settings: Settings, prompt: str, todo: list, idx_key: str, raw_hashes: list,
                       latest: dict, log_path: Path, log, sleep):
    """concurrency workers take entities one by one. Every outcome is appended to the log at once and
    synced to disk, so whatever was received survives a stop or a crash (design 6.6). A ServerError in one
    worker cancels the others and stops the stage."""
    queue = list(reversed(todo))
    done = failed = 0
    started = last_report = time.monotonic()
    with open_log(log_path) as f:
        async def worker():
            nonlocal done, failed, last_report
            while queue:
                row = queue.pop()
                i = row[idx_key]
                outcome = await generate(client, settings, prompt, row["text"], row.get("review_spans"), sleep)
                line = {idx_key: i, "raw_sha256": raw_hashes[i], **outcome.as_dict(), "time": now()}
                f.write(json.dumps(line, ensure_ascii=False) + "\n")
                f.flush()
                os.fsync(f.fileno())
                latest[i] = line
                done += 1
                failed += outcome.status != "ok"
                if time.monotonic() - last_report >= PROGRESS_EVERY and done < len(todo):
                    last_report = time.monotonic()
                    log(progress_line(done, len(todo), failed, last_report - started))

        tasks = [asyncio.create_task(worker()) for _ in range(min(settings.concurrency, len(todo)))]
        try:
            await asyncio.gather(*tasks)
        except BaseException:
            for task in tasks:
                task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)
            raise


async def run_llm_stage(run: "Run", stage: str, http_client=None, sleep=asyncio.sleep):
    """An LLM stage: <kind>_raw profiles -> llm/<kind>_llm_log.jsonl -> llm/<kind>_llm_profiles.jsonl."""
    kind = LLM_STAGES[stage]
    source, idx_key, id_key = f"{kind}_raw", f"{kind}_idx", f"{kind}_id"
    raw_path = run.out_dir / "raw" / f"{kind}_raw_profiles.jsonl"
    log_path = run.out_dir / "llm" / f"{kind}_llm_log.jsonl"
    output = run.out_dir / "llm" / f"{kind}_llm_profiles.jsonl"
    log = Log(run.out_dir / "profile.log", stage)
    meta = open_meta(run)

    raw_hash = finished_source(meta, source, raw_path)
    config = stage_config(stage, run.settings)
    prompt = load_prompts(run.prompts_name)[kind]
    inputs = {f"raw/{raw_path.name}": raw_hash}
    record = meta["stages"].get(stage)

    if output.exists():
        # A finished stage holds only successes, so its content retries all led to a success. No stats
        # (an older record): assume retries, which compares every key.
        retried = (record or {}).get("stats", {}).get("content_retries") != 0
        check_finished_stage(stage, record, config, inputs, output, prompt, retried)
        log(f"이미 완료되어 건너뜁니다: {output}")
        return
    if not record and log_path.exists():
        raise TrackingError(f"{log_path}가 있지만 meta.json에 {stage} 기록이 없습니다. 로그를 지우고 다시 실행하세요")

    with open(raw_path, encoding="utf-8") as f:
        rows = [json.loads(line) for line in f]
    if [row[idx_key] for row in rows] != list(range(len(rows))):
        raise TrackingError(f"{raw_path}의 {idx_key}가 0부터 차례대로가 아닙니다")
    raw_hashes = [text_hash(row["text"]) for row in rows]
    latest = latest_log_lines(log_path, idx_key, raw_hashes)
    if record:
        retried = any(line["status"] == "ok" and line["attempt"] > 1 for line in latest.values())
        problems = stage_differences(record, config, prompt=prompt, retried=retried)
        if problems:
            raise TrackingError(f"{stage}이 진행 중이지만 지금과 맞지 않습니다:\n  - " + "\n  - ".join(problems) +
                                "\n진행 중인 로그는 기록된 설정과 프롬프트로 만든 것입니다. "
                                "설정을 바꾸려면 새 이름의 설정 파일을 만드세요")
    todo = [row for row in rows if latest.get(row[idx_key], {}).get("status") != "ok"]

    if todo:
        client = make_client(run.settings, http_client)
        try:
            server = await server_info(client, run.settings)
            record = {"status": "incomplete", "started": record["started"] if record else now(), "finished": None,
                      "config": config, "prompt": prompt, "inputs": inputs,
                      "env": {**git_info(), **llm_package_version(run.settings), "server": server}}
            meta["stages"][stage] = record
            save_meta(run, meta)
            slots = server["total_slots"]
            log(f"시작: {raw_path} -> {log_path}, 대상 {len(todo):,}개 (이미 성공 {len(rows) - len(todo):,}개), "
                f"동시 요청 {run.settings.concurrency}" + (f" (서버 슬롯 {slots})" if slots is not None else ""))
            if not run.settings.claude and kind in REVIEW_KINDS and any("review_spans" not in row for row in todo):
                log(f"주의: {raw_path.name}에 review_spans가 없어 긴 입력의 리뷰를 줄일 수 없습니다 "
                    f"(too_long이 됨). 줄이려면 원시 프로필을 지우고 {source}를 다시 실행하세요")
            await run_requests(client, run.settings, prompt, todo, idx_key, raw_hashes, latest, log_path, log, sleep)
        finally:
            await client.close()
    else:
        record = record or {}
        record.update(config=config, prompt=prompt, inputs=inputs)
        meta["stages"][stage] = record

    stats = llm_stats(latest, len(rows), kind)
    record["stats"] = stats
    failures = [latest[i] for i in sorted(latest) if latest[i]["status"] != "ok"]
    if failures or stats["not_run"]:
        save_meta(run, meta)
        counts = ", ".join(f"{s} {n:,}" for s, n in stats["failed"].items() if n)
        log(f"미완료: 성공 {stats['ok']:,} / {len(rows):,}, 실패 {len(failures):,}개 ({counts or '-'})")
        for line in failures[:FAILURES_SHOWN]:
            i = line[idx_key]
            log(f"  {idx_key} {i} ({rows[i][id_key]}): {line['status']} - {line['error']}")
        if len(failures) > FAILURES_SHOWN:
            log(f"  ... 외 {len(failures) - FAILURES_SHOWN:,}개 (전체는 {log_path})")
        raise StageIncomplete(f"{stage}: 프로필이 없는 엔티티가 {len(rows) - stats['ok']:,}개 있습니다. "
                              f"다시 실행하면 실패한 것만 다시 시도합니다")

    write_atomic(output, "".join(
        json.dumps({idx_key: i, id_key: rows[i][id_key], "text": latest[i]["text"]}, ensure_ascii=False) + "\n"
        for i in range(len(rows))))
    record.update(status="done", finished=now(), count=len(rows), output=file_hash(output))
    save_meta(run, meta)
    log(f"완료: {len(rows):,}개, 리뷰를 줄인 것 {stats['trimmed']:,}, 리뷰를 뺀 것 {stats['reviews_dropped']:,}, "
        f"재시도 일시적 {stats['transient_retries']:,} / 내용 {stats['content_retries']:,}, "
        f"단어 제한({WORD_LIMITS[kind]}) 초과 {stats['over_word_limit']:,}")


def run_item_llm(run: "Run", http_client=None, sleep=asyncio.sleep):
    """Stage item_llm: raw/item_raw_profiles.jsonl -> llm/item_llm_profiles.jsonl (design chapter 6)."""
    asyncio.run(run_llm_stage(run, "item_llm", http_client, sleep))


def run_aux_llm(run: "Run", http_client=None, sleep=asyncio.sleep):
    """Stage aux_llm: raw/aux_raw_profiles.jsonl -> llm/aux_llm_profiles.jsonl (design chapter 6)."""
    asyncio.run(run_llm_stage(run, "aux_llm", http_client, sleep))


def run_user_llm(run: "Run", http_client=None, sleep=asyncio.sleep):
    """Stage user_llm: raw/user_raw_profiles.jsonl -> llm/user_llm_profiles.jsonl (design chapter 6). Long
    inputs get the user's own reviews trimmed, over all the lines of the profile (design 6.4 rule 3)."""
    asyncio.run(run_llm_stage(run, "user_llm", http_client, sleep))


STAGE_RUNNERS["item_llm"] = run_item_llm
STAGE_RUNNERS["aux_llm"] = run_aux_llm
STAGE_RUNNERS["user_llm"] = run_user_llm


# ---------------------------------------------------------------- run

@dataclass(frozen=True)
class Run:
    """One invocation: where to read, where to write, which stage, with which settings."""
    domain_dir: Path
    prep_version: str
    config_path: Path
    stage: str
    settings: Settings
    domain_file: str | None = None    # --domain-file: prompts/<domain_file>.json instead of the folder name

    @property
    def prompts_name(self) -> str:
        return self.domain_file or self.domain_dir.name

    @property
    def method(self) -> str:
        return self.config_path.stem

    @property
    def prep_dir(self) -> Path:
        return self.domain_dir / "prep" / self.prep_version

    @property
    def out_dir(self) -> Path:
        return self.domain_dir / "profile" / f"{self.prep_version}_{self.method}"


def check_run(run: Run):
    """Checks that need no prep data. Raises ValueError."""
    if run.config_path.suffix != ".json":
        raise ValueError(f"설정 파일은 .json이어야 합니다: {run.config_path}")
    if not METHOD_NAME.fullmatch(run.method):
        raise ValueError(f"설정 파일 이름은 영어 소문자, 숫자, '-'만 쓸 수 있습니다: {run.config_path.name}")
    if not (run.prep_dir / "meta.json").is_file():
        raise ValueError(f"prep 폴더가 없거나 meta.json이 없습니다: {run.prep_dir}")
    if run.domain_file is not None and not DOMAIN_FILE_NAME.fullmatch(run.domain_file):
        raise ValueError(f"도메인 파일 이름은 영어 소문자, 숫자, '_'만 쓰고 '_'로 시작하지 않아야 합니다: {run.domain_file}")
    stages = ALL_STAGES if run.stage == "all" else (run.stage,)   # all: everything checked before the first stage
    missing = [stage for stage in stages if stage not in STAGE_RUNNERS]
    if missing:
        raise ValueError(f"아직 구현되지 않은 단계입니다: {', '.join(missing)}")
    if any(stage in LLM_STAGES for stage in stages):
        require_llm_package(run.settings)
    if any(stage in LLM_STAGES or stage == "aux_raw" for stage in stages):   # aux_raw: aux_items_word (generalization 4.1)
        load_prompts(run.prompts_name)


# ---------------------------------------------------------------- driver

def parse_args(argv=None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="SPiKE profiles: data/<domain>/prep/<ver> -> data/<domain>/profile/<ver>_<method>")
    p.add_argument("domain_dir", type=Path, help="domain folder, e.g. data/book")
    p.add_argument("--prep", required=True, help="prep version to read, e.g. v1")
    p.add_argument("--config", required=True, type=Path, help="configs/profile/<method>.json")
    p.add_argument("--stage", required=True, choices=STAGES)
    p.add_argument("--domain-file", help="read prompts/<NAME>.json instead of the domain folder's own name")
    return p.parse_args(argv)


def main(argv=None) -> int:
    """Exit codes: 0 success, 2 config error, 3 prep / output / tracking error, 4 stage incomplete (some
    entities failed; rerun to retry them), 5 server error (wrong server or model, refused request, prompt
    token mismatch). --stage all (generalization design 4.2): the six stages in order, each checked and
    skipped when done as on its own; the first stage that does not succeed stops it with its exit code."""
    a = parse_args(argv)
    try:
        run = Run(domain_dir=a.domain_dir, prep_version=a.prep, config_path=a.config, stage=a.stage,
                  settings=load_settings(a.config), domain_file=a.domain_file)
        check_run(run)
    except ValueError as e:
        print(f"설정 오류: {e}")
        return 2
    if run.stage != "all":
        return run_stage(run)
    for stage in ALL_STAGES:
        code = run_stage(replace(run, stage=stage))
        if code:
            print(f"[all] {stage}에서 멈췄습니다 (종료 코드 {code}). "
                  f"고친 뒤 같은 명령을 다시 실행하면 끝난 단계는 건너뛰고 이어서 합니다")
            return code
    print(f"[all] 6단계가 모두 끝났습니다: {run.out_dir}")
    return 0


def run_stage(run: Run) -> int:
    """One stage; its errors become exit codes (see main)."""
    try:
        STAGE_RUNNERS[run.stage](run)
    except PrepError as e:
        print(f"prep 오류: {e}")
        return 3
    except TrackingError as e:
        print(f"추적 오류: {e}")
        return 3
    except StageIncomplete as e:
        print(f"미완료: {e}")
        return 4
    except ServerError as e:
        print(f"서버 오류: {e}")
        return 5
    return 0


if __name__ == "__main__":
    sys.exit(main())

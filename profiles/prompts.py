"""프롬프트 파일 (설계서 7장, 도메인 일반화 설계서 4.1·7.2) (make_profiles.py를 나눈 것, 10-4 D)."""

import json
from pathlib import Path

# ---------------------------------------------------------------- prompts

PROMPTS_DIR = Path(__file__).resolve().parents[1] / "prompts"   # mySPiKE/prompts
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

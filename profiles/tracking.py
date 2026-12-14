"""출력과 추적: 파일, 기록(meta.json), 원재료 스테이지 (설계서 8, 10장) (make_profiles.py를 나눈 것, 10-4 D)."""

import hashlib
import json
import math
import subprocess
from datetime import datetime
from pathlib import Path

from profiles.prompts import AUX_ITEMS_WORD, DEFAULT_AUX_ITEMS_WORD, aux_items_word, load_prompts
from profiles.settings import LLM_STAGES, OPTION_DEFAULTS, STAGE_RUNNERS, Settings
from profiles.prep import Prep, PrepError, load_prep
from profiles.raw import (
    USER_CONTEXT_FILE,
    aux_edges,
    build_aux_raw_profiles,
    build_item_raw_profiles,
    build_user_raw_profiles,
    load_user_context,
    review_units,
    user_pairs,
    user_selection,
)

from typing import TYPE_CHECKING

if TYPE_CHECKING:                       # Run is in profiles/run.py, which imports this module
    from profiles.run import Run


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
    repo = Path(__file__).resolve().parents[1]      # mySPiKE (the repository)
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
        links, forward, reverse = edges = aux_edges(prep)
        cap = run.settings.aux_item_cap
        texts = build_aux_raw_profiles(prep, item_profiles, run.settings.seed, cap, word, edges)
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

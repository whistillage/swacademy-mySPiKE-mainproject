"""LLM 스테이지: 실행, 기록, 이어하기 (설계서 6.6) (make_profiles.py를 나눈 것, 10-4 D)."""

import asyncio
import hashlib
import json
import os
import time
from pathlib import Path

from profiles import llm_server
from profiles.settings import LLM_STAGES, STAGE_RUNNERS, Settings
from profiles.tracking import (
    Log,
    TrackingError,
    check_finished_stage,
    file_hash,
    finished_source,
    git_info,
    now,
    open_meta,
    percentiles,
    save_meta,
    stage_config,
    stage_differences,
    write_atomic,
)
from profiles.llm_server import ServerError, TransientError, guarded, guarded_claude, llm_package_version, server_root
from profiles.generate import generate
from profiles.prompts import load_prompts

from typing import TYPE_CHECKING

if TYPE_CHECKING:                       # Run is in profiles/run.py, which imports this module
    from profiles.run import Run


# ---------------------------------------------------------------- LLM stages: run, log, resume (design 6.6)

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
        client = llm_server.make_client(run.settings, http_client)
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

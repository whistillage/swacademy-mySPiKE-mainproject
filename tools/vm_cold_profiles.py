"""Cold-start profiles and vectors of the vehicle_market rolling evaluation (design 4.6).

    python tools/vm_cold_profiles.py data/<folder> --prep v1 --config configs/profile/<method>.json
                                     --encoder configs/embedding/<encoder>.json [--domain-file NAME]
                                     [--empty-context TEXT]

A target the folder has no model user for (an eval/c<cut>.csv row with an empty user_id: the cold-start markets,
design 3.3) is scored through the text route (design 5.6). Its profile is made like a user profile, from its
market context alone (<folder>/cold_context.csv, written by tools/vm_rolling_data.py), with the same user prompt,
LLM settings and encoder as the folder's user profiles. A target whose context is empty stops the tool, unless
--empty-context gives the profile it gets instead, without the LLM: in the folders without the market profile
(nomkt) a market's whole context can be its profile text. Such a target is left out of the context vectors, as a
user without a context is. The user profiles must be finished first:
    profile/<prep>_<method>/                user_llm done with this config and prompt (make_profiles.py)
    profile/<prep>_<method>/emb/<encoder>/  done with this encoder config, from the current user profiles
                                            (make_embeddings.py)
The config must have user_context true, so the user profiles read the same context in front of their items.

Writes profile/<prep>_<method>/cold/:
    raw_profiles.jsonl                  {"cold_idx", "target_id", "text"}: the context, as the LLM reads it
    llm_log.jsonl                       one line per LLM answer or failure, appended (make_profiles.py's lines)
    llm_profiles.jsonl                  {"cold_idx", "target_id", "text"}, when all succeeded (an empty context:
                                        the --empty-context text)
    emb/<encoder>/cold_embeddings.npz   ids: target ids, embeddings: float32 [targets, d]
    emb/<encoder>/cold_context_embeddings.npz, user_context_embeddings.npz
                                        the market context texts themselves through the same encoder, of the
                                        targets (cold_context.csv) and of the prep's users (user_context.csv,
                                        those with a context): the similar-market comparison (design 5.6)
    meta.json                           inputs, config, prompt, statistics, environment, output hashes
    cold.log                            progress lines

What is finished is skipped after checking it still matches; an unfinished LLM part resumes from its log. The
code never deletes anything: to make the profiles again, delete cold/ by hand.

Exit codes as make_profiles.py: 0 done, 2 config error, 3 data or tracking error, 4 incomplete (some targets
failed; run again to retry them), 5 server error.
"""

import argparse
import asyncio
import csv
import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import make_embeddings as me  # noqa: E402
import make_profiles as mp  # noqa: E402

CONTEXT_FILE = "cold_context.csv"
COLD_DIR = "cold"
RAW_FILE = "raw_profiles.jsonl"
LOG_FILE = "llm_log.jsonl"
LLM_FILE = "llm_profiles.jsonl"
NPZ_FILE = "cold_embeddings.npz"
CONTEXT_NPZ = {"cold": "cold_context_embeddings.npz", "user": "user_context_embeddings.npz"}
IDX = "cold_idx"
KIND = "user"            # the prompt, the LLM settings and the word limit are the user profiles'
USER_LLM_FILE = Path("llm") / "user_llm_profiles.jsonl"


class DataError(Exception):
    """cold_context.csv is missing or malformed (exit code 3)."""


def read_context(path: Path, empty_ok: bool = False) -> list:
    """[(target_id, text)] in file order: header target_id,text, each target once, no empty text unless empty_ok
    (such a target has nothing to be profiled from)."""
    if not path.is_file():
        raise DataError(f"{CONTEXT_FILE}이 없습니다: {path} (tools/vm_rolling_data.py가 씁니다)")
    with open(path, encoding="utf-8", newline="") as f:
        rows = list(csv.reader(f))
    if not rows or rows[0] != ["target_id", "text"]:
        raise DataError(f"{path.name}의 헤더가 target_id,text가 아닙니다: {rows[0] if rows else '(빈 파일)'}")
    rows = [r for r in rows[1:] if r]
    bad = [n for n, r in enumerate(rows, 2) if len(r) != 2 or not r[0].strip()]
    if bad:
        raise DataError(f"{path.name}의 {bad[0]}번째 줄이 target_id,text 두 칸이 아닙니다")
    twice = sorted(target for target, n in Counter(target for target, _ in rows).items() if n > 1)
    if twice:
        raise DataError(f"{path.name}에 두 번 이상 나오는 대상: {', '.join(twice)}")
    empty = [target for target, text in rows if not text.strip()]
    if empty and not empty_ok:
        raise DataError(f"시장 문맥이 빈 대상이 있습니다 (프로필을 만들 글이 없음, 대신 쓸 글은 --empty-context): "
                        f"{', '.join(empty)}")
    return [(target, text) for target, text in rows]


def check_user_profiles(run: mp.Run, prompt: str):
    """The folder's user profiles: user_llm done, with this config's LLM settings and this prompt."""
    if not (run.out_dir / "meta.json").is_file():
        raise mp.TrackingError(f"프로필 폴더가 없습니다: {run.out_dir} (make_profiles.py로 먼저 만드세요)")
    meta = mp.open_meta(run)               # the prep and the domain file must be the recorded ones
    mp.finished_source(meta, "user_llm", run.out_dir / USER_LLM_FILE)
    problems = mp.stage_differences(meta["stages"]["user_llm"], mp.stage_config("user_llm", run.settings),
                                    prompt=prompt)
    if problems:
        raise mp.TrackingError("사용자 프로필(user_llm)과 같은 설정·프롬프트로 만들어야 합니다:\n  - "
                               + "\n  - ".join(problems))


def check_user_embeddings(run: mp.Run, emb_dir: Path, enc: me.Settings) -> dict:
    """The folder's user vectors: made with this encoder config from the current user profiles. Returns
    their record."""
    path = emb_dir / "meta.json"
    if not path.is_file():
        raise mp.TrackingError(f"임베딩이 없습니다: {emb_dir} (make_embeddings.py로 먼저 만드세요)")
    record = json.loads(path.read_text(encoding="utf-8"))
    if record.get("status") != "done":
        raise mp.TrackingError(f"임베딩이 끝나지 않았습니다: {emb_dir}")
    problems = me.differences(record, enc.as_dict(), None)
    if record.get("inputs", {}).get(USER_LLM_FILE.as_posix()) != mp.file_hash(run.out_dir / USER_LLM_FILE):
        problems.append(f"{USER_LLM_FILE.as_posix()}이 임베딩을 만든 뒤 바뀌었습니다")
    if problems:
        raise mp.TrackingError(f"사용자 벡터({emb_dir})와 같은 인코더 설정이어야 합니다:\n  - " + "\n  - ".join(problems))
    return record


def write_jsonl(path: Path, rows: list):
    mp.write_atomic(path, "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))


async def make_llm(run: mp.Run, cold: Path, meta: dict, rows: list, prompt: str, log, http_client, sleep):
    """make_profiles.py's LLM requests, log and resume (design 6.6) for the cold-start targets. A target with an
    empty context is not asked: its profile is meta["llm"]["empty_context"] (run_cold allows it only then)."""
    record, output = meta["llm"], cold / LLM_FILE
    save = lambda: mp.write_atomic(cold / "meta.json", json.dumps(meta, ensure_ascii=False, indent=2) + "\n")
    if record.get("status") == "done":
        if not output.exists() or mp.file_hash(output) != record.get("output"):
            raise mp.TrackingError(f"{output}이 기록 이후 바뀌었거나 없습니다. 다시 만들려면 {cold}를 지우세요")
        log(f"프로필은 이미 완료되어 건너뜁니다: {output}")
        return
    raw_hashes = [mp.text_hash(row["text"]) for row in rows]
    asked = [row for row in rows if row["text"].strip()]
    latest = mp.latest_log_lines(cold / LOG_FILE, IDX, raw_hashes)
    todo = [row for row in asked if latest.get(row[IDX], {}).get("status") != "ok"]
    if todo:
        client = mp.make_client(run.settings, http_client)
        try:
            server = await mp.server_info(client, run.settings)
            record["env"] = {**mp.git_info(), **mp.llm_package_version(run.settings), "server": server}
            save()
            log(f"시작: {cold / RAW_FILE} -> {cold / LOG_FILE}, 대상 {len(todo):,}개 (이미 성공 {len(asked) - len(todo):,}개)")
            await mp.run_requests(client, run.settings, prompt, todo, IDX, raw_hashes, latest, cold / LOG_FILE, log,
                                  sleep)
        finally:
            await client.close()
    stats = mp.llm_stats(latest, len(asked), KIND)
    record["stats"] = stats
    failures = [latest[i] for i in sorted(latest) if latest[i]["status"] != "ok"]
    if failures or stats["not_run"]:
        save()
        for line in failures:
            log(f"  {rows[line[IDX]]['target_id']}: {line['status']} - {line['error']}")
        raise mp.StageIncomplete(f"프로필이 없는 대상이 {len(asked) - stats['ok']:,}개 있습니다. "
                                 f"다시 실행하면 실패한 것만 다시 시도합니다")
    write_jsonl(output, [{IDX: row[IDX], "target_id": row["target_id"],
                          "text": latest[row[IDX]]["text"] if row["text"].strip() else record["empty_context"]}
                         for row in rows])
    record.update(status="done", finished=mp.now(), count=len(rows), empty_context_targets=len(rows) - len(asked),
                  output=mp.file_hash(output))
    save()
    fixed = f" (문맥이 비어 정해진 글을 쓴 대상 {len(rows) - len(asked):,}개)" if len(asked) < len(rows) else ""
    log(f"프로필 완료: {len(rows):,}개{fixed}, 단어 제한({mp.WORD_LIMITS[KIND]}) 초과 {stats['over_word_limit']:,}")


class LazyEncoder:
    """make_embeddings.load_encoder once, at the first call (not at all when nothing is to be encoded)."""

    def __init__(self, enc: me.Settings):
        self.enc, self.encoder = enc, None

    def __call__(self):
        if self.encoder is None:
            self.encoder = me.load_encoder(self.enc)
        return self.encoder


def save_npz(path: Path, ids: list, vectors):
    import numpy as np
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp")
    with open(tmp, "wb") as f:
        np.savez(f, ids=np.array(ids, dtype=str), embeddings=vectors)
    tmp.replace(path)


def make_vectors(cold: Path, meta: dict, method: str, enc: me.Settings, user_emb: dict, log, encoder=None):
    """The cold-start profiles through the encoder of the user vectors (make_embeddings.py's encode)."""
    import numpy as np

    encoder = encoder or LazyEncoder(enc)
    out = cold / "emb" / method / NPZ_FILE
    inputs = {LLM_FILE: meta["llm"]["output"]}
    record = meta["emb"].get(method)
    if out.exists():
        problems = (me.differences(record, enc.as_dict(), inputs) if record and record.get("status") == "done"
                    else ["완료 기록이 없습니다"])
        if record and record.get("output") != mp.file_hash(out):
            problems.append(f"{NPZ_FILE}이 기록 이후 바뀌었습니다")
        if problems:
            raise mp.TrackingError(f"{out}이 이미 있지만 지금과 맞지 않습니다:\n  - " + "\n  - ".join(problems)
                                   + f"\n다시 만들려면 {out.parent}를 지우세요")
        log(f"벡터는 이미 완료되어 건너뜁니다: {out}")
        return
    rows = [json.loads(line) for line in (cold / LLM_FILE).read_text(encoding="utf-8").splitlines()]
    texts = [row["text"] for row in rows]
    record = {"config": enc.as_dict(), "inputs": inputs, "status": "incomplete", "started": mp.now()}
    if texts:
        vectors, counts = me.encode(encoder(), texts, enc)
        device = me.device_name(encoder().device)
    else:                                  # no cold-start target in this folder: an empty file of the right width
        vectors, counts, device = np.zeros((0, user_emb["model"]["dim"]), dtype=np.float32), [], None
    save_npz(out, [row["target_id"] for row in rows], vectors)
    record.update(model=user_emb["model"], env={**mp.git_info(), "torch": me.package_version("torch"),
                                                "transformers": me.package_version("transformers"), "device": device},
                  stats=me.kind_stats(vectors, counts, enc.max_length), status="done", finished=mp.now(),
                  output=mp.file_hash(out))
    meta["emb"][method] = record
    mp.write_atomic(cold / "meta.json", json.dumps(meta, ensure_ascii=False, indent=2) + "\n")
    log(f"벡터 완료: {len(texts):,}개 x {vectors.shape[1]} -> {out}")


def make_context_vectors(run: mp.Run, cold: Path, meta: dict, method: str, enc: me.Settings, user_emb: dict,
                         context: list, log, encoder=None):
    """Design 5.6, the similar-market comparison: the market context texts themselves through the same encoder,
    for the cold-start targets (cold_context.csv) and the prep's users (user_context.csv; a target or a user whose
    context is empty is left out, there is nothing to compare). Without a cold-start target, or without a user to
    compare with, nothing is encoded: both files are empty."""
    import numpy as np

    encoder = encoder or LazyEncoder(enc)
    folder = cold / "emb" / method
    paths = {kind: folder / name for kind, name in CONTEXT_NPZ.items()}
    inputs = {CONTEXT_FILE: mp.file_hash(run.domain_dir / CONTEXT_FILE),
              mp.USER_CONTEXT_FILE: mp.file_hash(run.domain_dir / mp.USER_CONTEXT_FILE)}
    records = meta.setdefault("context_emb", {})
    record = records.get(method)
    if any(path.exists() for path in paths.values()):
        problems = (me.differences(record, enc.as_dict(), inputs) if record and record.get("status") == "done"
                    else ["완료 기록이 없습니다"])
        problems += [f"{path.name}이 기록 이후 바뀌었거나 없습니다" for path in paths.values()
                     if record and record.get("outputs", {}).get(path.name) != (mp.file_hash(path) if path.exists()
                                                                                 else None)]
        if problems:
            raise mp.TrackingError(f"{folder}의 시장 문맥 벡터가 이미 있지만 지금과 맞지 않습니다:\n  - "
                                   + "\n  - ".join(problems) + f"\n다시 만들려면 {', '.join(CONTEXT_NPZ.values())}를 지우세요")
        log(f"시장 문맥 벡터는 이미 완료되어 건너뜁니다: {folder}")
        return
    prep = mp.load_prep(run.prep_dir)
    texts = mp.load_user_context(run.domain_dir / mp.USER_CONTEXT_FILE, prep)
    users = [(u, text) for u, text in zip(prep.user_ids, texts) if text.strip()]
    targets = [(t, text) for t, text in context if text.strip()]
    rows = {"cold": targets if users else [], "user": users if targets else []}
    record = {"config": enc.as_dict(), "inputs": inputs, "status": "incomplete", "started": mp.now()}
    outputs, stats, device = {}, {}, None
    for kind, path in paths.items():
        if rows[kind]:
            vectors, counts = me.encode(encoder(), [text for _, text in rows[kind]], enc)
            device = me.device_name(encoder().device)
        else:
            vectors, counts = np.zeros((0, user_emb["model"]["dim"]), dtype=np.float32), []
        save_npz(path, [i for i, _ in rows[kind]], vectors)
        outputs[path.name], stats[kind] = mp.file_hash(path), me.kind_stats(vectors, counts, enc.max_length)
    record.update(model=user_emb["model"], env={**mp.git_info(), "torch": me.package_version("torch"),
                                                "transformers": me.package_version("transformers"), "device": device},
                  stats={**stats, "users_without_context": len(texts) - len(users),
                         "targets_without_context": len(context) - len(targets)}, status="done",
                  finished=mp.now(), outputs=outputs)
    records[method] = record
    mp.write_atomic(cold / "meta.json", json.dumps(meta, ensure_ascii=False, indent=2) + "\n")
    empty = f"문맥이 빈 대상 {len(context) - len(targets):,}개, " if len(targets) < len(context) else ""
    log(f"시장 문맥 벡터 완료: 대상 {len(rows['cold']):,}개, 사용자 {len(rows['user']):,}명 "
        f"({empty}문맥이 빈 사용자 {len(texts) - len(users):,}명 뺌) -> {folder}")


async def run_cold(run: mp.Run, enc_path: Path, enc: me.Settings, http_client=None, sleep=asyncio.sleep,
                   empty_context: str = None) -> dict:
    prompt = mp.load_prompts(run.prompts_name)[KIND]
    check_user_profiles(run, prompt)
    user_emb = check_user_embeddings(run, run.out_dir / "emb" / enc_path.stem, enc)
    context = read_context(run.domain_dir / CONTEXT_FILE, empty_ok=empty_context is not None)
    fixed = empty_context if any(not text.strip() for _, text in context) else None   # recorded only when used
    cold = run.out_dir / COLD_DIR
    log = mp.Log(cold / "cold.log", "cold")
    config = mp.stage_config("user_llm", run.settings)
    inputs = {CONTEXT_FILE: mp.file_hash(run.domain_dir / CONTEXT_FILE)}
    rows = [{IDX: k, "target_id": target, "text": text} for k, (target, text) in enumerate(context)]

    path = cold / "meta.json"
    if path.exists():
        meta = json.loads(path.read_text(encoding="utf-8"))
        problems = mp.stage_differences(meta["llm"], config, inputs, prompt)
        if meta["llm"].get("empty_context") != fixed:
            problems.append(f"문맥이 빈 대상의 글: 기록 {meta['llm'].get('empty_context')!r}, 지금 {fixed!r}")
        if problems:
            raise mp.TrackingError(f"{cold}가 지금과 맞지 않습니다:\n  - " + "\n  - ".join(problems)
                                   + f"\n다시 만들려면 {cold}를 지우세요")
    else:
        meta = {"domain": run.domain_dir.name, "profile_version": run.out_dir.name, "config_file": run.config_path.name,
                "llm": {"status": "incomplete", "started": mp.now(), "config": config, "prompt": prompt,
                        "inputs": inputs},
                "emb": {}}
        if fixed is not None:
            meta["llm"]["empty_context"] = fixed
        if run.domain_file:
            meta["prompts_file"] = f"{run.domain_file}.json"
        cold.mkdir(parents=True, exist_ok=True)
        write_jsonl(cold / RAW_FILE, rows)
        mp.write_atomic(path, json.dumps(meta, ensure_ascii=False, indent=2) + "\n")
    await make_llm(run, cold, meta, rows, prompt, log, http_client, sleep)
    encoder = LazyEncoder(enc)
    make_vectors(cold, meta, enc_path.stem, enc, user_emb, log, encoder)
    make_context_vectors(run, cold, meta, enc_path.stem, enc, user_emb, context, log, encoder)
    return meta


# ---------------------------------------------------------------- driver

def parse_args(argv=None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="vehicle_market rolling evaluation: cold-start profiles and vectors")
    p.add_argument("domain_dir", type=Path, help="a folder of tools/vm_rolling_data.py, e.g. data/vehicle_market_v2_main_c2025q4")
    p.add_argument("--prep", required=True, help="prep version of the user profiles, e.g. v1")
    p.add_argument("--config", required=True, type=Path, help="profile config of the user profiles")
    p.add_argument("--encoder", required=True, type=Path, help="encoder config of the user vectors")
    p.add_argument("--domain-file", help="read prompts/<NAME>.json instead of the folder's own name")
    p.add_argument("--empty-context", metavar="TEXT",
                   help="the profile of a target whose market context is empty, without the LLM (default: stop)")
    return p.parse_args(argv)


def main(argv=None, http_client=None, sleep=asyncio.sleep) -> int:
    a = parse_args(argv)
    try:
        run = mp.Run(domain_dir=a.domain_dir, prep_version=a.prep, config_path=a.config, stage="user_llm",
                     settings=mp.load_settings(a.config), domain_file=a.domain_file)
        mp.check_run(run)                  # config name, prep folder, domain file name, LLM package, prompts
        if not run.settings.user_context:
            raise ValueError(f"콜드 스타트 프로필은 시장 문맥으로 만들므로 user_context가 true인 설정이어야 합니다: "
                             f"{a.config.name}")
        if a.empty_context is not None and not a.empty_context.strip():
            raise ValueError("--empty-context의 글이 비었습니다")
        enc = me.load_settings(a.encoder)
        me.check_run(me.Run(domain_dir=a.domain_dir, profile_version=run.out_dir.name, config_path=a.encoder,
                            settings=enc))   # encoder config name, profile folder, torch and transformers
    except ValueError as e:                # ModelError too
        print(f"설정 오류: {e}")
        return 2
    try:
        meta = asyncio.run(run_cold(run, a.encoder, enc, http_client, sleep, a.empty_context))
    except me.ModelError as e:
        print(f"설정 오류: {e}")
        return 2
    except (DataError, mp.PrepError, mp.TrackingError) as e:
        print(f"확인 실패: {e}")
        return 3
    except mp.StageIncomplete as e:
        print(f"미완료: {e}")
        return 4
    except mp.ServerError as e:
        print(f"서버 오류: {e}")
        return 5
    print(f"완료: 대상 {meta['llm']['count']:,}개 -> {run.out_dir / COLD_DIR}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

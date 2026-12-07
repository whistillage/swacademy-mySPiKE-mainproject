"""Try a domain file's prompts on a few entities before the full LLM run (generalization design chapter 6).

    python try_prompts.py data/<domain> --prep v1 [--config configs/profile/qwen3-4b.json] [--n 10] [--seed 0]
                          [--domain-file NAME]

Picks n items, n aux and n users at random (--seed) and asks the running llama-server (or the Claude API, with
a Claude config) for their LLM profiles through make_profiles.py's own code: the same raw profile texts,
prompts, settings and requests as the full run. Aux and user inputs hold item LLM profiles, so the items they
use (at most the config's caps each, picked by the raw profile code itself) are generated as well; an aux or
user whose item failed is skipped. Nothing is written under profile/. The trial goes to
data/<domain>/prompt_trial/<YYYYMMDD-HHMMSS>/:

    trial.md      to read: per kind the prompt, then each picked entity's input and output
    trial.jsonl   one line per generated entity: kind, idx, id, picked, input, and the outcome of
                  make_profiles.generate (status, text, error, tokens, ...)
    meta.json     prep, config, prompts, n, seed, the picked IDs, server, statistics

Exit codes: 0 the trial ran (failed entities are part of its results), 2 config error, 3 prep error,
5 server error.
"""

import argparse
import asyncio
import json
import random
import sys
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import make_profiles as mp

ROOT = Path(__file__).resolve().parent
DEFAULT_CONFIG = ROOT / "configs" / "profile" / "qwen3-4b.json"
KINDS = ("item", "aux", "user")
KIND_NAMES = {"item": "아이템", "aux": "aux", "user": "사용자"}
FENCE = "````"     # trial.md code blocks; outputs may hold ``` themselves


@dataclass(frozen=True)
class Trial:
    domain_dir: Path
    prep_version: str
    config_path: Path
    n: int
    seed: int
    domain_file: str | None = None    # make_profiles.py --domain-file: prompts/<domain_file>.json

    @property
    def prompts_name(self) -> str:
        return self.domain_file or self.domain_dir.name

    @property
    def prep_dir(self) -> Path:
        return self.domain_dir / "prep" / self.prep_version


class UsedItems:
    """Stands in for the item LLM profiles while an aux or user raw profile is assembled, and records the
    items the raw profile code picks. So the trial uses exactly the items the full run would."""

    def __init__(self):
        self.used = set()

    def __getitem__(self, item: int) -> str:
        self.used.add(item)
        return ""


def pick_entities(n_items: int, n_aux: int, n_users: int, n: int, seed: int) -> dict:
    """Design 6.2: n of each kind at random, in index order."""
    rng = random.Random(seed)
    counts = {"item": n_items, "aux": n_aux, "user": n_users}
    return {kind: sorted(rng.sample(range(counts[kind]), min(n, counts[kind]))) for kind in KINDS}


@dataclass
class Entity:
    """One entity of the trial: its raw profile, or how to build it once its items are generated."""
    kind: str
    idx: int
    picked: bool                 # one of the n random ones (items made only as inputs are not)
    build: object = None         # aux / user: fn(item_profiles) -> (text, review_spans)
    items: frozenset = frozenset()
    text: str | None = None
    spans: list | None = None
    outcome: dict | None = None


async def generate_all(client, settings: mp.Settings, jobs: list, sleep):
    """make_profiles.generate for each (prompt, entity), settings.concurrency at a time (as run_requests).
    A ServerError cancels the rest and stops the trial."""
    gate = asyncio.Semaphore(settings.concurrency)

    async def one(prompt: str, e: Entity):
        async with gate:
            e.outcome = (await mp.generate(client, settings, prompt, e.text, e.spans, sleep)).as_dict()

    tasks = [asyncio.create_task(one(prompt, e)) for prompt, e in jobs]
    try:
        await asyncio.gather(*tasks)
    except BaseException:
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        raise


def entity_id(prep: mp.Prep, kind: str, idx: int) -> str:
    return {"item": prep.item_ids, "aux": prep.aux_ids, "user": prep.user_ids}[kind][idx]


def entity_name(prep: mp.Prep, kind: str, idx: int) -> str:
    return {"item": prep.item_names, "aux": prep.aux_names}[kind][idx] if kind != "user" else ""


def kind_stats(entities: list, kind: str) -> dict:
    """Over the picked entities of one kind (statistics names as in make_profiles.llm_stats)."""
    picked = [e for e in entities if e.picked]
    ok = [e for e in picked if e.outcome["status"] == "ok"]
    words = [len(e.outcome["text"].split()) for e in ok]
    return {
        "picked": len(picked), "ok": len(ok),
        "failed": {s: sum(e.outcome["status"] == s for e in picked) for s in (*mp.FAILED_STATUSES, "skipped")},
        "trimmed": sum(bool(e.outcome.get("trimmed")) for e in ok),
        "reviews_dropped": sum(bool(e.outcome.get("reviews_dropped")) for e in ok),
        "over_word_limit": sum(w > mp.WORD_LIMITS[kind] for w in words),
        "words": mp.percentiles(words) if words else None,
    }


def trial_md(trial: Trial, prep: mp.Prep, prompts: dict, word: str, by_kind: dict, stats: dict, server: dict,
             started: str) -> str:
    lines = [f"# 프롬프트 시험 생성: {trial.domain_dir.name}", "",
             f"- 시각: {started}, prep {trial.prep_version}, 설정 {trial.config_path.name}, n {trial.n}, seed {trial.seed}",
             f"- 서버 모델: {', '.join(server['models'])}, aux 첫 줄의 단어: {word}"]
    for kind in KINDS:
        s = stats[kind]
        words = f", 단어 수 중앙값 {s['words']['median']} / 최대 {s['words']['max']}" if s["words"] else ""
        failed = ", ".join(f"{name} {n}" for name, n in s["failed"].items() if n)
        lines.append(f"- {KIND_NAMES[kind]}: {s['picked']}개 중 성공 {s['ok']}" + (f" (실패 {failed})" if failed else "")
                     + words + f", 단어 제한({mp.WORD_LIMITS[kind]}) 초과 {s['over_word_limit']}")
    extra = sum(not e.picked for e in by_kind["item"])
    if extra:
        lines.append(f"- aux·사용자 입력에 들어갈 아이템 프로필 {extra}개를 더 만들었다 (trial.jsonl에서 picked false)")
    for kind in KINDS:
        picked = [e for e in by_kind[kind] if e.picked]
        lines += ["", f"## {KIND_NAMES[kind]} ({len(picked)}개)", "", "프롬프트:", "", FENCE, prompts[kind], FENCE]
        for k, e in enumerate(picked, 1):
            name = entity_name(prep, kind, e.idx)
            o = e.outcome
            lines += ["", f"### {k}. {entity_id(prep, kind, e.idx)}" + (f" · {name}" if name else ""), ""]
            lines += ["입력:", "", FENCE, e.text if e.text is not None else "(만들지 못함)", FENCE, ""]
            if o["status"] == "ok":
                lines += [f"출력 ({len(o['text'].split())}단어" + (", 리뷰를 줄여 보냄" if o.get("trimmed") else "")
                          + (", 거절되어 리뷰를 빼고 보냄" if o.get("reviews_dropped") else "") + "):",
                          "", FENCE, o["text"], FENCE]
            else:
                lines += [f"실패: {o['status']} - {o['error']}"]
    return "\n".join(lines) + "\n"


def new_out_dir(domain_dir: Path) -> Path:
    """prompt_trial/<YYYYMMDD-HHMMSS>/, with -2, -3 ... when a trial started in the same second."""
    base = domain_dir / "prompt_trial" / f"{datetime.now():%Y%m%d-%H%M%S}"
    out, k = base, 1
    while out.exists():
        k += 1
        out = base.with_name(f"{base.name}-{k}")
    out.mkdir(parents=True)
    return out


async def run_trial(trial: Trial, settings: mp.Settings, prompts: dict, prep: mp.Prep, sleep=asyncio.sleep) -> Path:
    word = mp.aux_items_word(prompts)
    s = settings
    picked = pick_entities(prep.n_items, len(prep.aux_ids), len(prep.user_ids), trial.n, trial.seed)
    links, forward, reverse = mp.aux_edges(prep)
    pairs = mp.user_pairs(prep)
    contexts = mp.load_user_context(trial.domain_dir / mp.USER_CONTEXT_FILE, prep) if s.user_context else None

    def aux_build(a):
        return lambda profiles: (mp.aux_raw_profile(prep, a, links[a], forward[a], reverse[a], profiles, s.seed,
                                                    s.aux_item_cap, word), None)   # aux raw profiles have no spans

    def user_build(u):
        return lambda profiles: mp.user_raw_profile(prep, u, pairs[u], profiles, s.seed, s.user_item_cap,
                                                    s.user_review_mode, s.selection, s.user_window_days,
                                                    contexts[u] if contexts else "")

    by_kind = {"aux": [Entity("aux", a, True, aux_build(a)) for a in picked["aux"]],
               "user": [Entity("user", u, True, user_build(u)) for u in picked["user"]]}
    for e in by_kind["aux"] + by_kind["user"]:
        used = UsedItems()
        e.build(used)
        e.items = frozenset(used.used)
    needed = set(picked["item"]).union(*(e.items for e in by_kind["aux"] + by_kind["user"]))
    item_raw = mp.build_item_raw_profiles(prep, s.seed, s.item_review_cap, with_spans=True, selection=s.selection,
                                          kg_sentences=s.item_kg_sentences)
    by_kind["item"] = [Entity("item", i, i in picked["item"], text=item_raw[i][0], spans=item_raw[i][1])
                       for i in sorted(needed)]

    started = mp.now()
    client = mp.make_client(s)
    try:
        server = await mp.server_info(client, s)
        print(f"[trial] 아이템 {len(by_kind['item'])}개 생성 (시험 {len(picked['item'])}개 + aux·사용자 입력용 "
              f"{len(by_kind['item']) - len(picked['item'])}개)", flush=True)
        await generate_all(client, s, [(prompts["item"], e) for e in by_kind["item"]], sleep)
        item_texts = {e.idx: e.outcome["text"] for e in by_kind["item"] if e.outcome["status"] == "ok"}
        jobs = []
        for kind in ("aux", "user"):
            for e in by_kind[kind]:
                missing = sorted(e.items - set(item_texts))
                if missing:
                    e.outcome = {"status": "skipped", "text": None, "error": "입력에 들어갈 아이템 프로필을 만들지 못함: "
                                 + ", ".join(prep.item_ids[i] for i in missing)}
                else:
                    e.text, e.spans = e.build(item_texts)
                    jobs.append((prompts[kind], e))
        print(f"[trial] aux {sum(e.kind == 'aux' for _, e in jobs)}개, 사용자 {sum(e.kind == 'user' for _, e in jobs)}개 생성",
              flush=True)
        await generate_all(client, s, jobs, sleep)
    finally:
        await client.close()

    stats = {kind: kind_stats(by_kind[kind], kind) for kind in KINDS}
    out = new_out_dir(trial.domain_dir)
    with open(out / "trial.jsonl", "w", encoding="utf-8", newline="\n") as f:
        for kind in KINDS:
            for e in by_kind[kind]:
                f.write(json.dumps({"kind": kind, "idx": e.idx, "id": entity_id(prep, kind, e.idx), "picked": e.picked,
                                    "input": e.text, **e.outcome}, ensure_ascii=False) + "\n")
    meta = {"domain": trial.domain_dir.name, "prep_version": trial.prep_version,
            "prep_meta_sha256": mp.file_hash(trial.prep_dir / "meta.json"), "config_file": trial.config_path.name,
            "config": s.as_dict(), "prompts": {k: prompts[k] for k in KINDS}, "aux_items_word": word,
            "n": trial.n, "seed": trial.seed, "picked": {k: [entity_id(prep, k, i) for i in picked[k]] for k in KINDS},
            "items_for_inputs": [prep.item_ids[e.idx] for e in by_kind["item"] if not e.picked],
            "stats": stats, "env": {**mp.git_info(), **mp.llm_package_version(s), "server": server},
            "started": started, "finished": mp.now()}
    if trial.domain_file:
        meta["prompts_file"] = f"{trial.domain_file}.json"
    (out / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    (out / "trial.md").write_text(trial_md(trial, prep, prompts, word, by_kind, stats, server, started),
                                  encoding="utf-8")
    return out


# ---------------------------------------------------------------- driver

def parse_args(argv=None) -> Trial:
    a = argparse.ArgumentParser(description="Try prompts/<domain>.json on a few entities: data/<domain>/prompt_trial/")
    a.add_argument("domain_dir", type=Path, help="domain folder, e.g. data/book")
    a.add_argument("--prep", required=True, help="prep version to read, e.g. v1")
    a.add_argument("--config", type=Path, default=DEFAULT_CONFIG, help="profile config (default qwen3-4b.json)")
    a.add_argument("--n", type=int, default=10, help="entities of each kind (default 10)")
    a.add_argument("--seed", type=int, default=0, help="seed for picking them (default 0)")
    a.add_argument("--domain-file", help="read prompts/<NAME>.json instead of the domain folder's own name")
    n = a.parse_args(argv)
    return Trial(n.domain_dir, n.prep, n.config, n.n, n.seed, n.domain_file)


def main(argv=None) -> int:
    trial = parse_args(argv)
    try:
        if trial.n < 1:
            raise ValueError(f"--n은 1 이상이어야 합니다: {trial.n}")
        settings = mp.load_settings(trial.config_path)
        if not (trial.prep_dir / "meta.json").is_file():
            raise ValueError(f"prep 폴더가 없거나 meta.json이 없습니다: {trial.prep_dir}")
        mp.require_llm_package(settings)
        if trial.domain_file is not None and not mp.DOMAIN_FILE_NAME.fullmatch(trial.domain_file):
            raise ValueError(f"도메인 파일 이름은 영어 소문자, 숫자, '_'만 쓰고 '_'로 시작하지 않아야 합니다: "
                             f"{trial.domain_file}")
        prompts = mp.load_prompts(trial.prompts_name)
    except ValueError as e:
        print(f"설정 오류: {e}")
        return 2
    try:
        prep = mp.load_prep(trial.prep_dir)
        out = asyncio.run(run_trial(trial, settings, prompts, prep))
    except mp.PrepError as e:
        print(f"prep 오류: {e}")
        return 3
    except mp.ServerError as e:
        print(f"서버 오류: {e}")
        return 5
    meta = json.loads((out / "meta.json").read_text(encoding="utf-8"))
    for kind in KINDS:
        s = meta["stats"][kind]
        print(f"[trial] {KIND_NAMES[kind]}: {s['picked']}개 중 성공 {s['ok']}, 단어 제한 초과 {s['over_word_limit']}")
    print(f"[trial] 결과: {out / 'trial.md'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

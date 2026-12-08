"""Scores of the vehicle_market rolling evaluation, and the data team's file format (design 5.6, 5.8).

    python tools/vm_scores.py cold data/<folder>/train/<run> [--device cuda] [--neighbors 5]
    python tools/vm_scores.py collect --out <file.csv> --cold text|similar|none <run> [<run> ...]

Both read runs of train.py made with --candidates (eval/c<quarter>.csv of the run's folder), which wrote the
model's scores of the targets with a model user to <run>/scores.csv.

cold: the targets of the run's candidates file without a model user (an empty user_id: the cold-start markets,
design 3.3, and in (ga) the markets without an earlier user, 3.2), scored two ways (design 5.6):
    text      the target's cold-start profile vector (tools/vm_cold_profiles.py) through the run's user text
              projection, each candidate item's text vector through the item text projection, both L2-normalized:
              the cosine. tools/export_text_vectors.py's computation. Not for a text-free run (text_rho and
              align_coef 0: its projections were never trained): left out, and the record says so.
    similar   the --neighbors users whose market context vectors (vm_cold_profiles.py) are the most similar to the
              target's (cosine), one user per market (its latest quarter's, for the market x quarter users of
              (ga)); their trained vectors averaged, then the dot product with the trained item vectors, as the
              model scores (SPiKE.rating). The number is fixed, not picked on an evaluation quarter. A target
              whose market context is empty (cold_context.csv; vm_cold_profiles.py --empty-context, nomkt) has
              nothing to compare and gets no similar score.
A candidate item the prep does not have gets no score: the data team's scorer ranks it last.
Writes <run>/cold_scores.csv (target_id,method,item_id,score; the score empty for such an item) and
<run>/cold_scores.json (inputs, each target's neighbors, counts).

collect: one file in the data team's format (user_id,item_id,score; user_id is the target, e.g. MKT_MX_2026Q1)
from the runs that score each quarter (run 2 of each evaluation quarter, design 2.2, or the ops run, 5.8): the
model's scores of the targets with a model user (<run>/scores.csv) and the --cold method's scores of the others
(<run>/cold_scores.csv; none: left out, e.g. the text-free ablation). Rows without a score are left out (ranked
last all the same). A target may come from one run only. Also writes <out without .csv>.json.

Exit codes: 0 done, 2 usage error (not a finished run with a candidates file, the output already there, no GPU),
3 tracking error (inputs changed since training, cold-start vectors missing or made from other contexts, a
target twice).

Needs requirements-gpu.txt (as train.py) for cold; collect needs only the standard library.
"""

import argparse
import csv
import io
import json
import re
import sys
from pathlib import Path

TOOLS = Path(__file__).resolve().parent
sys.path.insert(0, str(TOOLS.parent))
sys.path.insert(0, str(TOOLS))
import export_embeddings as ee  # noqa: E402  (UsageError, load_inputs, read_list)
import make_profiles as mp  # noqa: E402
import train as tr  # noqa: E402
import vm_cold_profiles as cp  # noqa: E402

COLD_SCORES, COLD_RECORD = "cold_scores.csv", "cold_scores.json"
METHODS = ("text", "similar")
NEIGHBORS = 5                       # design 5.6: fixed, not picked on an evaluation quarter
MARKET_USER = re.compile(r"MKT_([A-Z]{2})(?:_(\d{4}Q[1-4]))?")


# ---------------------------------------------------------------- a scored run and its candidates file

def read_scored_run(run: Path) -> tuple:
    """(meta.json, the candidates file): a finished run made with --candidates, its scores.csv as recorded,
    the candidates file in its folder's eval/ as it was when the run read it."""
    if not (run / "meta.json").is_file():
        raise ee.UsageError(f"학습 실행 폴더가 아니거나 meta.json이 없습니다: {run}")
    meta = tr.read_json(run / "meta.json")
    if meta.get("status") != "done" or not (run / "best.pth").is_file():
        raise ee.UsageError(f"끝난 학습이 아닙니다 (status {meta.get('status')}): {run}")
    if "candidates" not in meta or "scores" not in meta:
        raise ee.UsageError(f"--candidates로 학습한 실행이 아닙니다 (scores.csv 없음): {run}")
    if mp.file_hash(run / tr.SCORES_FILE) != meta["scores"]["sha256"]:
        raise mp.TrackingError(f"{run / tr.SCORES_FILE}이 학습 기록과 다릅니다")
    eval_file = run.parent.parent / "eval" / Path(meta["candidates"]["file"]).name
    if not eval_file.is_file() or mp.file_hash(eval_file) != meta["candidates"]["sha256"]:
        raise mp.TrackingError(f"후보 파일이 없거나 학습한 뒤 바뀌었습니다: {eval_file}")
    return meta, eval_file


def read_targets(eval_file: Path) -> dict:
    """target_id -> {"user": the model user ('' for none), "items": candidate item ids in file order}."""
    targets = {}
    with open(eval_file, encoding="utf-8", newline="") as f:
        for r in csv.DictReader(f):
            targets.setdefault(r["target_id"], {"user": r["user_id"], "items": []})["items"].append(r["item_id"])
    return targets


def read_rows(path: Path) -> list:
    with open(path, encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def write_csv(path: Path, header: tuple, rows):
    buf = io.StringIO()
    w = csv.writer(buf, lineterminator="\n")
    w.writerow(header)
    w.writerows(rows)
    mp.write_atomic(path, buf.getvalue())


def write_json(path: Path, record: dict):
    mp.write_atomic(path, json.dumps(record, ensure_ascii=False, indent=2) + "\n")


# ---------------------------------------------------------------- cold: the targets without a model user

def load_npz(path: Path) -> tuple:
    import numpy as np
    with np.load(path) as z:
        return z["ids"].tolist(), z["embeddings"].astype(np.float32)


def market_pool(user_ids: list) -> dict:
    """market -> the user that stands for it in the similar-market comparison: the market's own user, or its
    latest quarter's user. An id of another form is a market of its own."""
    pool = {}
    for u in user_ids:
        m = MARKET_USER.fullmatch(u)
        market, quarter = (m.group(1), m.group(2) or "") if m else (u, "")
        if market not in pool or quarter > pool[market][1]:
            pool[market] = (u, quarter)
    return {market: u for market, (u, _) in pool.items()}


def cold_inputs(profile_dir: Path, domain_dir: Path, method: str, emb_config) -> tuple:
    """The cold-start record (profile/<version>/cold/meta.json) and its files, checked: made from this folder's
    contexts, with the encoder of the run's user vectors, unchanged since."""
    folder = profile_dir / cp.COLD_DIR
    if not (folder / "meta.json").is_file():
        raise mp.TrackingError(f"콜드 스타트 프로필이 없습니다: {folder} (tools/vm_cold_profiles.py로 먼저 만드세요)")
    record = tr.read_json(folder / "meta.json")
    now = {cp.CONTEXT_FILE: mp.file_hash(domain_dir / cp.CONTEXT_FILE),
           mp.USER_CONTEXT_FILE: mp.file_hash(domain_dir / mp.USER_CONTEXT_FILE)}
    emb, context = record.get("emb", {}).get(method, {}), record.get("context_emb", {}).get(method, {})
    names = {"profile": cp.NPZ_FILE, "cold_context": cp.CONTEXT_NPZ["cold"], "user_context": cp.CONTEXT_NPZ["user"]}
    files = {key: folder / "emb" / method / name for key, name in names.items()}
    recorded = {"profile": emb.get("output"),
                **{key: context.get("outputs", {}).get(names[key]) for key in ("cold_context", "user_context")}}
    problems = []
    if record.get("llm", {}).get("inputs", {}).get(cp.CONTEXT_FILE) != now[cp.CONTEXT_FILE]:
        problems.append(f"프로필을 만든 {cp.CONTEXT_FILE}이 지금 폴더의 것과 다릅니다")
    if context.get("inputs") != now:
        problems.append(f"시장 문맥 벡터를 만든 {cp.CONTEXT_FILE}, {mp.USER_CONTEXT_FILE}이 지금 폴더의 것과 다릅니다")
    if emb.get("status") != "done" or context.get("status") != "done":
        problems.append(f"{method}의 벡터가 끝나지 않았습니다")
    compared = lambda config: {k: v for k, v in (config or {}).items() if k not in cp.me.NOT_COMPARED}
    if compared(emb.get("config")) != compared(emb_config) or compared(context.get("config")) != compared(emb_config):
        problems.append("학습한 사용자 벡터와 다른 인코더 설정으로 만든 벡터입니다")
    problems += [f"{path.name}이 없거나 기록 이후 바뀌었습니다" for kind, path in files.items()
                 if not path.is_file() or mp.file_hash(path) != recorded[kind]]
    if problems:
        raise mp.TrackingError(f"콜드 스타트 입력({folder})을 쓸 수 없습니다:\n  - " + "\n  - ".join(problems))
    return record, files


def cold_scores(run: Path, device: str, neighbors: int = NEIGHBORS, log=print) -> Path:
    import numpy as np
    import torch
    import torch.nn.functional as F
    from spike_model import SPiKE

    meta, eval_file = read_scored_run(run)
    if (run / COLD_SCORES).exists() or (run / COLD_RECORD).exists():
        raise ee.UsageError(f"이미 있습니다: {run / COLD_SCORES} (다시 만들려면 {COLD_SCORES}, {COLD_RECORD}를 지우세요)")
    targets = {t: v["items"] for t, v in read_targets(eval_file).items() if not v["user"]}
    inputs = ee.load_inputs(run, meta)
    data = tr.load_data(inputs, device, meta["config"])
    n_users, n_items = data.counts["user_num"], data.counts["item_num"]
    user_ids = [r["user_id"] for r in ee.read_list(inputs.prep_dir / "user_list.csv", "user_idx", n_users)]
    item_idx = {r["item_id"]: i for i, r in enumerate(ee.read_list(inputs.prep_dir / "item_list.csv", "item_idx", n_items))}
    emb_config = tr.read_json(inputs.emb_dir / "meta.json").get("config")
    cold_record, files = cold_inputs(inputs.profile_dir, inputs.domain_dir, meta["embedding"], emb_config)

    model = SPiKE({**meta["config"], **data.counts, "device": device}, data).to(device)
    model.load_state_dict(torch.load(run / "best.pth", map_location=device))
    model.eval()
    with torch.no_grad():
        users, items = (x.cpu().numpy().astype(np.float64) for x in model.generate())
    scores, methods = {}, {}

    # text route
    if meta["config"]["text_rho"] == 0 and meta["config"]["align_coef"] == 0:
        methods["text"] = {"status": "skipped", "reason": "텍스트를 쓰지 않은 학습: 투영망이 학습되지 않았습니다"}
    else:
        ids, vectors = load_npz(files["profile"])
        missing = sorted(set(targets) - set(ids))
        if missing:
            raise mp.TrackingError(f"콜드 스타트 프로필 벡터가 없는 대상이 있습니다: {', '.join(missing[:5])}")
        with torch.no_grad():
            proj_u = F.normalize(model.gcn.text_user_proj(torch.from_numpy(vectors).to(device)), dim=1)
            proj_i = F.normalize(model.gcn.text_entity_proj(model.text_entity_emb[:n_items]), dim=1)
            cos = (proj_u @ proj_i.T).cpu().numpy().astype(np.float64)
        row = {t: k for k, t in enumerate(ids)}
        scores["text"] = {t: cos[row[t]] for t in targets}
        methods["text"] = {"status": "done", "weights": "best.pth gcn.text_user_proj, gcn.text_entity_proj"}

    # similar-market comparison
    cold_ids, cold_vec = load_npz(files["cold_context"])
    user_ctx_ids, user_ctx = load_npz(files["user_context"])
    ctx_row = {u: k for k, u in enumerate(user_ctx_ids)}
    pool = sorted(u for u in market_pool(user_ids).values() if u in ctx_row)
    neighbors_of = {}
    if targets and not pool:
        methods["similar"] = {"status": "skipped", "reason": "시장 문맥 벡터가 있는 사용자가 없습니다"}
    else:
        no_context = {t for t, text in cp.read_context(inputs.domain_dir / cp.CONTEXT_FILE, empty_ok=True)
                      if not text.strip() and t in targets}           # nothing to compare: no similar score
        missing = sorted(set(targets) - set(cold_ids) - no_context)
        if missing:
            raise mp.TrackingError(f"시장 문맥 벡터가 없는 대상이 있습니다: {', '.join(missing[:5])}")
        unit = lambda x: x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-12)
        pool_vec = unit(user_ctx[[ctx_row[u] for u in pool]].astype(np.float64))
        target_row = {t: k for k, t in enumerate(cold_ids)}
        user_row = {u: k for k, u in enumerate(user_ids)}
        scores["similar"] = {}
        for t in targets:
            if t in no_context:
                continue
            sim = pool_vec @ unit(cold_vec[[target_row[t]]].astype(np.float64))[0]
            best = sorted(range(len(pool)), key=lambda k: (-sim[k], pool[k]))[:neighbors]
            neighbors_of[t] = [{"user_id": pool[k], "cosine": round(float(sim[k]), 6)} for k in best]
            average = users[[user_row[pool[k]] for k in best]].mean(axis=0)
            scores["similar"][t] = items @ average
        methods["similar"] = {"status": "done", "neighbors": neighbors, "pool_users": len(pool),
                              "pool": "시장마다 사용자 하나 (분기 사용자면 가장 늦은 분기), 시장 문맥 벡터가 있는 사용자",
                              "no_context": sorted(no_context)}

    rows = [(t, method, item, "" if item not in item_idx or t not in scores[method]
             else repr(float(scores[method][t][item_idx[item]])))
            for t, candidates in targets.items() for method in METHODS if method in scores for item in candidates]
    write_csv(run / COLD_SCORES, ("target_id", "method", "item_id", "score"), rows)
    record = {
        "tool": "tools/vm_scores.py cold", "run": run.name, "domain": inputs.domain_dir.name,
        "candidates": {"file": eval_file.name, "sha256": meta["candidates"]["sha256"]},
        "inputs": {"best.pth": mp.file_hash(run / "best.pth"),
                   **{f"cold/{path.name}": mp.file_hash(path) for path in files.values()}},
        "cold_profiles": {"llm_config": cold_record["llm"].get("config"), "count": cold_record["llm"].get("count")},
        "methods": methods,
        "targets": len(targets), "candidates_scored": sum(len(c) for c in targets.values()),
        "unknown_items": sum(item not in item_idx for c in targets.values() for item in c),
        "neighbors": neighbors_of,
        "output": {COLD_SCORES: mp.file_hash(run / COLD_SCORES)},
        "env": mp.git_info(), "made": mp.now(),
    }
    write_json(run / COLD_RECORD, record)
    done = ", ".join(f"{m} {s['status']}" for m, s in methods.items())
    log(f"콜드 스타트 대상 {len(targets):,}개 ({done}) -> {run / COLD_SCORES}")
    return run / COLD_SCORES


# ---------------------------------------------------------------- collect: the data team's file

def collect(runs: list, cold: str, out: Path, log=print) -> Path:
    record_path = out.with_suffix(".json")
    if out.exists() or record_path.exists():
        raise ee.UsageError(f"이미 있습니다: {out} (다시 만들려면 {out.name}, {record_path.name}를 지우세요)")
    rows, source, parts = [], {}, []
    for run in runs:
        meta, eval_file = read_scored_run(run)
        targets = read_targets(eval_file)
        model_targets = {t for t, v in targets.items() if v["user"]}
        cold_targets = set(targets) - model_targets
        twice = sorted(t for t in targets if t in source)
        if twice:
            raise mp.TrackingError(f"같은 대상이 두 실행에 있습니다: {', '.join(twice[:5])} ({source[twice[0]]}, {run})")
        source.update({t: run for t in targets})

        scored = read_rows(run / tr.SCORES_FILE)
        if {r["target_id"] for r in scored} != model_targets:
            raise mp.TrackingError(f"{run / tr.SCORES_FILE}의 대상이 후보 파일의 모델 사용자 대상과 다릅니다")
        part = [(r["target_id"], r["item_id"], r["score"]) for r in scored if r["score"] != ""]
        n_model = len(part)
        if cold != "none" and cold_targets:
            if not (run / COLD_RECORD).is_file() or not (run / COLD_SCORES).is_file():
                raise mp.TrackingError(f"콜드 스타트 점수가 없습니다: {run} (vm_scores.py cold로 먼저 만드세요)")
            cold_record = tr.read_json(run / COLD_RECORD)
            if cold_record["output"][COLD_SCORES] != mp.file_hash(run / COLD_SCORES) \
                    or cold_record["candidates"]["sha256"] != meta["candidates"]["sha256"]:
                raise mp.TrackingError(f"{run / COLD_SCORES}이 기록과 다르거나 다른 후보 파일로 만든 것입니다")
            status = cold_record["methods"].get(cold, {})
            if status.get("status") != "done":
                raise mp.TrackingError(f"{run}에는 콜드 스타트 {cold} 점수가 없습니다: {status.get('reason', '기록 없음')}")
            mine = [r for r in read_rows(run / COLD_SCORES) if r["method"] == cold]
            if {r["target_id"] for r in mine} != cold_targets:
                raise mp.TrackingError(f"{run / COLD_SCORES}의 {cold} 대상이 후보 파일의 콜드 스타트 대상과 다릅니다")
            part += [(r["target_id"], r["item_id"], r["score"]) for r in mine if r["score"] != ""]
        rows += part
        parts.append({"run": str(run), "candidates": eval_file.name, "targets_model": len(model_targets),
                      "targets_cold": len(cold_targets), "rows_model": n_model, "rows_cold": len(part) - n_model})
    write_csv(out, ("user_id", "item_id", "score"), rows)
    record = {"tool": "tools/vm_scores.py collect", "format": "user_id,item_id,score (구축팀 score_recommendations.py)",
              "cold": cold, "runs": parts, "targets": len(source), "rows": len(rows),
              "output": {out.name: mp.file_hash(out)}, "env": mp.git_info(), "made": mp.now()}
    write_json(record_path, record)
    log(f"대상 {len(source):,}개, {len(rows):,}줄 (콜드 스타트 {cold}) -> {out}")
    return out


# ---------------------------------------------------------------- driver

def parse_args(argv=None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="vehicle_market rolling evaluation: cold-start scores, the data team's file")
    sub = p.add_subparsers(dest="command", required=True)
    c = sub.add_parser("cold", help="score the targets without a model user (text route, similar markets)")
    c.add_argument("run", type=Path, help="a train.py run made with --candidates, e.g. data/<folder>/train/<run>")
    c.add_argument("--device", default="cuda", help="cuda or cpu (default cuda)")
    c.add_argument("--neighbors", type=int, default=NEIGHBORS, help=f"similar markets averaged (default {NEIGHBORS})")
    g = sub.add_parser("collect", help="one file in the data team's format from the runs of each quarter")
    g.add_argument("runs", type=Path, nargs="+", help="the runs that score each quarter")
    g.add_argument("--out", type=Path, required=True, help="the file to write, e.g. recommendations_eval.csv")
    g.add_argument("--cold", required=True, choices=(*METHODS, "none"), help="scores of the targets without a model user")
    return p.parse_args(argv)


def main(argv=None) -> int:
    a = parse_args(argv)
    try:
        if a.command == "cold":
            import torch
            if a.neighbors < 1:
                raise ee.UsageError(f"--neighbors는 1 이상이어야 합니다: {a.neighbors}")
            if a.device.startswith("cuda") and not torch.cuda.is_available():
                raise ee.UsageError("CUDA를 쓸 수 없습니다 (--device cpu로 실행하거나 GPU를 확인하세요)")
            out = cold_scores(a.run, a.device, a.neighbors)
        else:
            out = collect(a.runs, a.cold, a.out)
    except (ee.UsageError, ValueError) as e:
        print(f"오류: {e}")
        return 2
    except mp.TrackingError as e:
        print(f"추적 오류: {e}")
        return 3
    print(f"완료: {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
